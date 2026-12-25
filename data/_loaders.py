"""Dataset-family readers. All public loaders return standardized raw counts.

Reads legacy H5AD categoricals directly with h5py, avoiding version-sensitive
AnnData conversion. Dense Replogle/Nadig matrices are read in row blocks.
Compressed H5ADs are expanded only to an automatically deleted temporary file.
"""
from __future__ import annotations

from contextlib import contextmanager
import gzip
from itertools import islice
from pathlib import Path
import re
import shutil
import tempfile

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from .preprocessing import CONTROL, DatasetSpec, canonical_condition, standardize, text, validate_counts


def directory(spec, source):
    path = Path(source) if source is not None else spec.source
    if not path.is_dir():
        raise FileNotFoundError(path)
    return path


def one(path, pattern):
    hits = sorted(path.glob(pattern))
    if len(hits) != 1:
        raise ValueError(f"Expected exactly one {pattern!r} under {path}; found {len(hits)}")
    return hits[0]


def read_table(path, **kwargs):
    return pd.read_csv(path, compression="infer", **kwargs)


def read_mtx(path, *, chunk_entries=500_000, backend="scipy"):
    """Read gene x cell input with the compiled SciPy parser by default.

    The streaming backend is retained for explicit memory-policy selection.
    Count values are validated before float32 conversion. Assigning data alone
    avoids copying the two large coordinate-index arrays during dtype casting.
    """
    if backend == "stream":
        return _read_mtx_streamed(path, chunk_entries=chunk_entries)
    if backend != "scipy":
        raise ValueError("MatrixMarket backend must be 'scipy' or 'stream'")
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as handle:
        header = handle.readline().strip().lower().split()
    if len(header) != 5 or header[:3] != ["%%matrixmarket", "matrix", "coordinate"] or header[3] not in {"integer", "real"} or header[4] != "general":
        raise ValueError(f"Unsupported MatrixMarket header: {header}")
    from scipy.io import mmread
    matrix = mmread(path)
    validate_counts(matrix)
    matrix.data = matrix.data.astype(np.float32, copy=False)
    result = sparse.csr_matrix(matrix.transpose(copy=False))
    result.sum_duplicates()
    result.eliminate_zeros()
    return result


def _read_mtx_streamed(path, *, chunk_entries=500_000):
    """Read gene x cell MatrixMarket as cell x gene float32 CSR, bounded parser RAM."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as handle:
        header = handle.readline().strip().lower().split()
        if len(header) != 5 or header[:3] != ["%%matrixmarket", "matrix", "coordinate"] or header[3] not in {"integer", "real"} or header[4] != "general":
            raise ValueError(f"Unsupported MatrixMarket header: {header}")
        for line in handle:
            if line.strip() and not line.startswith("%"):
                n_genes, n_cells, nnz = map(int, line.split())
                break
        else:
            raise ValueError("Missing MatrixMarket dimensions")
        if min(n_genes, n_cells) <= 0 or nnz < 0:
            raise ValueError("Invalid MatrixMarket dimensions")
        rows = np.empty(nnz, dtype=np.int32)
        cols = np.empty(nnz, dtype=np.int32)
        values = np.empty(nnz, dtype=np.float32)
        offset = 0
        while True:
            lines = list(islice(handle, chunk_entries))
            if not lines:
                break
            block = np.fromstring("".join(lines), sep=" ")
            if block.size != 3 * len(lines):
                raise ValueError("Malformed MatrixMarket coordinate rows")
            block = block.reshape(-1, 3)
            end = offset + len(block)
            if end > nnz:
                raise ValueError("More entries than declared in MatrixMarket")
            if np.any(block[:, :2] != np.rint(block[:, :2])) or np.any(block[:, :2] < 1) or np.any(block[:, 0] > n_genes) or np.any(block[:, 1] > n_cells):
                raise ValueError("MatrixMarket coordinate out of bounds")
            validate_counts(block[:, 2])
            rows[offset:end] = block[:, 1] - 1
            cols[offset:end] = block[:, 0] - 1
            values[offset:end] = block[:, 2]
            offset = end
        if offset != nnz:
            raise ValueError(f"Truncated MatrixMarket: {offset}/{nnz} entries")
    result = sparse.coo_matrix((values, (rows, cols)), shape=(n_cells, n_genes)).tocsr()
    result.sum_duplicates()
    result.eliminate_zeros()
    return result


def mtx_anndata(matrix, features, barcodes):
    x = read_mtx(matrix)
    var = read_table(features, sep="\t", header=None, dtype=str, keep_default_na=False)
    cells = read_table(barcodes, sep="\t", header=None, dtype=str, keep_default_na=False)[0]
    if x.shape != (len(cells), len(var)):
        raise ValueError("Expression dimensions disagree with feature/barcode files")
    frame = pd.DataFrame(index=pd.Index(var[0].to_numpy(), name=None))
    frame["gene_name"] = var[1].to_numpy() if var.shape[1] > 1 else var[0].to_numpy()
    frame["gene_id"] = var[0].to_numpy()
    if var.shape[1] > 2:
        frame["feature_type"] = var[2].to_numpy()
    return ad.AnnData(x, obs=pd.DataFrame(index=pd.Index(cells.to_numpy(), name=None)), var=frame)


def read_frame(group):
    index_key = text(group.attrs.get("_index", "_index"))
    if index_key not in group:
        raise ValueError(f"Missing H5AD dataframe index {index_key}")
    index = [text(x) for x in group[index_key][:]]
    result = pd.DataFrame(index=pd.Index(index, name=None))
    for key in group:
        if key in {index_key, "__categories"}:
            continue
        node = group[key]
        if isinstance(node, h5py.Group):
            if "codes" not in node or "categories" not in node:
                raise ValueError(f"Unsupported H5AD column encoding: {node.name}")
            codes, cats = node["codes"][:], node["categories"][:]
        elif "__categories" in group and key in group["__categories"]:
            codes, cats = node[:], group["__categories"][key][:]
        else:
            values = node[:]
            result[key] = [text(x) for x in values] if values.dtype.kind in "OSU" else values
            continue
        cats = [text(x) if isinstance(x, (bytes, str)) else x for x in cats]
        result[key] = pd.Categorical.from_codes(codes.astype(int), cats)
    return result


def read_matrix(node, *, block_rows=2048):
    if isinstance(node, h5py.Dataset):
        # Two passes bound peak memory to one CSR matrix plus one row block.
        # Keeping all sparse blocks and vstacking them doubles memory for the
        # dense four-cell-line sources, whose CSR matrices can exceed 8 GiB.
        lengths = np.empty(node.shape[0], dtype=np.int64)
        for start in range(0, node.shape[0], block_rows):
            block = node[start:start + block_rows]
            validate_counts(block)
            lengths[start:start + len(block)] = np.count_nonzero(block, axis=1)
        indptr = np.empty(node.shape[0] + 1, dtype=np.int64)
        indptr[0] = 0
        np.cumsum(lengths, out=indptr[1:])
        nnz = int(indptr[-1])
        index_type = np.int32 if max(nnz, *node.shape) < np.iinfo(np.int32).max else np.int64
        indices = np.empty(nnz, dtype=index_type)
        values = np.empty(nnz, dtype=np.float32)
        for start in range(0, node.shape[0], block_rows):
            block = sparse.csr_matrix(node[start:start + block_rows], dtype=np.float32)
            left, right = int(indptr[start]), int(indptr[start + block.shape[0]])
            indices[left:right] = block.indices
            values[left:right] = block.data
        return sparse.csr_matrix((values, indices, indptr.astype(index_type)), shape=node.shape, copy=False)
    encoding = text(node.attrs.get("encoding-type", ""))
    if encoding not in {"csr_matrix", "csc_matrix"}:
        raise ValueError(f"Unsupported sparse H5AD encoding: {encoding}")
    values = node["data"][:]
    validate_counts(values)
    cls = sparse.csr_matrix if encoding == "csr_matrix" else sparse.csc_matrix
    return cls((values.astype(np.float32), node["indices"][:], node["indptr"][:]),
               shape=tuple(node.attrs["shape"])).tocsr()


@contextmanager
def h5_path(path):
    if str(path).endswith(".gz"):
        with tempfile.TemporaryDirectory(prefix="pert_benchmark_read_") as tmp:
            expanded = Path(tmp) / "source.h5ad"
            with gzip.open(path, "rb") as src, expanded.open("wb") as dst:
                shutil.copyfileobj(src, dst, 16 * 1024 * 1024)
            yield expanded
    else:
        yield path


def read_h5_counts(path, *, use_raw=False):
    with h5_path(path) as expanded, h5py.File(expanded, "r") as f:
        obs = read_frame(f["obs"])
        prefix = "raw/" if use_raw else ""
        if prefix + "X" not in f:
            raise ValueError(f"{path}: missing {prefix}X raw counts")
        var = read_frame(f[prefix + "var"])
        x = read_matrix(f[prefix + "X"])
    out = ad.AnnData(x, obs=obs, var=var)
    if "gene_name" not in out.var:
        out.var["gene_name"] = out.var_names.astype(str)
    if "gene_id" not in out.var:
        out.var["gene_id"] = out.var_names.astype(str)
    return out


def require_annotation(raw, table, barcode_column):
    if not raw.obs_names.is_unique or table[barcode_column].duplicated().any():
        raise ValueError("Ambiguous repeated barcode in expression or annotation")
    table = table.set_index(barcode_column)
    n_extra = int((~table.index.isin(raw.obs_names)).sum())
    keep = raw.obs_names.isin(table.index)
    n_missing = int((~keep).sum())
    out = raw[keep].copy()
    table = table.reindex(out.obs_names)
    out.obs = table.copy()
    out.uns["annotation_alignment"] = {"n_expression_without_annotation": n_missing,
                                       "n_annotation_without_expression": n_extra}
    return out


def barcode_batches(barcodes, *, suffix=True):
    values = []
    for barcode in barcodes:
        match = re.search(r"-(\d+)$", barcode) if suffix else re.match(r"([^.]*)\.", barcode)
        if not match:
            raise ValueError(f"Cannot infer experimental library from barcode: {barcode}")
        values.append(match.group(1))
    return np.asarray(values, dtype=str)


def load_replogle(spec, source=None):
    path = Path(source) if source is not None else spec.source
    path = one(path, "*.h5ad") if path.is_dir() else path
    raw = read_h5_counts(path)
    if "gene" not in raw.obs or "gem_group" not in raw.obs:
        raise ValueError("Expected gene and gem_group in Replogle/Nadig obs")
    labels = raw.obs["gene"].astype(str).to_numpy()
    if raw.obs["gene"].isna().any() or raw.obs["gem_group"].isna().any():
        raise ValueError("Missing gene/gem_group annotation")
    conditions = [CONTROL if c == "non-targeting" else canonical_condition([c]) for c in labels]
    raw.uns["count_source"] = "X"
    return standardize(raw, spec, conditions, raw.obs["gem_group"].astype(str), raw_conditions=labels, source=path)


def load_adamson(spec, source=None):
    path = directory(spec, source)
    raw = mtx_anndata(one(path, "*matrix*gz"), one(path, "*genes.tsv.gz"), one(path, "*barcodes.tsv.gz"))
    meta = read_table(one(path, "*identities.csv.gz"), dtype=str, keep_default_na=False)
    raw = require_annotation(raw, meta, "cell BC")
    labels = raw.obs["guide identity"].to_numpy()
    # Published negative-control constructs; '*' means unassigned, not control.
    controls = {"62(mod)_pBA581", "63(mod)_pBA580", "Gal4-4(mod)_pBA582"}
    conditions = [CONTROL if c in controls else ("" if c == "*" else canonical_condition([c.split("_", 1)[0]])) for c in labels]
    good = raw.obs["good coverage"].str.lower().eq("true").to_numpy()
    single = pd.to_numeric(raw.obs["number of cells"], errors="raise").eq(1).to_numpy()
    keep = good & single & (np.asarray(conditions) != "")
    raw.uns["assignment_filter"] = {"n_removed": int((~keep).sum()), "require_good_coverage": True,
                                    "require_number_of_cells": 1}
    raw = raw[keep].copy()
    return standardize(raw, spec, np.asarray(conditions)[keep], barcode_batches(raw.obs_names),
                       raw_conditions=labels[keep], source=path)


def parse_norman(label):
    parts = label.split("__")
    # Six published constructs append a numeric construct ID to the second
    # copy (e.g. TGFBR2_IGDCC3__TGFBR2_IGDCC3_2). It is not a third target.
    if len(parts) != 2 or (parts[0] != parts[1] and not re.fullmatch(re.escape(parts[0]) + r"_\d+", parts[1])):
        raise ValueError(f"Ambiguous Norman guide identity: {label}")
    genes = parts[0].split("_")
    if len(genes) != 2:
        raise ValueError(f"Malformed Norman guide pair: {label}")
    return canonical_condition([g for g in genes if not re.fullmatch(r"NegCtrl\d+", g)])


def load_norman(spec, source=None):
    path = directory(spec, source)
    raw = mtx_anndata(one(path, "*matrix.mtx.gz"), one(path, "*genes.tsv.gz"), one(path, "*barcodes.tsv.gz"))
    raw = require_annotation(raw, read_table(one(path, "*identities.csv.gz"), dtype=str, keep_default_na=False), "cell_barcode")
    keep = raw.obs["good_coverage"].str.lower().eq("true") & pd.to_numeric(raw.obs["number_of_cells"]).eq(1)
    raw.uns["assignment_filter"] = {"n_removed": int((~keep).sum()), "require_good_coverage": True,
                                    "require_number_of_cells": 1}
    raw = raw[keep.to_numpy()].copy()
    labels = raw.obs["guide_identity"].to_numpy()
    batches = raw.obs["gemgroup"].to_numpy()
    if not np.array_equal(np.asarray(batches, dtype=int), barcode_batches(raw.obs_names).astype(int)):
        raise ValueError("Norman gemgroup disagrees with barcode library suffix")
    return standardize(raw, spec, [parse_norman(c) for c in labels], batches,
                       raw_conditions=labels, source=path)


def load_xu(spec, source=None):
    path = directory(spec, source)
    raw = mtx_anndata(one(path, "*whole_tx_count_matrix.mtx.gz"), one(path, "*whole_tx.Genes.tsv.gz"), one(path, "*whole_tx.Barcodes.tsv.gz"))
    raw = require_annotation(raw, read_table(one(path, "*cell_metadata.csv.gz"), dtype=str, keep_default_na=False), "cell_names")
    labels = raw.obs["target_genes"].to_numpy()
    conditions = []
    for c in labels:
        if c == "NO-TARGET":
            conditions.append(CONTROL)
        elif c and not re.search(r"[;,|+]", c):
            conditions.append(canonical_condition([c]))
        else:
            conditions.append("")
    keep = np.asarray(conditions) != ""
    raw.uns["assignment_filter"] = {"n_unassigned_or_ambiguous_removed": int((~keep).sum()),
                                    "batch_source": "barcode prefix before '.' (sequencing library)"}
    raw = raw[keep].copy()
    return standardize(raw, spec, np.asarray(conditions)[keep], barcode_batches(raw.obs_names, suffix=False),
                       raw_conditions=labels[keep], source=path)


def nan_assignments(guides, guide_names, *, min_guide_umis=5, min_guide_fraction=0.0):
    """Conservative guide calling; thresholds are configurable, not claimed author calls.

    Multiple active guides to ONE gene are accepted. Multiple genes, target+NT,
    and cells with no qualifying guide are excluded. No detected guide != NT.
    """
    if min_guide_umis < 1 or not 0 <= min_guide_fraction <= 1:
        raise ValueError("Invalid guide calling thresholds")
    targets = []
    for label in guide_names:
        if re.fullmatch(r"Non-Targeting-\d+", label):
            targets.append(CONTROL)
        else:
            match = re.fullmatch(r"(.+)-\d+", label)
            if not match:
                raise ValueError(f"Unrecognized Nan guide: {label}")
            targets.append(match.group(1))
    result, status = [], []
    guides = guides.tocsr()
    for row in range(guides.shape[0]):
        start, end = guides.indptr[row:row + 2]
        values, indices = guides.data[start:end], guides.indices[start:end]
        total = float(values.sum())
        active = (values >= min_guide_umis) & (values >= total * min_guide_fraction)
        called = {targets[i] for i in indices[active]}
        if called == {CONTROL}:
            result.append(CONTROL); status.append("non-targeting")
        elif len(called) == 1:
            result.append(canonical_condition(called)); status.append("perturbed")
        else:
            result.append(""); status.append("unassigned" if not called else "mixed_or_multi_target")
    return np.asarray(result), np.asarray(status)


def load_nan(spec, source=None, *, min_guide_umis=5, min_guide_fraction=0.0):
    path = directory(spec, source)
    matrices = sorted(path.glob("*matrix.mtx.gz"))
    if not matrices:
        raise FileNotFoundError(f"No Nan matrix files in {path}")
    parts = []
    summaries = {}
    for matrix in matrices:
        prefix = matrix.name.removesuffix("matrix.mtx.gz")
        raw = mtx_anndata(matrix, path / (prefix + "features.tsv.gz"), path / (prefix + "barcodes.tsv.gz"))
        if "feature_type" not in raw.var:
            raise ValueError("Nan features must identify Gene Expression and CRISPR Guide Capture")
        is_guide = raw.var["feature_type"].eq("CRISPR Guide Capture").to_numpy()
        is_gene = raw.var["feature_type"].eq("Gene Expression").to_numpy()
        if not is_guide.any() or not is_gene.any():
            raise ValueError("Nan matrix lacks expression or guide rows")
        guide_names = raw.var.loc[is_guide, "gene_name"].to_numpy()
        guide_counts = raw.X[:, is_guide]
        condition, status = nan_assignments(guide_counts, guide_names, min_guide_umis=min_guide_umis,
                                           min_guide_fraction=min_guide_fraction)
        raw.obs["guide_total_umis"] = np.asarray(guide_counts.sum(axis=1)).ravel()
        raw.obs["guide_assignment"] = status
        # Preserve guide-level evidence without including guides in expression.
        keep = condition != ""
        summaries[prefix.rstrip("_")] = {str(k): int(v) for k, v in pd.Series(status).value_counts().items()}
        out = raw[keep, is_gene].copy()
        out.obsm["guide_counts"] = guide_counts[keep].tocsr()
        out.uns["guide_names"] = np.asarray(guide_names, dtype=str)
        batch = prefix.rstrip("_")
        out = standardize(out, spec, condition[keep], [batch] * int(keep.sum()),
                          control_types=status[keep], raw_conditions=condition[keep], source=matrix)
        parts.append(out)
    # Never silently discard features through an inner join or zero-fill a
    # missing measured panel. Replicates must have exactly the same gene set.
    reference = parts[0].var_names
    for i in range(1, len(parts)):
        if not reference.is_unique or not parts[i].var_names.is_unique or set(reference) != set(parts[i].var_names):
            raise ValueError("Nan replicate gene panels disagree")
        parts[i] = parts[i][:, reference].copy()
    guide_names = parts[0].uns["guide_names"]
    for part in parts[1:]:
        if not np.array_equal(part.uns["guide_names"], guide_names):
            raise ValueError("Nan replicate guide panels disagree")
    result = ad.concat(parts, join="inner", merge="same", uns_merge="same", index_unique=None)
    result.uns["guide_calling"] = {"min_guide_umis": min_guide_umis, "min_guide_fraction": min_guide_fraction,
                                  "replicates": summaries, "method": "thresholded_guide_counts"}
    result.uns["source"] = str(path)
    return result


def yao_assignments(path, obs_names, *, include_safe_targeting=False):
    """Stream the published gene x cell design; never infer controls from all zeros.

    Duplicate barcode strings are accepted ONLY when the entire ordered header
    exactly matches obs. Otherwise a bijection of unique full barcodes is required.
    No stripping of library suffixes or approximate positional alignment.
    """
    with gzip.open(path, "rt", encoding="utf-8-sig") as handle:
        cells = handle.readline().rstrip("\r\n").split("\t")
        obs = list(map(str, obs_names))
        if cells == obs:
            order = np.arange(len(obs))
            alignment = "exact_ordered_barcodes"
        else:
            if len(set(cells)) != len(cells) or len(set(obs)) != len(obs) or set(cells) != set(obs):
                raise ValueError("Unsafe Yao design/H5AD barcode alignment")
            positions = {c: i for i, c in enumerate(cells)}
            order = np.asarray([positions[c] for c in obs])
            alignment = "unique_full_barcode_bijection"
        targets = [set() for _ in obs]
        nt = np.zeros(len(obs), dtype=bool)
        safe = np.zeros(len(obs), dtype=bool)
        seen = set()
        for line in handle:
            label, values = line.rstrip("\r\n").split("\t", 1)
            if label in seen:
                raise ValueError(f"Duplicate Yao design row {label}")
            seen.add(label)
            values = np.fromstring(values, sep="\t")
            if len(values) != len(cells) or not np.all(np.isfinite(values)) or np.any(values < 0):
                raise ValueError("Malformed Yao perturbation row")
            called = np.flatnonzero(values[order] > 0)
            kind = label.strip().lower().replace("_", "-")
            if kind in {"non-targeting", "nontargeting", "ntc", "ctrl", "control"}:
                nt[called] = True
            elif kind == "safe-targeting":
                safe[called] = True
            else:
                for i in called:
                    targets[i].add(label)
    conditions, status = [], []
    for i, genes in enumerate(targets):
        if len(genes) == 1 and not nt[i] and not safe[i]:
            conditions.append(canonical_condition(genes)); status.append("perturbed")
        elif not genes and nt[i] and not safe[i]:
            conditions.append(CONTROL); status.append("non-targeting")
        elif not genes and safe[i] and not nt[i] and include_safe_targeting:
            conditions.append(CONTROL); status.append("safe-targeting")
        else:
            conditions.append("")
            status.append("safe-targeting_excluded" if not genes and safe[i] and not nt[i] else
                          "unassigned" if not genes and not nt[i] and not safe[i] else "mixed_or_multi_target")
    return np.asarray(conditions), np.asarray(status), alignment


def load_yao(spec, source=None, *, include_safe_targeting=False):
    path = directory(spec, source)
    raw = read_h5_counts(one(path, "*.h5ad.gz"), use_raw=True)
    condition, status, alignment = yao_assignments(one(path, "*perturbations.txt.gz"), raw.obs_names,
                                                  include_safe_targeting=include_safe_targeting)
    if "10X_channel" not in raw.obs or raw.obs["10X_channel"].isna().any():
        raise ValueError("Yao requires nonmissing 10X_channel for batch-matched controls")
    batch = raw.obs["10X_channel"].astype(str)
    if "Biological_replicate" in raw.obs:
        if raw.obs["Biological_replicate"].isna().any():
            raise ValueError("Yao biological replicate is missing")
        batch = raw.obs["Biological_replicate"].astype(str) + "/" + batch
    keep = condition != ""
    raw.uns["assignment_filter"] = {"alignment": alignment, "include_safe_targeting": include_safe_targeting,
                                    "counts_by_status": {str(k): int(v) for k, v in pd.Series(status).value_counts().items()}}
    raw.uns["count_source"] = "raw/X"
    raw.obs["guide_assignment"] = status
    raw_labels = raw.obs["Guides_collapsed_by_gene"].astype(str).to_numpy() if "Guides_collapsed_by_gene" in raw.obs else condition
    raw = raw[keep].copy()
    return standardize(raw, spec, condition[keep], batch.to_numpy()[keep],
                       control_types=status[keep], raw_conditions=raw_labels[keep], source=path)
