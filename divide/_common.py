"""Shared annotation, eligibility, control-derived HVGs and artifact serialization.

All random operations use seed 0. Ratios refer to perturbation conditions for
within-dataset tasks; controls are excluded from ratio denominators. Cell-line
transfer uses condition-preserving, batch-stratified cell validation.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import gc
import hashlib
import json
import math
from pathlib import Path
import pickle
import random
import re

import anndata as ad
import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from data.preprocessing import CONTROL, _collapse_genes, control_pools, control_means
from data.registry import load_dataset, dataset_adapter

ROOT = Path(__file__).resolve().parent.parent
RESULT = ROOT / "divide" / "result"
SEED = 0
SINGLE_KEYS = ("adamson", "nan_gwas", "nan_rqc", "xu", "yao_kd", "yao_ko")
CELL_KEYS = ("replogle_k562", "replogle_rpe1", "nadig_hepg2", "nadig_jurkat")


def seed_everything():
    random.seed(SEED)
    np.random.seed(SEED)


def log(message):
    print(message, flush=True)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def strings(values):
    return np.asarray(list(values), dtype=str)


def subset_rows_owned(raw, keep):
    """Consume a count-only AnnData and compact retained CSR rows in place.

    Existing data buffers are reused to avoid simultaneously holding two large
    full-panel matrices. Observation order and all observation metadata remain
    aligned. This helper is restricted to the pre-normalization count stage.
    """
    keep = np.asarray(keep, dtype=bool)
    if keep.shape != (raw.n_obs,) or not keep.any():
        raise ValueError("Row eligibility must retain at least one observation")
    if keep.all():
        return raw
    if raw.layers or raw.raw is not None:
        raise ValueError("In-place row compaction requires count-only input")
    matrix = raw.X.tocsr(copy=False)
    lengths = np.diff(matrix.indptr)[keep]
    indptr = np.empty(int(keep.sum()) + 1, dtype=matrix.indptr.dtype)
    indptr[0] = 0
    np.cumsum(lengths, out=indptr[1:])
    change = np.diff(np.r_[False, keep, False].astype(np.int8))
    starts, ends = np.flatnonzero(change == 1), np.flatnonzero(change == -1)
    destination = 0
    for left_row, right_row in zip(starts, ends):
        left, right = int(matrix.indptr[left_row]), int(matrix.indptr[right_row])
        for source in range(left, right, 4_000_000):
            end = min(source + 4_000_000, right)
            n = end - source
            if destination != source:
                matrix.data[destination:destination+n] = matrix.data[source:end].copy()
                matrix.indices[destination:destination+n] = matrix.indices[source:end].copy()
            destination += n
    x = sparse.csr_matrix((matrix.data[:destination], matrix.indices[:destination], indptr),
                           shape=(int(keep.sum()), raw.n_vars), copy=False)
    return ad.AnnData(x, obs=raw.obs.iloc[np.flatnonzero(keep)].copy(), var=raw.var.copy(),
                      uns=dict(raw.uns), obsm={k: v[keep].copy() for k, v in raw.obsm.items()})


class GeneNormalizer:
    """HGNC approved symbols, unambiguous previous symbols, aliases and IDs.

    Approved symbols take precedence over aliases. Ambiguous previous symbols
    or aliases are left unresolved rather than assigned arbitrarily. The exact
    annotation snapshot is recorded by SHA-256 in every result.
    """
    def __init__(self, path):
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"HGNC annotation is required: {self.path}")
        table = pd.read_csv(self.path, sep="\t", dtype=str, keep_default_na=False)
        if not {"symbol", "status"}.issubset(table):
            raise ValueError("HGNC annotation requires symbol and status columns")
        table = table[table.status.eq("Approved")]
        self.official = set(table.symbol)
        previous, aliases, ids = defaultdict(set), defaultdict(set), defaultdict(set)
        for row in table.to_dict("records"):
            symbol = row["symbol"]
            for field, target in (("prev_symbol", previous), ("alias_symbol", aliases),
                                  ("ensembl_gene_id", ids), ("uniprot_ids", ids), ("hgnc_id", ids)):
                for token in row.get(field, "").split("|"):
                    if token:
                        target[token].add(symbol)
        self.lookup = {k: next(iter(v)) for k, v in aliases.items() if len(v) == 1}
        # A known ambiguous previous symbol must not fall through to an alias.
        for k, v in previous.items():
            self.lookup.pop(k, None)
            if len(v) == 1:
                self.lookup[k] = next(iter(v))
        self.lookup.update({k: next(iter(v)) for k, v in ids.items() if len(v) == 1})
        self.lookup.update({g: g for g in self.official})
        self.metadata = {"source": str(self.path), "sha256": sha256(self.path),
                         "method": "HGNC_approved_symbols_unambiguous_previous_symbols_aliases_and_identifiers"}

    def resolve(self, name):
        value = str(name).strip().strip('"').strip("'")
        if re.fullmatch(r"ENSG\d+\.\d+", value):
            value = value.split(".")[0]
        return self.lookup.get(value, value)


class PriorCoverage:
    def __init__(self, normalizer, prior_root):
        root = Path(prior_root)
        self.normalizer = normalizer
        paths = {"GO": root / "go/gene2go_all.pkl",
                 "GenePT": root / "GenePT_emebdding_v2/GenePT_gene_embedding_ada_text.pickle",
                 "genotypeVAE": root / "genotypeVAE/gene.npy"}
        self.identifiers, self.metadata = {}, {}
        for name, path in paths.items():
            if name == "genotypeVAE":
                values = np.load(path, allow_pickle=False).astype(str)
            else:
                with path.open("rb") as handle:
                    obj = pickle.load(handle)
                if not isinstance(obj, dict):
                    raise ValueError(f"{name} prior must be a gene-keyed dictionary")
                values = [str(k) for k, v in obj.items() if len(v) > 0]
                del obj
                gc.collect()
            candidates = defaultdict(list)
            for value in values:
                candidates[normalizer.resolve(value)].append(str(value))
            self.identifiers[name] = {g: g if g in keys else sorted(keys)[0]
                                      for g, keys in candidates.items()}
            self.metadata[name] = {"path": str(path), "sha256": sha256(path),
                                   "n_source_identifiers": len(values), "n_canonical_genes": len(candidates)}
            log(f"[Prior coverage] {name}: {len(values):,} identifiers; {len(candidates):,} normalized genes.")
        self.genes = {k: set(v) for k, v in self.identifiers.items()}

    def target_identifiers(self, genes):
        genes = sorted(set(genes))
        return {"gene_name": strings(genes), **{
            name: strings(self.identifiers[name][g] for g in genes) for name in self.identifiers}}


def load_and_normalize(key, args, priors):
    """Canonicalize counts and targets before eligibility or condition splitting."""
    source = None
    if args.data_root is not None:
        source = Path(args.data_root) / dataset_adapter(key).SPEC.relative_source
    log(f"\n[Dataset] Loading {key}; seed = {SEED}.")
    raw = load_dataset(key, source)
    symbols = raw.var["gene_name"].astype(str).to_numpy()
    names = set(symbols)
    names.update(g for c in raw.obs.condition if c != CONTROL for g in c.split("+"))
    mapping = {g: priors.normalizer.resolve(g) for g in names}
    n_changed = sum(g != value for g, value in mapping.items())
    raw.var["source_gene_name"] = symbols
    raw = _collapse_genes(raw, mapping)
    raw.uns["gene_normalization"] = {**priors.normalizer.metadata, "n_identifiers_changed": n_changed}
    totals = np.asarray(raw.X.sum(axis=1)).ravel()
    raw.obs["normalization_total_counts"] = totals
    valid = np.isfinite(totals) & (totals > 0)
    log(f"[Cell quality control] {key}: removed {int((~valid).sum()):,} zero-count cells.")
    if not valid.all():
        raw = subset_rows_owned(raw, valid)
    pools = control_pools(raw, require_all=False)
    orphan = ~raw.obs.control_pool.isin(pools).to_numpy()
    orphan_batches = sorted(raw.obs.loc[orphan, "batch"].unique())
    log(f"[Control availability] {key}: {len(orphan_batches)} batches without controls; {int(orphan.sum()):,} affected cells.")
    if orphan.any():
        if args.missing_control_policy == "error":
            raise ValueError(f"{key}: no within-batch controls for {orphan_batches}")
        raw = subset_rows_owned(raw, ~orphan)
    raw.uns["pre_split_quality_control"] = {"n_zero_count_cells_removed": int((~valid).sum()),
                                            "n_orphan_cells_removed": int(orphan.sum()),
                                            "orphan_batches": strings(orphan_batches)}
    log(f"[Gene nomenclature] {key}: {n_changed:,} identifiers changed; {raw.n_vars:,} unique expression genes.")
    return filter_conditions(raw, priors, key, single_only=key != "norman")


def filter_conditions(raw, priors, key, *, single_only=False):
    counts = raw.obs.loc[~raw.obs.is_control, "condition"].value_counts()
    panel = set(raw.var_names)
    reasons = {"absent_from_GO": [], "absent_from_GenePT": [], "absent_from_genotypeVAE": [],
               "target_absent_from_expression": [], "fewer_than_50_cells": [], "unsupported_target_count": []}
    for condition, n in counts.items():
        genes = condition.split("+")
        for name in priors.genes:
            if any(g not in priors.genes[name] for g in genes):
                reasons[f"absent_from_{name}"].append(condition)
        if any(g not in panel for g in genes):
            reasons["target_absent_from_expression"].append(condition)
        if n < 50:
            reasons["fewer_than_50_cells"].append(condition)
        if len(genes) not in ({1} if single_only else {1, 2}):
            reasons["unsupported_target_count"].append(condition)
    removed = set()
    report = {"n_conditions_before": len(counts), "reasons": {}}
    for reason, values in reasons.items():
        unique = set(values)
        exclusive = unique - removed
        report["reasons"][reason] = {"n_conditions_independent": len(unique),
                                    "n_cells_independent": int(counts.reindex(sorted(unique)).sum()),
                                    "n_additional_conditions_sequential": len(exclusive),
                                    "conditions": strings(sorted(unique))}
        log(f"[Eligibility] {key}: {reason}: {len(unique)} conditions independently; {len(exclusive)} additional exclusions.")
        removed.update(unique)
    report.update(n_conditions_removed=len(removed), n_conditions_retained=len(counts) - len(removed),
                  n_perturbed_cells_removed=int(counts.reindex(sorted(removed)).sum()), minimum_cells_inclusive=50)
    log(f"[Eligibility summary] {key}: removed {len(removed)}/{len(counts)} conditions; retained {len(counts)-len(removed)}; threshold >= 50 cells.")
    raw = subset_rows_owned(raw, ~raw.obs.condition.isin(removed).to_numpy())
    if not np.any(~raw.obs.is_control):
        raise ValueError(f"{key}: no perturbation conditions remain after eligibility filtering")
    raw.uns["filtering"] = report
    raw.uns["prior_coverage"] = priors.metadata
    control_pools(raw)
    return raw


def conditions(raw):
    return sorted(raw.obs.loc[~raw.obs.is_control, "condition"].unique())


def target_union(items):
    return set(g for c in items if c != CONTROL for g in c.split("+"))


def control_hvgs(raw, *, n_hvg=2000, target_sum=10000.0, candidates=None):
    """Seurat-style binned normalized dispersion, computed from controls only.

    Library normalization uses totals from the complete canonical expression
    panel, before candidate gene restriction. No perturbed expression is used.
    Twenty equal-width bins of log1p(mean) are used; ties are broken by symbol.
    """
    genes = sorted(set(raw.var_names) if candidates is None else set(candidates))
    if len(genes) < n_hvg:
        raise ValueError(f"Only {len(genes)} candidate genes are available for {n_hvg} HVGs")
    ctrl = raw.obs.is_control.to_numpy(dtype=bool)
    if ctrl.sum() < 2:
        raise ValueError("At least two control cells are required for HVG estimation")
    positions = raw.var_names.get_indexer(genes)
    if np.any(positions < 0):
        raise ValueError("HVG candidates are absent from the expression panel")
    x = raw.X[ctrl][:, positions].astype(np.float64)
    totals = raw.obs.loc[ctrl, "normalization_total_counts"].to_numpy(dtype=float)
    x = x.multiply((target_sum / totals)[:, None]).tocsr()
    mean = np.asarray(x.mean(axis=0)).ravel()
    var = (np.asarray(x.power(2).mean(axis=0)).ravel() - mean ** 2) * x.shape[0] / (x.shape[0] - 1)
    disp = np.full(len(genes), np.nan)
    positive = (mean > 0) & (var > 0)
    disp[positive] = np.log(var[positive] / mean[positive])
    frame = pd.DataFrame({"gene": genes, "mean": np.log1p(mean), "dispersion": disp})
    frame["bin"] = pd.cut(frame["mean"], bins=20)
    grouped = frame.groupby("bin", observed=True)["dispersion"]
    average = grouped.transform("mean")
    std = grouped.transform("std")
    score = (frame.dispersion - average) / std
    score = score.mask(std.isna() & frame.dispersion.notna(), 1.0)
    score = score.fillna(0.0).to_numpy(copy=True)
    # Unexpressed controls cannot outrank expressed genes with negative scores.
    score[~positive] = -np.inf
    order = np.lexsort((np.asarray(genes), -score))[:n_hvg]
    return [genes[i] for i in order]


def panel_for(raw, args, *, candidates=None, required_targets=None):
    hvgs = control_hvgs(raw, n_hvg=args.n_hvg, target_sum=args.target_sum, candidates=candidates)
    targets = target_union(conditions(raw)) if required_targets is None else set(required_targets)
    available = set(raw.var_names) if candidates is None else set(candidates)
    if not targets <= available:
        raise ValueError(f"Required targets are absent from the candidate panel: {sorted(targets - available)}")
    panel = hvgs + sorted(targets - set(hvgs))
    log(f"[Gene panel] {raw.obs.dataset.iloc[0]}: {len(hvgs)} control-derived HVGs + {len(panel)-len(hvgs)} additional targets = {len(panel)} genes.")
    return panel, hvgs


def normalize_panel(raw, panel, args):
    """Consume raw counts, retaining full-panel library-size denominators.

    The source expression buffer is released after gene slicing, before the
    selected count layer is copied. The supplied AnnData is consumed.
    """
    out = raw[:, panel].copy()
    raw.X = None
    denominator = out.obs.normalization_total_counts.to_numpy(dtype=float)
    out.layers["counts"] = out.X.copy()
    scale = args.target_sum / denominator
    for start in range(0, out.n_obs, 2048):
        end = min(start + 2048, out.n_obs)
        left, right = out.X.indptr[start], out.X.indptr[end]
        out.X.data[left:right] *= np.repeat(scale[start:end], np.diff(out.X.indptr[start:end+1]))
    np.log1p(out.X.data, out=out.X.data)
    out.uns["expression_state"] = "log1p_normalized"
    out.uns["log1p"] = {"base": None}
    out.uns["normalization"] = {"target_sum": args.target_sum, "denominator": "complete_canonical_expression_panel",
                                 "hvg_method": "seurat_binned_normalized_dispersion_controls_only",
                                 "n_hvg": args.n_hvg, "batch_correction": "none"}
    out.var["is_perturbation_target"] = out.var_names.isin(target_union(conditions(out)))
    return out


def condition_split(items):
    items = np.asarray(sorted(items))
    if len(items) < 4:
        raise ValueError("At least four eligible conditions are required for train/validation/test partitioning")
    shuffled = np.random.default_rng(SEED).permutation(items)
    n_test = math.ceil(0.30 * len(items))
    n_val = math.ceil(0.10 * (len(items) - n_test))
    test, val, train = shuffled[:n_test], shuffled[n_test:n_test+n_val], shuffled[n_test+n_val:]
    return {"train": sorted(train), "val": sorted(val), "test": sorted(test)}


def annotate_conditions(out, split, *, task, test_groups=None):
    lookup = {c: label for label, values in split.items() for c in values}
    lookup[CONTROL] = "train"
    out.obs["split"] = out.obs.condition.map(lookup)
    if out.obs.split.isna().any():
        raise ValueError("Unassigned conditions in split annotations")
    out.obs["test_subgroup"] = "not_test"
    if test_groups is not None:
        group_map = {c: group for group, values in test_groups.items() for c in values}
        out.obs["test_subgroup"] = out.obs.condition.map(group_map).fillna("not_test")
    out.uns["benchmark"] = {"task": task, "seed": SEED, "split_unit": "perturbation_condition",
                             "test_fraction": 0.30, "validation_fraction_of_training": 0.10,
                             "rounding": "ceil_for_test_and_validation", "controls_in_training": True,
                             "conditions": {k: strings(v) for k, v in split.items()}}
    if test_groups is not None:
        out.uns["benchmark"]["test_subgroups"] = {k: strings(v) for k, v in test_groups.items()}
        out.uns["benchmark"]["subgroup_definition"] = "combo_seenK counts K targets observed in final training perturbations"
    return out


def add_control_metadata(out):
    pools = control_pools(out)
    means = control_means(out)
    pool_ids = sorted(pools)
    out.uns["control_pools"] = {f"pool_{i:04d}": {"key": key, "row_indices": pools[key],
                                                               "n_cells": len(pools[key])}
                                 for i, key in enumerate(pool_ids)}
    out.varm["control_means"] = np.column_stack([means[key] for key in pool_ids]).astype(np.float32)
    out.uns["control_mean_columns"] = strings(pool_ids)
    out.obs["n_pool_controls"] = out.obs.control_pool.map({key: len(rows) for key, rows in pools.items()}).astype(int)
    out.uns["control_matching"] = "strict_dataset_cell_line_experimental_batch; no cross-batch fallback"


def serializable(obj):
    if isinstance(obj, dict):
        return {str(k): serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, np.ndarray)):
        return [serializable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path, payload):
    Path(path).write_text(json.dumps(serializable(payload), ensure_ascii=True, indent=2), encoding="utf-8")


def gene_panel_table(out, genes, hvgs, hvg_source):
    """Describe an ordered panel without using expression or differential expression.

    panel_index and matrix_index are zero-based. HVG ranks are one-based, with
    zero indicating no applicable rank (including a fold-union panel).
    """
    genes = list(map(str, genes))
    if len(set(genes)) != len(genes) or not out.var_names.is_unique:
        raise ValueError("Gene panels and expression columns must have unique identifiers")
    positions = out.var_names.get_indexer(genes)
    if np.any(positions < 0):
        raise ValueError("Exported panel genes are absent from the expression matrix")
    var = out.var.iloc[positions]
    table = pd.DataFrame({"panel_index": np.arange(len(genes)),
                          "matrix_index": positions, "gene_name": genes})
    for column in ("gene_id", "source_gene_name", "n_source_features"):
        if column in var:
            table[column] = var[column].to_numpy()
    if hvgs is not None:
        hvgs = list(map(str, hvgs))
        if len(set(hvgs)) != len(hvgs) or not set(hvgs) <= set(genes):
            raise ValueError("HVG identifiers must be unique members of the exported panel")
        rank = {gene: i + 1 for i, gene in enumerate(hvgs)}
        table["is_hvg"] = [gene in rank for gene in genes]
        table["hvg_rank"] = [rank.get(gene, 0) for gene in genes]
    else:
        columns = [c for c in var if c.startswith("hvg_fold_")]
        table["is_hvg"] = var[columns].any(axis=1).to_numpy() if columns else False
        table["hvg_rank"] = 0
    table["is_perturbation_target"] = (var["is_perturbation_target"].to_numpy(dtype=bool)
                                        if "is_perturbation_target" in var else False)
    table["is_target_added"] = table.is_perturbation_target & ~table.is_hvg
    table["inclusion_reason"] = np.select(
        [table.is_hvg & table.is_perturbation_target, table.is_hvg, table.is_perturbation_target],
        ["HVG_and_target", "HVG_only", "target_added"], default="panel_member")
    table["hvg_source"] = hvg_source
    for column in var:
        if column.startswith(("panel_fold_", "hvg_fold_")):
            table[column] = var[column].to_numpy(dtype=bool)
    return table


def write_gene_panels(out, folder, key):
    """Export dataset and target-fold panels using metadata only.

    out may be AnnData or a lightweight metadata object with var, var_names and
    uns attributes. The union-panel order matches the stored matrix; each fold
    table additionally maps its own ordered columns to the stored matrix.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    folds = out.uns.get("benchmark", {}).get("folds", {})
    panel = out.uns.get("gene_panel", {})
    specifications = []
    if folds:
        specifications.append((key, list(out.var_names), None,
                               "fold_specific_target_cell_line_controls", "fold_union"))
        # Each fold sidecar is written from its target dataset so that source
        # feature identifiers correspond to the stated HVG source cell line.
        if key in folds:
            fold = folds[key]
            specifications.append((f"fold_{key}", fold["ordered_genes"], fold["hvg_genes"],
                                   f"{key}:target_cell_line_controls_only", "target_fold"))
    else:
        if "ordered_genes" not in panel or "hvg_genes" not in panel:
            raise ValueError("Gene-panel metadata are required for annotated panel export")
        if list(panel["ordered_genes"]) != list(out.var_names):
            raise ValueError("Dataset panel order does not match the stored matrix columns")
        specifications.append((key, panel["ordered_genes"], panel["hvg_genes"],
                               str(panel.get("hvg_source", "dataset_controls")), "dataset"))
    exports = {}
    for stem, genes, hvgs, source, scope in specifications:
        table = gene_panel_table(out, genes, hvgs, source)
        files = {"ordered_gene_list": f"{stem}.genes.txt", "annotation_table": f"{stem}.genes.tsv",
                 "metadata": f"{stem}.gene_panel.json"}
        (folder / files["ordered_gene_list"]).write_text("\n".join(table.gene_name) + "\n", encoding="utf-8")
        table.to_csv(folder / files["annotation_table"], sep="\t", index=False)
        metadata = {"dataset": key, "scope": scope, "n_genes": len(table),
                    "n_hvg": int(table.is_hvg.sum()),
                    "n_perturbation_targets": int(table.is_perturbation_target.sum()),
                    "n_additional_targets": int(table.is_target_added.sum()),
                    "ordered_genes": strings(table.gene_name),
                    "hvg_genes": strings(table.loc[table.is_hvg, "gene_name"]),
                    "hvg_source": source, "files": files, "panel_index_base": 0,
                    "matrix_index_base": 0, "hvg_rank_base": 1,
                    "matrix_index_reference": f"columns_of_{key}.h5ad",
                    "hvg_membership": "selected_in_any_fold" if scope == "fold_union" else "selected_in_this_panel",
                    "hvg_rank_zero_meaning": "not_selected_or_not_applicable_for_fold_union",
                    "hvg_method": "seurat_binned_normalized_dispersion_controls_only",
                    "gene_normalization": out.uns.get("gene_normalization", {}), "seed": SEED}
        write_json(folder / files["metadata"], metadata)
        exports[stem] = {k: v for k, v in metadata.items() if k not in {"ordered_genes", "hvg_genes", "gene_normalization"}}
        log(f"[Gene panel export] {stem}: {len(table)} genes; {int(table.is_hvg.sum())} HVGs; {int(table.is_target_added.sum())} additional targets; scope = {scope}.")
    return exports


def write_artifact(out, folder, key, priors, *, overwrite=False):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{key}.h5ad"
    if dest.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite an existing result: {dest}; use --overwrite explicitly")
    out.var["panel_index"] = np.arange(out.n_vars, dtype=np.int64)
    out.uns["gene_panel_exports"] = write_gene_panels(out, folder, key)
    add_control_metadata(out)
    out.uns["prior_target_identifiers"] = priors.target_identifiers(target_union(conditions(out)))
    # All dataframe names and metadata keys remain compatible with H5AD writers.
    out.obs.index.name = None
    out.var.index.name = None
    out.write_h5ad(dest, compression="gzip")
    # Reopen the actual artifact and verify critical persistence contracts.
    with h5py.File(dest, "r") as check:
        shape = tuple(check["X"].attrs.get("shape", ()))
        if shape != out.shape or not {"batch", "cell_line", "control_pool", "condition", "is_control"} <= set(check["obs"]):
            raise RuntimeError(f"Artifact verification failed: {dest}")
        if "counts" not in check["layers"] or "control_pools" not in check["uns"]:
            raise RuntimeError(f"Required control/count metadata are missing: {dest}")
    out.obs.to_csv(folder / f"{key}.cells.tsv.gz", sep="\t", compression="gzip", index_label="cell_id")
    summary = {"dataset": key, "n_cells": out.n_obs, "n_genes": out.n_vars,
               "filtering": out.uns["filtering"], "benchmark": out.uns["benchmark"],
               "gene_panel_exports": out.uns["gene_panel_exports"],
               "control_pool_sizes": {key: len(rows) for key, rows in control_pools(out).items()}}
    write_json(folder / f"{key}.split.json", summary)
    log(f"[Artifact] Saved and verified {dest}: {out.n_obs:,} cells; {out.n_vars:,} genes.")


def parser(description):
    result = argparse.ArgumentParser(description=description)
    result.add_argument("--data-root", type=Path, help="Override the data/dataset directory.")
    result.add_argument("--prior-root", type=Path, default=ROOT / "baseline_priori")
    result.add_argument("--gene-annotation", type=Path, default=ROOT / "baseline_priori/gene_annotations/hgnc_complete_set.txt")
    result.add_argument("--output-dir", type=Path, default=RESULT)
    result.add_argument("--n-hvg", type=int, default=2000)
    result.add_argument("--target-sum", type=float, default=10000.0)
    result.add_argument("--missing-control-policy", choices=("drop", "error"), default="drop",
                        help="Exclude and report batches without controls, or stop; never borrow another batch.")
    result.add_argument("--overwrite", action="store_true")
    return result


def initialize(args):
    seed_everything()
    if args.n_hvg < 1 or not np.isfinite(args.target_sum) or args.target_sum <= 0:
        raise ValueError("n_hvg and target_sum must be positive")
    return PriorCoverage(GeneNormalizer(args.gene_annotation), args.prior_root)
