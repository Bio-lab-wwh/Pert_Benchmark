"""Cache condition-level test differential expression for all three benchmarks.

Each test perturbation is compared ONCE against the complete eligible training
control pool in the same dataset and cell line, on the exact fold gene panel.
All test cells of that perturbation are pooled across experimental batches.
Two-sided asymptotic Mann--Whitney U (Wilcoxon rank-sum), tie correction and
continuity correction are followed by ONE BH correction across the COMPLETE
panel per perturbation; significant genes satisfy q < 0.05 by default.
Use --no-continuity-correction to match the older GPM script instead.

References:
  https://github.com/ArcInstitute/cell-eval
  https://github.com/ArcInstitute/pdex
  https://github.com/ArcInstitute/numba-mwu

No dataset or cell line is pooled with another. Cross-cell tasks use the TARGET
fold panel, never the stored union panel. X is already normalized/log1p and is
not transformed again before testing. Log2 fold change uses the ratio of
expm1(mean(log1p expression)), matching State's exp_post_agg=True convention.
Both-zero means yield 0; one-sided zeros retain signed infinity.

Each condition NPZ contains ONE gene-aligned vector per statistic, a DE mask,
cell counts and source row indices. Batch composition is retained for diagnosis
but does not define separate tests. No batch correction or covariate adjustment
is claimed: Wilcoxon and BH do not automatically remove batch confounding.
There is no union of independently selected batch DE sets, cell pairing or
random subsampling. Changed method signatures invalidate prior batch caches.

Run: python evaluate/DE_genes.py --division-root /data1/wangwenhao/Pert_Benchmark/divide/result
Outputs: condition NPZ caches, significant_genes.tsv.gz, summary.json,
condition_summary.tsv, batch_summary.tsv (composition ONLY), and coverage.tsv.
Dependencies: project data/requirements.txt; no cell-eval installation required.
"""
from __future__ import annotations

if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
from collections import OrderedDict
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import mannwhitneyu
try:
    from anndata.io import read_elem
except ImportError:
    from anndata.experimental import read_elem

ROOT = Path(__file__).resolve().parent.parent
TASKS = ("double_pert", "unseen_pert", "unseen_cell")
VERSION = "state_mwu_bh_condition_pooled_v2"


def log(message):
    print(message, flush=True)


def json_write(path, payload):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=True, allow_nan=False), encoding="utf-8")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def bh_adjust(p):
    p = np.asarray(p, dtype=np.float64)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("BH correction requires a finite vector of valid P values")
    order = np.argsort(p, kind="stable")
    q = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p)+1))[::-1])[::-1]
    result = np.empty_like(q)
    result[order] = np.minimum(q, 1)
    return result


class ExpressionFile:
    """Read only obs/var/relevant uns and selected X rows; never load layers."""
    def __init__(self, path):
        self.path = Path(path)
        self.handle = h5py.File(path, "r")
        self.control_cache = OrderedDict()
        self.control_cache_bytes = 0
        try:
            f = self.handle
            self.obs = read_elem(f["obs"])
            self.var = read_elem(f["var"])
            self.uns = {key: read_elem(f[f"uns/{key}"]) for key in
                        ("benchmark", "gene_panel", "expression_state", "normalization", "dataset_spec")
                        if f"uns/{key}" in f}
            if self.uns.get("expression_state") != "log1p_normalized":
                raise ValueError(f"Expected log1p-normalized X in {path}; refusing automatic transformations")
            required = {"condition", "is_control", "dataset", "cell_line", "batch"}
            if not required <= set(self.obs):
                raise ValueError(f"Missing observation annotations: {required - set(self.obs)}")
            if self.obs[list(required)].isna().any().any():
                raise ValueError("Missing condition, control, cell-line or batch annotations")
            if not self.obs_names_unique or not self.var.index.is_unique:
                raise ValueError("Cell and gene identifiers must be unique")
            self.ctrl = self.obs.is_control.to_numpy(dtype=bool)
            if not np.array_equal(self.ctrl, self.obs.condition.astype(str).eq("ctrl").to_numpy()):
                raise ValueError("Control flags disagree with condition labels")
            self.x = f["X"]
            self.sparse_format = str(self.x.attrs.get("encoding-type", "")) if isinstance(self.x, h5py.Group) else "dense"
            if self.sparse_format not in {"csr_matrix", "dense"}:
                raise ValueError("Supported expression encodings are dense or CSR H5AD X")
            self.indptr = self.x["indptr"][:] if self.sparse_format == "csr_matrix" else None
        except BaseException:
            self.handle.close()
            raise

    @property
    def obs_names_unique(self):
        return self.obs.index.is_unique

    def close(self):
        self.control_cache.clear()
        self.handle.close()

    def cached_controls(self, rows, columns, args):
        """Cache bounded dense control panels; never cache full expression files."""
        limit = int(args.control_cache_mib * 1024**2)
        if len(rows) * len(columns) * 8 > limit:
            return None
        key = (np.asarray(rows, dtype=np.int64).tobytes(), np.asarray(columns, dtype=np.int64).tobytes())
        if key in self.control_cache:
            self.control_cache.move_to_end(key)
            return self.control_cache[key]
        values = self.dense(rows, columns, args.chunk_rows)
        while self.control_cache and self.control_cache_bytes + values.nbytes > limit:
            _, old = self.control_cache.popitem(last=False)
            self.control_cache_bytes -= old.nbytes
        self.control_cache[key] = values
        self.control_cache_bytes += values.nbytes
        return values

    def dense(self, rows, columns, chunk_rows):
        rows = np.asarray(rows, dtype=int)
        result = np.empty((len(rows), len(columns)), dtype=np.float64)
        for start in range(0, len(rows), chunk_rows):
            selected = rows[start:start+chunk_rows]
            if self.sparse_format == "dense":
                block = self.x[selected, :][:, columns]
            else:
                # Concatenate contiguous row runs to limit HDF5 calls, without
                # reading other conditions or the full count layer.
                pieces = []
                boundaries = np.r_[0, np.flatnonzero(np.diff(selected) != 1)+1, len(selected)]
                for left, right in zip(boundaries[:-1], boundaries[1:]):
                    first, last = selected[left], selected[right-1]+1
                    a, b = int(self.indptr[first]), int(self.indptr[last])
                    ptr = self.indptr[first:last+1] - a
                    piece = sparse.csr_matrix((self.x["data"][a:b], self.x["indices"][a:b], ptr),
                                               shape=(last-first, len(self.var)))
                    pieces.append(piece[:, columns])
                block = sparse.vstack(pieces, format="csr").toarray()
            if not np.isfinite(block).all() or np.any(block < 0):
                raise ValueError("Expression contains nonfinite or negative values")
            result[start:start+len(selected)] = block
        return result


def context_specs(data, task):
    benchmark = data.uns.get("benchmark", {})
    if task == "unseen_cell":
        folds = benchmark.get("folds", {})
        if not folds:
            raise ValueError("Cross-cell benchmark is missing fold-specific panels")
        return [(key, value["split_column"], list(map(str, value["ordered_genes"])))
                for key, value in sorted(folds.items())]
    panel = data.uns.get("gene_panel", {}).get("ordered_genes")
    if panel is None:
        raise ValueError("Benchmark is missing the ordered evaluation gene panel")
    return [("default", "split", list(map(str, panel)))]


def de_comparison(data, pert_rows, ctrl_rows, columns, args):
    """Gene-blocked MWU; BH is applied once across the entire panel, not per block."""
    n_genes = len(columns)
    result = {key: np.empty(n_genes, dtype=np.float64) for key in
              ("p_values", "statistic", "mean_perturbed", "mean_control", "mean_effect", "log2_fold_change")}
    limit = int(args.control_cache_mib * 1024**2)
    full_x = data.dense(pert_rows, columns, args.chunk_rows) if len(pert_rows) * n_genes * 8 <= limit else None
    full_y = data.cached_controls(ctrl_rows, columns, args)
    width = max(1, min(args.gene_chunk, args.max_rank_elements // (len(pert_rows)+len(ctrl_rows))))
    for start in range(0, n_genes, width):
        stop = min(start+width, n_genes)
        selected = columns[start:stop]
        x = full_x[:, start:stop] if full_x is not None else data.dense(pert_rows, selected, args.chunk_rows)
        y = full_y[:, start:stop] if full_y is not None else data.dense(ctrl_rows, selected, args.chunk_rows)
        with np.errstate(divide="ignore", invalid="ignore"):
            test = mannwhitneyu(x, y, axis=0, method="asymptotic", alternative="two-sided",
                               use_continuity=not args.no_continuity_correction)
        p = np.asarray(test.pvalue)
        # With no continuity correction, all-tied genes can produce NaN.
        all_tied = (np.ptp(x, axis=0) == 0) & (np.ptp(y, axis=0) == 0) & (x[0] == y[0])
        p = np.where(all_tied, 1.0, p)
        if not np.isfinite(p).all():
            raise ValueError("Nonfinite MWU P values outside all-tied comparisons")
        mean_x, mean_y = x.mean(axis=0), y.mean(axis=0)
        with np.errstate(divide="ignore", invalid="ignore"):
            lfc = np.log2(np.expm1(mean_x) / np.expm1(mean_y))
        lfc[(mean_x == 0) & (mean_y == 0)] = 0
        for key, value in (("p_values", p), ("statistic", test.statistic),
                           ("mean_perturbed", mean_x), ("mean_control", mean_y),
                           ("mean_effect", mean_x-mean_y), ("log2_fold_change", lfc)):
            result[key][start:stop] = value
    result["q_values"] = bh_adjust(result["p_values"])
    result["is_de"] = result["q_values"] < args.fdr
    return result


def signature(data, task, fold, split, genes, condition, args, *, control_batch=None, min_abs_log2fc=0.0):
    stat = data.path.stat()
    payload = {"version": VERSION, "source": str(data.path.resolve()), "size": stat.st_size,
               "mtime_ns": stat.st_mtime_ns, "task": task, "fold": fold, "split": split,
               "genes": genes, "condition": condition, "fdr": args.fdr,
               "continuity": not args.no_continuity_correction,
               "scipy_version": importlib.metadata.version("scipy"),
               "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if control_batch is not None:
        payload["control_batch"] = control_batch
    if min_abs_log2fc:
        payload["min_abs_log2fc"] = min_abs_log2fc
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def atomic_npz(path, arrays):
    temp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    try:
        np.savez_compressed(temp, **arrays)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def process_context(data, task, fold, split_column, genes, args, *, control_batch=None, min_abs_log2fc=0.0):
    if split_column not in data.obs:
        raise ValueError(f"Missing split column {split_column}")
    labels = data.obs[split_column].astype(str).to_numpy()
    condition_values = data.obs.condition.astype(str).to_numpy()
    test = (labels == "test") & ~data.ctrl
    conditions = sorted(set(condition_values[test]))
    if not conditions:
        return None
    if not genes or len(set(genes)) != len(genes):
        raise ValueError("Evaluation panel is empty or contains duplicate genes")
    columns = data.var.index.get_indexer(genes)
    if np.any(columns < 0):
        raise ValueError("Evaluation panel genes are absent from X")
    datasets = set(data.obs.dataset.astype(str))
    cell_lines = set(data.obs.cell_line.astype(str))
    if len(datasets) != 1 or len(cell_lines) != 1:
        raise ValueError("Expected one dataset and one cell line per H5AD artifact; never pool biological contexts")
    dataset = next(iter(datasets))
    cell_line = next(iter(cell_lines))
    if task == "unseen_cell" and dataset != fold:
        raise ValueError("Source-cell perturbations must not be test observations in a target-cell fold")
    batch_values = data.obs.batch.astype(str).to_numpy(dtype=str)
    if control_batch is None:
        if np.any(data.ctrl & (labels != "train")):
            raise ValueError("Prepared benchmark controls must all be assigned to training")
        controls = np.flatnonzero(data.ctrl & (labels == "train"))
        control_scope = "complete_training_control_pool_same_dataset_and_cell_line"
        batch_handling = "pooled_across_batches_composition_saved_no_explicit_batch_adjustment"
    else:
        if set(batch_values[test]) != {control_batch}:
            raise ValueError(f"Test perturbations must come from the reference batch {control_batch}")
        controls = np.flatnonzero(data.ctrl & (batch_values == control_batch))
        control_scope = "complete_non_targeting_control_pool_in_target_library"
        batch_handling = "test_perturbations_compared_with_controls_from_same_library"
    if not len(controls):
        raise ValueError(f"No eligible control cells for {dataset}/{cell_line}/{fold}")
    folder = args.output_root / task / dataset / fold
    folder.mkdir(parents=True, exist_ok=True)
    log(f"[DE context] {task}/{dataset}/{fold}: {len(conditions)} test conditions; {len(genes)} genes; {len(controls)} complete context controls; one pooled comparison per condition.")
    condition_summaries, batch_summaries = [], []
    significant_path = folder / "significant_genes.tsv.gz"
    temporary = significant_path.with_name(f".{significant_path.name}.{os.getpid()}.tmp")
    try:
        with gzip.open(temporary, "wt", encoding="utf-8", newline="") as significant:
            significant.write("condition\tdataset\tcell_line\tgene_name\tp_value\tq_value\tmean_effect\tlog2_fold_change\n")
            for number, condition in enumerate(conditions, 1):
                rows = np.flatnonzero(test & (condition_values == condition))
                slug = re.sub(r"[^A-Za-z0-9._-]", "_", condition)[:80]
                token = hashlib.sha256(condition.encode()).hexdigest()[:16]
                path = folder / f"{slug}_{token}.npz"
                sig = signature(data, task, fold, split_column, genes, condition, args,
                                control_batch=control_batch, min_abs_log2fc=min_abs_log2fc)
                arrays = None
                if path.exists() and not args.force:
                    with np.load(path, allow_pickle=False) as old:
                        if old["signature"].item() == sig:
                            arrays = {key: old[key] for key in old.files}
                reused = arrays is not None
                if arrays is None:
                    arrays = de_comparison(data, rows, controls, columns, args)
                    if min_abs_log2fc:
                        arrays["is_de"] &= np.abs(arrays["log2_fold_change"]) >= min_abs_log2fc
                    batches = sorted(set(batch_values[rows]) | set(batch_values[controls]))
                    arrays.update(signature=np.asarray(sig), method_version=np.asarray(VERSION),
                                  gene_names=np.asarray(genes, dtype=str), condition=np.asarray(condition),
                                  dataset=np.asarray(dataset), cell_line=np.asarray(cell_line),
                                  n_perturbed_cells=np.asarray(len(rows)), n_control_cells=np.asarray(len(controls)),
                                  perturbed_row_indices=rows, control_row_indices=controls,
                                  perturbed_batch_labels=batch_values[rows], control_batch_labels=batch_values[controls],
                                  batches=np.asarray(batches, dtype=str),
                                  n_perturbed_cells_by_batch=np.asarray([np.sum(batch_values[rows] == b) for b in batches]),
                                  n_control_cells_by_batch=np.asarray([np.sum(batch_values[controls] == b) for b in batches]),
                                  fdr=np.asarray(args.fdr), continuity_correction=np.asarray(not args.no_continuity_correction))
                    atomic_npz(path, arrays)
                if arrays["is_de"].shape != (len(genes),):
                    raise ValueError("Condition cache has an invalid DE mask shape; expected one vector across genes")
                selected = np.flatnonzero(arrays["is_de"])
                selected = selected[np.lexsort((np.asarray(genes)[selected], -np.abs(arrays["log2_fold_change"][selected])))]
                subgroup = ""
                if "test_subgroup" in data.obs:
                    values = data.obs.loc[test & (condition_values == condition), "test_subgroup"].astype(str).unique()
                    if len(values) != 1:
                        raise ValueError("Conflicting test-subgroup labels")
                    subgroup = str(values[0])
                condition_summaries.append({"condition": condition, "test_subgroup": subgroup,
                                            "n_perturbed_batches": int(np.sum(arrays["n_perturbed_cells_by_batch"] > 0)),
                                            "n_control_batches": int(np.sum(arrays["n_control_cells_by_batch"] > 0)),
                                            "n_de_genes": int(len(selected)),
                                            "n_test_cells": int(arrays["n_perturbed_cells"]),
                                            "n_control_cells": int(arrays["n_control_cells"]),
                                            "de_genes": [genes[i] for i in selected], "cache": path.name})
                for i, batch in enumerate(arrays["batches"]):
                    batch_summaries.append({"condition": condition, "dataset": dataset, "cell_line": cell_line,
                                            "batch": str(batch),
                                            "n_perturbed_cells": int(arrays["n_perturbed_cells_by_batch"][i]),
                                            "n_control_cells": int(arrays["n_control_cells_by_batch"][i])})
                frame = pd.DataFrame({"condition": condition, "dataset": dataset, "cell_line": cell_line,
                                      "gene_name": np.asarray(genes)[selected],
                                      **{key: arrays[key][selected] for key in
                                         ("p_values", "q_values", "mean_effect", "log2_fold_change")}})
                frame.to_csv(significant, sep="\t", index=False, header=False)
                log(f"[DE condition] {number}/{len(conditions)} {condition}: {int(arrays['n_perturbed_cells'])} test cells vs {int(arrays['n_control_cells'])} controls; {len(selected)} DE genes; {'reused' if reused else 'computed'}.")
        os.replace(temporary, significant_path)
    finally:
        temporary.unlink(missing_ok=True)
    counts = np.asarray([row["n_de_genes"] for row in condition_summaries])
    coverage = {"n_test_conditions": len(conditions), "n_conditions_with_de": int((counts > 0).sum()),
                "n_conditions_with_at_least_10_de": int((counts >= 10).sum()),
                "n_conditions_with_more_than_10_de": int((counts > 10).sum()),
                "n_conditions_with_at_least_20_de": int((counts >= 20).sum())}
    summary = {"task": task, "dataset": dataset, "cell_line": cell_line, "fold": fold,
               "source": str(data.path.resolve()), "split_column": split_column,
               "gene_names": genes, "coverage": coverage,
               "method": {"version": VERSION, "test": "two-sided_asymptotic_MWU_tie_corrected",
                           "continuity_correction": not args.no_continuity_correction, "fdr_threshold_strict": args.fdr,
                           "multiple_testing": "one_BH_per_condition_across_complete_fold_panel",
                           "control_scope": control_scope,
                           "perturbation_scope": "all_test_cells_of_condition_in_this_dataset_cell_line_and_fold",
                           "condition_summary": "one_condition_level_significant_gene_set",
                           "batch_handling": batch_handling,
                           "effect_size_cutoff": min_abs_log2fc or None, "expression": "processed_X_no_renormalization",
                           "log2_fold_change": "log2(expm1(mean_X_target)/expm1(mean_X_control));epsilon=0",
                           "scipy_version": importlib.metadata.version("scipy"), "seed": 0},
               "conditions": condition_summaries}
    if control_batch is not None:
        summary["target_batch"] = control_batch
    json_write(folder / "summary.json", summary)
    pd.DataFrame([{k: v for k, v in row.items() if k != "de_genes"} for row in condition_summaries]).to_csv(folder / "condition_summary.tsv", sep="\t", index=False)
    pd.DataFrame(batch_summaries).to_csv(folder / "batch_summary.tsv", sep="\t", index=False)
    selection = f"q < {args.fdr:g}"
    if min_abs_log2fc:
        selection += f" and |log2FC| >= {min_abs_log2fc:g}"
    log(f"[DE summary] {task}/{dataset}/{fold}: test conditions = {len(conditions)}; with DE = {coverage['n_conditions_with_de']}; DE >= 10 = {coverage['n_conditions_with_at_least_10_de']}; DE > 10 = {coverage['n_conditions_with_more_than_10_de']}; DE >= 20 = {coverage['n_conditions_with_at_least_20_de']}. Definition: one pooled condition-level test, {selection}.")
    return {"task": task, "dataset": dataset, "cell_line": cell_line, "fold": fold, **coverage,
            "summary": str(folder / "summary.json")}


def validate_args(args):
    if not 0 < args.fdr < 1 or min(args.chunk_rows, args.gene_chunk, args.max_rank_elements) < 1 or not np.isfinite(args.control_cache_mib) or args.control_cache_mib < 0:
        raise ValueError("FDR must be in (0, 1), chunk sizes must be positive, and cache size must be nonnegative")


def run(args):
    validate_args(args)
    records = []
    for task in args.tasks:
        folder = args.division_root / task
        files = sorted(folder.glob("*.h5ad"))
        if not files:
            raise FileNotFoundError(f"No dataset H5AD artifacts found in {folder}")
        for path in files:
            data = ExpressionFile(path)
            try:
                for fold, split, genes in context_specs(data, task):
                    record = process_context(data, task, fold, split, genes, args)
                    if record is not None:
                        records.append(record)
            finally:
                data.close()
    args.output_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(args.output_root / "coverage.tsv", sep="\t", index=False)
    json_write(args.output_root / "index.json", {"version": VERSION, "contexts": records})
    log(f"[Completion] Cached DE truth for {len(records)} test contexts. Output: {args.output_root}")
    return records


def de_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--division-root", type=Path, default=ROOT / "divide/result")
    parser.add_argument("--output-root", type=Path, default=ROOT / "evaluate/DE_genes")
    parser.add_argument("--fdr", type=float, default=0.05)
    parser.add_argument("--chunk-rows", type=int, default=1024)
    parser.add_argument("--gene-chunk", type=int, default=256)
    parser.add_argument("--max-rank-elements", type=int, default=2_000_000)
    parser.add_argument("--control-cache-mib", type=float, default=512,
                        help="Maximum reusable complete control-panel cache size; zero disables caching.")
    parser.add_argument("--no-continuity-correction", action="store_true")
    parser.add_argument("--force", action="store_true", help="Recompute completed condition caches.")
    return parser


def main():
    parser = de_parser("Precompute condition-level pooled State-style test DE for all benchmark tasks.")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    run(parser.parse_args())


if __name__ == "__main__":
    main()
