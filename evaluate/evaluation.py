"""Unified batch-centered perturbation-effect evaluation (no model fitting).

Canonical, pickle-free prediction NPZ schema
------------------------------------------
pred, truth: finite expression arrays, shape (n_rows, n_genes), same order/scale.
gene_names: unique ordered symbols, shape (n_genes,).
condition, batch: string arrays, shape (n_rows,).
dataset, cell_line: string arrays (n_rows,) or scalar strings for one context.
expression_scale: scalar 'log1p_normalized'. These are expression, NOT deltas.
representation: optional scalar 'cell' (default) or 'batch_mean'. In batch_mean
mode each row is a unique dataset/cell_line/condition/batch mean, and n_cells
contains the positive integer number of TRUE test cells represented by the row.
The same true-cell weights are applied to pred and truth for a fair comparison.

Control reference, either embedded in the NPZ or supplied as prepared H5AD:
control_mean: shape (n_pools, n_genes), all observed training controls per pool.
control_dataset, control_cell_line, control_batch: arrays (n_pools,).
n_control_cells: positive integer counts (n_pools,).
Never substitute a randomly matched control or a condition-specific subsample.
Alternatively --reference-h5ad reads saved within-batch control means and aligns
genes by identifier without loading full H5AD expression/count matrices. If both
references are supplied, they MUST agree, including pool sizes.

Combination strata require test_subgroup (one label per row) or train_conditions
(unique training condition names). Supported labels: unseen_single/single_gene,
combo_seen0, combo_seen1, combo_seen2. They refer to targets observed in FINAL
training perturbations, including targets occurring in training combinations.
Prepared reference H5AD benchmark metadata can supply training conditions too.

For condition t and pool b:
    delta_true_tb = mean(truth_tb) - control_mean_b
    delta_pred_tb = mean(pred_tb) - control_mean_b
    delta_t = sum_b n_true_tb * delta_tb / sum_b n_true_tb
This is TxPert's cell-weighted aggregation after batch centering. Metrics are
computed ONCE per condition over aligned genes, then macro-averaged across
conditions. Batch metrics and a pooled-global-control subtraction are not used.

MAE/MSE: aligned gene errors. PCC/Spearman: correlations across aligned genes.
Wasserstein: for EACH GENE, W1 between predicted and observed CELLULAR expression
distributions within the perturbation; average these gene-wise distances. Cells
are pooled across batches with the same observed batch composition on both
sides. No mean aggregation or control subtraction is used for this metric.
This measures marginal distributions, not joint multigene dependence. A separate
cell-count-weighted, within-batch W1 diagnostic detects errors that cross-batch
transport can conceal. It is outside the six main metrics. A common translation
within a comparison leaves W1 unchanged; batch-specific shifts before pooling
need not. batch_mean inputs cannot recover cell distributions: W1 is null.
R2: 1 - SSE/SST with truth as reference, retaining negative values. Constant
vectors give undefined correlations; zero truth variance gives undefined R2.
Undefined metrics are JSON null and excluded with explicit valid-count reports.
No absolute-value clipping, imputation or correlation replacement by zero.

API::
    report = evaluate_npz('prediction.npz', reference_h5ad='norman.h5ad')
CLI::
    python evaluate/evaluation.py prediction.npz --reference-h5ad norman.h5ad
    python evaluate/evaluation.py prediction.npz  # self-contained control reference

Output: prediction.metrics.json, beside the input NPZ. It includes condition
metrics, batch weights, four combination strata and overall condition means.
This is a reproducibility check, not a confidence-interval/replicate analysis.
Dependencies: numpy, scipy; optional H5AD reference: h5py and anndata.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr, spearmanr, wasserstein_distance

VERSION = "batch_centered_effects_cellular_wasserstein_v2"
METRICS = ("MAE", "MSE", "PCC", "Spearman", "Wasserstein", "R2")
STRATA = ("single_gene", "combo_seen0", "combo_seen1", "combo_seen2")


def _text(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def _strings(value, n, name, *, scalar=False):
    array = np.asarray(value)
    if scalar and array.ndim == 0:
        array = np.repeat(array, n)
    if array.shape != (n,) or array.dtype.kind not in "SU":
        raise ValueError(f"{name} must be a string vector of length {n}" + (" or a scalar string" if scalar else ""))
    result = np.array([_text(x).strip() for x in array], dtype=str)
    if any(not x or x.lower() in {"nan", "none", "<na>"} for x in result):
        raise ValueError(f"{name} contains empty or missing identifiers")
    return result


def _scalar(data, name, default=None):
    if name not in data:
        if default is None:
            raise ValueError(f"Missing required NPZ field: {name}")
        return default
    value = np.asarray(data[name])
    if value.ndim != 0 or value.dtype.kind not in "SU":
        raise ValueError(f"{name} must be a scalar string")
    return _text(value.item())


def _matrix(value, name, shape=None):
    array = np.asarray(value)
    if array.dtype.kind not in "fiu" or array.ndim != 2:
        raise ValueError(f"{name} must be a numeric two-dimensional array")
    array = array.astype(np.float64)
    if (shape is not None and array.shape != shape) or not np.isfinite(array).all():
        raise ValueError(f"{name} has an incompatible shape or nonfinite values")
    return array


def _counts(value, n, name):
    x = np.asarray(value)
    if x.shape != (n,) or x.dtype.kind not in "fiu" or not np.isfinite(x).all() or np.any(x <= 0) or np.any(x != np.rint(x)):
        raise ValueError(f"{name} must contain {n} positive integer cell counts")
    return x.astype(np.float64)


def canonical_condition(value):
    targets = sorted(set(g.strip() for g in _text(value).split("+") if g.strip() != "ctrl"))
    if not targets or any(not g for g in targets):
        raise ValueError(f"Expected a perturbation condition, not a control: {value}")
    if len(targets) > 2:
        raise ValueError("This benchmark supports single and double perturbations")
    return "+".join(targets)


def _embedded_controls(data, n_genes):
    names = ("control_mean", "control_dataset", "control_cell_line", "control_batch", "n_control_cells")
    present = [name in data for name in names]
    if not any(present):
        return None
    if not all(present):
        raise ValueError(f"Incomplete embedded control reference; required fields: {names}")
    means = _matrix(data["control_mean"], "control_mean")
    if means.shape[1] != n_genes or np.any(means < 0):
        raise ValueError("Control means must be nonnegative and use the prediction gene order")
    size = len(means)
    arrays = [_strings(data[name], size, name) for name in names[1:4]]
    counts = _counts(data["n_control_cells"], size, "n_control_cells")
    result = {}
    for i, key in enumerate(zip(*arrays)):
        if key in result:
            raise ValueError(f"Duplicate control reference pool: {key}")
        result[key] = (means[i], int(counts[i]))
    return result


def _h5_controls(path, genes, fold=None, *, prediction_cells=None):
    import h5py
    try:
        from anndata.io import read_elem
    except ImportError:
        from anndata.experimental import read_elem
    with h5py.File(path, "r") as f:
        var = read_elem(f["var"])
        obs = read_elem(f["obs"])
        state = read_elem(f["uns/expression_state"])
        if state != "log1p_normalized":
            raise ValueError("Reference H5AD must contain log1p-normalized expression")
        if not var.index.is_unique:
            raise ValueError("Reference H5AD contains duplicate genes")
        positions = var.index.get_indexer(genes)
        if np.any(positions < 0):
            raise ValueError("Prediction genes are missing from the reference H5AD")
        means = np.asarray(read_elem(f["varm/control_means"]), dtype=float)[positions]
        keys = read_elem(f["uns/control_mean_columns"])
        benchmark = read_elem(f["uns/benchmark"])
        split_column = f"split_fold_{fold}" if fold is not None else "split"
        if split_column not in obs:
            raise ValueError("Reference requires the target fold: supply --fold for cross-cell artifacts")
        ctrl = obs.is_control.to_numpy(dtype=bool)
        if not np.array_equal(ctrl, obs.condition.astype(str).eq("ctrl").to_numpy()):
            raise ValueError("Reference control labels are inconsistent")
        library_fold = benchmark.get("task") == "unseen_perturbation_by_library"
        if library_fold:
            from run_baseline.adamson_batch import validate_fold
            validate_fold(obs, f"{benchmark['source_batch']}_to_{benchmark['target_batch']}")
        elif not obs.loc[ctrl, split_column].astype(str).eq("train").all():
            raise ValueError("Cached reference means include controls outside training")
        if means.shape != (len(genes), len(keys)) or not np.isfinite(means).all() or np.any(means < 0):
            raise ValueError("Invalid reference control means")
        groups = defaultdict(int)
        for row in obs.loc[ctrl, ["dataset", "cell_line", "batch"]].itertuples(index=False, name=None):
            groups[tuple(map(str, row))] += 1
        result = {}
        for i, encoded in enumerate(keys):
            key = tuple(map(str, json.loads(_text(encoded))))
            if len(key) != 3 or key in result or groups[key] == 0:
                raise ValueError("Invalid, duplicated or empty reference control pool")
            result[key] = (means[:, i], groups[key])
        # The reference also supplies authoritative test strata and training genes.
        test_obs = obs.loc[(obs[split_column].astype(str) == "test") & ~ctrl]
        test_keys = defaultdict(int)
        subgroup = {}
        test_cells = {}
        for row in test_obs.itertuples():
            condition = canonical_condition(row.condition)
            key = (str(row.dataset), str(row.cell_line), condition, str(row.batch))
            test_keys[key] += 1
            if library_fold:
                test_cells[str(row.Index)] = key
            if hasattr(row, "test_subgroup"):
                subgroup[(str(row.dataset), str(row.cell_line), condition)] = str(row.test_subgroup)
        if library_fold and prediction_cells is not None:
            ids, *labels = prediction_cells
            if dict(zip(ids, zip(*labels))) != test_cells:
                raise ValueError("Prediction cells and labels disagree with the Adamson library test roster")
        train = benchmark.get("conditions", {}).get("train")
        expected_panel = (benchmark.get("folds", {}).get(fold, {}).get("ordered_genes")
                          if fold else read_elem(f["uns/gene_panel"]).get("ordered_genes"))
        if expected_panel is not None and set(map(str, expected_panel)) != set(genes):
            raise ValueError("NPZ must evaluate the complete benchmark gene panel, not a gene subset or fold union")
    return result, train, subgroup, test_keys


def _stratum(condition, seen=None):
    targets = condition.split("+")
    if len(targets) == 1:
        return "single_gene"
    if seen is None:
        raise ValueError("Combination evaluation requires test_subgroup, train_conditions or reference H5AD")
    return f"combo_seen{sum(g in seen for g in targets)}"


def metrics_for_effect(pred, truth):
    """Compute five mean-effect metrics; cellular W1 is supplied separately."""
    error = pred - truth
    result = {"MAE": float(np.mean(np.abs(error))), "MSE": float(np.mean(error**2)),
              "PCC": None, "Spearman": None,
              "Wasserstein": None, "R2": None}
    if len(truth) >= 2 and np.ptp(truth) > 0 and np.ptp(pred) > 0:
        result["PCC"] = float(pearsonr(truth, pred)[0])
        result["Spearman"] = float(spearmanr(truth, pred)[0])
    sst = float(np.sum((truth - truth.mean())**2))
    if len(truth) >= 2 and sst > 0:
        result["R2"] = float(1 - np.sum(error**2) / sst)
    if any(value is not None and not np.isfinite(value) for value in result.values()):
        raise ValueError("Nonfinite metric encountered; check numerical scale and predictions")
    return result


def cellular_wasserstein(pred, truth, *, rows=None, gene_chunk=256):
    """Mean gene-wise W1 over cell distributions; no cross-gene matching.

    For equal-sized empirical samples, optimal 1-D transport is the mean
    absolute difference of independently sorted samples. Unequal sample sizes
    use SciPy's empirical W1. Gene blocks bound temporary sorting memory.
    """
    if pred.ndim != 2 or truth.ndim != 2 or pred.shape[1] != truth.shape[1]:
        raise ValueError("Cellular Wasserstein requires cell-by-gene matrices on an aligned gene panel")
    if gene_chunk < 1 or not pred.shape[1]:
        raise ValueError("A nonempty panel and positive gene_chunk are required")
    if rows is not None:
        rows = np.asarray(rows)
        if rows.ndim != 1 or rows.dtype.kind not in "iu" or np.any(rows < 0) or np.any(rows >= min(len(pred), len(truth))):
            raise ValueError("rows must contain valid integer cell positions")
    n_pred = len(pred) if rows is None else len(rows)
    n_true = len(truth) if rows is None else len(rows)
    if not n_pred or not n_true:
        raise ValueError("Cellular Wasserstein requires nonempty samples")
    total = 0.0
    for start in range(0, pred.shape[1], gene_chunk):
        stop = min(start + gene_chunk, pred.shape[1])
        if rows is None:
            x, y = pred[:, start:stop], truth[:, start:stop]
        else:
            cols = np.arange(start, stop)
            x, y = pred[np.ix_(rows, cols)], truth[np.ix_(rows, cols)]
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("Cellular Wasserstein cannot use nonfinite expression")
        if n_pred == n_true:
            total += float(np.abs(np.sort(x, axis=0) - np.sort(y, axis=0)).mean(axis=0).sum())
        else:
            total += sum(wasserstein_distance(x[:, i], y[:, i]) for i in range(x.shape[1]))
    return total / pred.shape[1]


def _summary(rows):
    values = {name: [row["metrics"][name] for row in rows if row["metrics"][name] is not None] for name in METRICS}
    return {"n_conditions": len(rows), "mean": {name: float(np.mean(v)) if v else None for name, v in values.items()},
            "n_valid": {name: len(v) for name, v in values.items()},
            "n_undefined": {name: len(rows)-len(v) for name, v in values.items()}}


def evaluate_npz(npz_path, *, reference_h5ad=None, fold=None, write_report=True):
    """Validate the prediction contract and evaluate effects.

    Set write_report=False to return the report without writing a JSON sidecar.
    """
    path = Path(npz_path)
    with np.load(path, allow_pickle=False) as source:
        required = ("pred", "truth", "gene_names", "condition", "batch", "dataset", "cell_line")
        missing = [key for key in required if key not in source]
        if missing:
            raise ValueError(f"Missing required NPZ fields: {missing}; see evaluation.py schema")
        if _scalar(source, "expression_scale") != "log1p_normalized":
            raise ValueError("Predictions and truth must use the benchmark log1p-normalized expression scale")
        pred = _matrix(source["pred"], "pred")
        truth = _matrix(source["truth"], "truth", pred.shape)
        n, g = truth.shape
        if not n or g < 2:
            raise ValueError("At least one prediction row and two genes are required")
        genes = _strings(source["gene_names"], g, "gene_names")
        if len(set(genes)) != g:
            raise ValueError("gene_names must be unique")
        conditions = np.array([canonical_condition(c) for c in _strings(source["condition"], n, "condition")])
        batch = _strings(source["batch"], n, "batch")
        dataset = _strings(source["dataset"], n, "dataset", scalar=True)
        line = _strings(source["cell_line"], n, "cell_line", scalar=True)
        if len(set(dataset)) != 1 or len(set(line)) != 1:
            raise ValueError("One prediction NPZ must evaluate one dataset and one cell line")
        representation = _scalar(source, "representation", "cell")
        if representation not in {"cell", "batch_mean"}:
            raise ValueError("representation must be cell or batch_mean")
        if representation == "cell":
            if "n_cells" in source:
                raise ValueError("n_cells is reserved for batch_mean representation; cell rows have unit weight")
            weights = np.ones(n)
        else:
            if "n_cells" not in source:
                raise ValueError("batch_mean representation requires true-cell counts in n_cells")
            weights = _counts(source["n_cells"], n, "n_cells")
        controls = _embedded_controls(source, g)
        train = None
        if "train_conditions" in source:
            raw_train = np.asarray(source["train_conditions"])
            if raw_train.ndim != 1:
                raise ValueError("train_conditions must be a one-dimensional string vector")
            train = _strings(raw_train, len(raw_train), "train_conditions").tolist()
        ids = None
        if "cell_ids" in source:
            if representation != "cell":
                raise ValueError("cell_ids applies only to cell representation")
            ids = _strings(source["cell_ids"], n, "cell_ids")
            if len(set(ids)) != n:
                raise ValueError("Prediction cell_ids contain duplicated observations")
        labels = _strings(source["test_subgroup"], n, "test_subgroup") if "test_subgroup" in source else None
        if "fold" in source:
            stored_fold = _scalar(source, "fold")
            if fold is not None and fold != stored_fold:
                raise ValueError("Requested fold disagrees with the NPZ fold")
            fold = stored_fold
        ref_subgroups, test_keys = {}, None
        if reference_h5ad is not None:
            prediction_cells = (ids, dataset, line, conditions, batch) if ids is not None else None
            reference, ref_train, ref_subgroups, test_keys = _h5_controls(
                reference_h5ad, genes, fold, prediction_cells=prediction_cells)
            used_pools = set(zip(dataset, line, batch))
            if controls is not None:
                for key in used_pools:
                    if key not in controls or key not in reference or controls[key][1] != reference[key][1] or not np.allclose(controls[key][0], reference[key][0], rtol=1e-6, atol=1e-7):
                        raise ValueError(f"Embedded and H5AD control references disagree for {key}")
            controls = reference
            if train is not None and ref_train is not None and (
                {canonical_condition(c) for c in train if c != "ctrl"} !=
                {canonical_condition(c) for c in ref_train if str(c) != "ctrl"}
            ):
                raise ValueError("NPZ train_conditions disagree with reference training conditions")
            train = ref_train if ref_train is not None else train
        if controls is None:
            raise ValueError("Supply embedded control means or reference_h5ad; sampled controls cannot replace pool means")
    seen = None if train is None else {gene for c in train if str(c) != "ctrl" for gene in canonical_condition(c).split("+")}
    groups = defaultdict(list)
    for i, key in enumerate(zip(dataset, line, conditions, batch)):
        if test_keys is not None and key not in test_keys:
            raise ValueError(f"Prediction includes a non-test condition/batch: {key}")
        groups[key].append(i)
    if representation == "batch_mean" and any(len(rows) != 1 for rows in groups.values()):
        raise ValueError("batch_mean requires exactly one row per condition and batch")
    if test_keys is not None:
        if set(groups) != set(test_keys):
            raise ValueError("NPZ does not cover all reference test conditions and batches")
        for key, rows in groups.items():
            if float(weights[rows].sum()) != test_keys[key]:
                raise ValueError(f"True test-cell count disagrees with reference for {key}")
    accumulated = defaultdict(list)
    for (ds, cl, condition, b), rows in sorted(groups.items()):
        pool = (ds, cl, b)
        if pool not in controls:
            raise ValueError(f"Missing same-cell-line, same-batch control mean for {pool}; no fallback allowed")
        mean_control, n_ctrl = controls[pool]
        rows = np.asarray(rows)
        mean_pred = np.average(pred[rows], axis=0, weights=weights[rows])
        mean_truth = np.average(truth[rows], axis=0, weights=weights[rows])
        subgroups = set()
        if labels is not None:
            subgroups = {"single_gene" if x == "unseen_single" else x for x in labels[rows]}
            if len(subgroups) != 1 or not subgroups <= set(STRATA):
                raise ValueError(f"Invalid or conflicting test subgroups for {condition}")
        reference_label = ref_subgroups.get((ds, cl, condition))
        if reference_label in {"unseen_single", "single_gene"}:
            reference_label = "single_gene"
        if reference_label in STRATA:
            if subgroups and subgroups != {reference_label}:
                raise ValueError("NPZ subgroup labels disagree with reference")
            subgroups = {reference_label}
        derived = _stratum(condition, seen) if seen is not None or "+" not in condition else None
        if derived is not None and subgroups and subgroups != {derived}:
            raise ValueError("Subgroup labels disagree with final training gene coverage")
        subgroup = next(iter(subgroups)) if subgroups else derived
        if subgroup is None:
            raise ValueError("Missing combination test strata: supply train_conditions, test_subgroup or a reference H5AD")
        accumulated[(ds, cl, condition)].append((mean_pred-mean_control, mean_truth-mean_control,
                                                float(weights[rows].sum()), b, n_ctrl, subgroup, rows,
                                                cellular_wasserstein(pred, truth, rows=rows) if representation == "cell" else None))
    rows_out = []
    for (ds, cl, condition), records in sorted(accumulated.items()):
        if len({r[5] for r in records}) != 1:
            raise ValueError("A perturbation condition has conflicting subgroup assignments across batches")
        total = sum(r[2] for r in records)
        delta_pred = sum(r[0] * (r[2]/total) for r in records)
        delta_truth = sum(r[1] * (r[2]/total) for r in records)
        metrics = metrics_for_effect(delta_pred, delta_truth)
        batch_w1 = None
        if representation == "cell":
            condition_rows = np.concatenate([r[6] for r in records])
            metrics["Wasserstein"] = cellular_wasserstein(pred, truth, rows=condition_rows)
            batch_w1 = sum(r[7] * (r[2]/total) for r in records)
        rows_out.append({"dataset": ds, "cell_line": cl, "condition": condition,
                         "test_subgroup": records[0][5], "n_cells": int(total), "n_batches": len(records),
                         "batch_weights": [{"batch": r[3], "n_cells": int(r[2]), "weight": r[2]/total,
                                            "n_control_cells": r[4]} for r in records],
                         "metrics": metrics,
                         "wasserstein_diagnostic": {"batch_matched_cell_weighted": batch_w1,
                                                    "undefined_reason": "cell_distributions_unavailable_in_batch_mean_input" if representation == "batch_mean" else None}})
    report = {"version": VERSION, "source_npz": str(path.resolve()), "dataset": str(dataset[0]),
              "cell_line": str(line[0]), "fold": fold, "n_genes": g, "gene_names": genes.tolist(),
              "reference_h5ad": str(Path(reference_h5ad).resolve()) if reference_h5ad else None,
              "protocol": {"expression_scale": "log1p_normalized", "representation": representation,
                           "centering": "observed_training_control_mean_within_dataset_cell_line_batch",
                           "batch_aggregation": "weighted_by_true_perturbed_cell_counts_same_weights_for_pred_and_truth",
                           "metric_unit": "condition_mean_effect_vector_for_five_metrics_cell_distributions_for_Wasserstein",
                           "dataset_aggregation": "unweighted_macro_mean_across_conditions",
                           "wasserstein_definition": "mean_across_genes_of_cellular_1D_W1_per_condition_pooled_batches",
                           "wasserstein_expression_scale": "log1p_normalized_expression_without_control_subtraction",
                           "wasserstein_batch_composition": "identical_pred_truth_cell_counts_and_batch_labels",
                           "wasserstein_transport_scope": "within_gene_across_cells_cross_batch_transport_allowed",
                           "wasserstein_batch_diagnostic": "within_batch_cellular_W1_weighted_by_true_cell_counts_not_a_main_metric",
                           "wasserstein_batch_mean_policy": "null_cell_distributions_cannot_be_recovered_from_means",
                           "undefined_metrics": "JSON_null_excluded_with_valid_counts", "r2_reference": "truth",
                           "seed": 0},
              "overall": _summary(rows_out),
              "groups": {label: _summary([r for r in rows_out if r["test_subgroup"] == label]) for label in STRATA},
              "per_condition": rows_out}
    diagnostics = [r["wasserstein_diagnostic"]["batch_matched_cell_weighted"] for r in rows_out
                   if r["wasserstein_diagnostic"]["batch_matched_cell_weighted"] is not None]
    report["wasserstein_diagnostics"] = {
        "batch_matched_condition_macro_mean": float(np.mean(diagnostics)) if diagnostics else None,
        "n_valid_conditions": len(diagnostics), "included_in_six_main_metrics": False}
    if not write_report:
        return report
    output = path.with_suffix(".metrics.json")
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    try:
        temporary.write_text(json.dumps(report, indent=2, ensure_ascii=True, allow_nan=False), encoding="utf-8")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"[Evaluation] {path.name}: {len(rows_out)} conditions; {g} genes; condition-macro means = {report['overall']['mean']}", flush=True)
    if any(report["overall"]["n_undefined"].values()):
        print(f"[Undefined metrics] Excluded from the corresponding macro means: {report['overall']['n_undefined']}", flush=True)
    print(f"[Metrics JSON] Saved {output}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate batch-centered, condition-aggregated perturbation effects.")
    parser.add_argument("npz", type=Path)
    parser.add_argument("--reference-h5ad", type=Path)
    parser.add_argument("--fold", default=None)
    args = parser.parse_args()
    evaluate_npz(args.npz, reference_h5ad=args.reference_h5ad, fold=args.fold)


if __name__ == "__main__":
    main()
