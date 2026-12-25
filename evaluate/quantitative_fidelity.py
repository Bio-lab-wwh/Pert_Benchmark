"""Quantitative fidelity on observed DE genes in unseen single-gene perturbations.

Six prespecified screens are considered. A perturbation enters the analysis if
the observed DE cache identifies at least 10 DE genes on the benchmark panel.
A screen enters if at least five test perturbations qualify. Each perturbation
is scored on its own observed DE gene set, held fixed across all nine methods.

Perturbed Mean predicts the gene-wise arithmetic mean of all training cells
with an assigned perturbation, excluding controls and validation and test cells.
Every test cell receives this same profile. The point-mass prediction is used
directly for cellular Wasserstein distance. Five metrics compare condition mean
profiles on the effect scale after subtracting matched training-control means
and weighting batches by test-cell counts. RMSE is the square root of the
per-perturbation MSE.
Wasserstein is the mean gene-wise cellular 1-Wasserstein distance on the
original log1p-normalized scale.

Means, ranks, violins, and contrasts use the same perturbations with defined
scores for every method within each dataset and metric. Top-three ranks are
based on the unweighted perturbation means. The paired percentile bootstrap
uses 10,000 resamples at the perturbation level. The contrast is signed so that
positive values favor Perturbed Mean, for every metric.

Run from the repository root with the benchmark data requirements and Matplotlib::

    python -m evaluate.quantitative_fidelity
    python -m evaluate.quantitative_fidelity --datasets adamson --output-dir path/to/results
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from html import escape
import json
from pathlib import Path
import sys

import matplotlib as mpl
from matplotlib.backends.backend_pdf import FigureCanvasPdf
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from scipy.stats import rankdata

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluate.common import (
    BASELINE_COLOR,
    BOOTSTRAP_RESAMPLES,
    DE_ROOT,
    DIVISION_ROOT,
    MIN_DE_GENES,
    MIN_DE_PERTURBATIONS,
    MODEL_COLORS,
    PREDICTION_ROOT,
    ROOT,
    discover_predictions,
    eligible_de_conditions,
    mean_ci95,
)
from evaluate.DE_genes import ExpressionFile
from evaluate.evaluation import (
    _h5_controls,
    _scalar,
    _strings,
    canonical_condition,
    cellular_wasserstein,
    metrics_for_effect,
)

DATASETS = {
    "adamson": "Adamson",
    "nan_gwas": "Nan (GWAS)",
    "nan_rqc": "Nan (RQC)",
    "xu": "Xu",
    "yao_kd": "Yao (KD)",
    "yao_ko": "Yao (KO)",
}
MODELS = ("biolord", "GEARS", "LPM", "PerturbNet", "PRIM", "scGPT", "scouter", "TxPert")
BASELINE = "Perturbed Mean"
METHODS = (*MODELS, BASELINE)
METRICS = ("MAE", "MSE", "RMSE", "PCC-delta", "Spearman-delta", "Wasserstein")
ERROR_METRICS = {"MAE", "MSE", "RMSE", "Wasserstein"}
TASK = "unseen_pert"
READ_CHUNK = 512
OUTPUT_DIR = ROOT / "output" / "pdf" / "quantitative_fidelity"


@dataclass
class Condition:
    """Authoritative observed cells, DE panel, and matched control mean."""

    test_positions: np.ndarray
    genes: np.ndarray
    truth: np.ndarray
    control: np.ndarray


def load_de_labels(path, dataset, *, task=TASK, fold="default"):
    """Check the observed DE roster and return the summary and its eligible conditions."""
    with path.open(encoding="utf-8") as stream:
        summary = json.load(stream)
    if (summary["task"], summary["dataset"], summary["fold"]) != (task, dataset, fold):
        raise ValueError(f"Unexpected DE context in {path}")
    panel = summary["gene_names"]
    if not panel or len(set(panel)) != len(panel):
        raise ValueError(f"Missing or duplicated gene names in {path}")
    labels = {}
    for row in summary["conditions"]:
        name = canonical_condition(row["condition"])
        genes = row["de_genes"]
        if (name in labels or "+" in name or row["n_de_genes"] != len(genes)
                or len(genes) != len(set(genes))):
            raise ValueError(f"Invalid DE gene list for {name} in {path}")
        labels[name] = row
    if set().union(*(row["de_genes"] for row in labels.values())) - set(panel):
        raise ValueError(f"DE genes outside the declared evaluation panel in {path}")
    return summary, labels, eligible_de_conditions(summary)


def load_benchmark(path, summary, labels, eligible):
    """Read the authoritative test truth and compute the training-only reference profile."""
    data = ExpressionFile(path)
    try:
        obs = data.obs
        panel = pd.Index(summary["gene_names"])
        saved_panel = data.uns.get("gene_panel", {}).get("ordered_genes", [])
        h5_columns = data.var.index.get_indexer(panel)
        if set(panel) != set(saved_panel) or np.any(h5_columns < 0):
            raise ValueError(f"Prepared benchmark and DE cache use different gene panels: {path}")
        if (set(obs.dataset.astype(str)) != {summary["dataset"]}
                or set(obs.cell_line.astype(str)) != {summary["cell_line"]}):
            raise ValueError(f"Prepared benchmark and DE cache identify different contexts: {path}")
        split = obs["split"].astype(str).to_numpy()
        test_rows = np.flatnonzero((split == "test") & ~data.ctrl)
        test_cells = obs.iloc[test_rows]
        treatments = np.array([canonical_condition(value) for value in test_cells.condition])
        if set(treatments) != labels.keys():
            raise ValueError(f"Prepared benchmark and DE cache use different test conditions: {path}")
        controls, _, _, _ = _h5_controls(path, panel.tolist())
        conditions = {}
        for name in eligible:
            record = labels[name]
            positions = np.flatnonzero(treatments == name)
            if len(positions) != record["n_test_cells"]:
                raise ValueError(f"Prepared benchmark and DE cache use different cell counts for {name}: {path}")
            genes = panel.get_indexer(record["de_genes"])
            batch_counts = test_cells.iloc[positions].batch.astype(str).value_counts()
            control_mean = np.average(
                [controls[summary["dataset"], summary["cell_line"], batch][0][genes] for batch in batch_counts.index],
                axis=0, weights=batch_counts.to_numpy(),
            )
            truth = data.dense(test_rows[positions], h5_columns[genes], READ_CHUNK)
            conditions[name] = Condition(positions, genes, truth, control_mean)

        training = (split == "train") & ~data.ctrl
        if not training.any():
            raise ValueError(f"No perturbed training cells for Perturbed Mean: {path}")
        selected = np.unique(np.concatenate([condition.genes for condition in conditions.values()]))
        pooled = np.zeros(len(panel))
        for start in range(0, len(obs), READ_CHUNK):
            rows = np.arange(start, min(start + READ_CHUNK, len(obs)))
            if training[rows].any():
                block = data.dense(rows, h5_columns[selected], READ_CHUNK)
                pooled[selected] += block[training[rows]].sum(axis=0)
        return panel, test_cells, conditions, pooled / int(training.sum())
    finally:
        data.close()


def score_condition(pred, condition):
    """Compute the six metrics on one observed DE panel."""
    effects = metrics_for_effect(
        pred.mean(axis=0, dtype=np.float64) - condition.control,
        condition.truth.mean(axis=0) - condition.control,
    )
    return {
        "MAE": effects["MAE"],
        "MSE": effects["MSE"],
        "RMSE": np.sqrt(effects["MSE"]),
        "PCC-delta": effects["PCC"],
        "Spearman-delta": effects["Spearman"],
        "Wasserstein": cellular_wasserstein(pred, condition.truth),
    }


def score_model(artifact, panel, test_cells, conditions):
    """Align cell-level NPZ predictions by identifiers and score against H5AD truth."""
    with artifact.open() as archive:
        if (_scalar(archive, "representation", "cell") != "cell"
                or _scalar(archive, "expression_scale") != "log1p_normalized"):
            raise ValueError(f"Expected cell-level log1p-normalized predictions: {artifact.path}")
        n_rows = len(test_cells)
        ids = pd.Index(_strings(archive["cell_ids"], n_rows, "cell_ids"))
        archived_genes = pd.Index(_strings(archive["gene_names"], len(panel), "gene_names"))
        rows = ids.get_indexer(test_cells.index) if ids.is_unique else np.full(n_rows, -1)
        columns = archived_genes.get_indexer(panel) if archived_genes.is_unique else np.full(len(panel), -1)
        if np.any(rows < 0) or np.any(columns < 0):
            raise ValueError(f"Prediction and prepared benchmark must use identical test cells and genes: {artifact.path}")
        for field in ("condition", "batch", "dataset", "cell_line"):
            values = _strings(archive[field], n_rows, field, scalar=field in {"dataset", "cell_line"})[rows]
            if field == "condition":
                values = np.array([canonical_condition(value) for value in values])
            if not np.array_equal(values, test_cells[field].astype(str).to_numpy()):
                raise ValueError(f"Prediction {field} disagrees with the prepared benchmark: {artifact.path}")
        pred = archive["pred"]
        if pred.shape != (n_rows, len(panel)) or pred.dtype.kind not in "fiu":
            raise ValueError(f"Invalid cell-by-gene prediction matrix: {artifact.path}")
        return {
            name: score_condition(pred[np.ix_(rows[c.test_positions], columns[c.genes])], c)
            for name, c in conditions.items()
        }


def common_metric_scores(scores, conditions):
    """Align the valid perturbation scores for every method within each metric."""
    return {
        metric: pd.DataFrame(
            {method: [scores[method][name][metric] for name in conditions] for method in METHODS},
            index=list(conditions),
            dtype=float,
        ).dropna()
        for metric in METRICS
    }


def _axis_labels(lo, hi):
    if lo == hi:
        return [f"{lo:.3g}"]
    for precision in (3, 5, 8, 12, 17):
        labels = [f"{value:.{precision}g}" for value in (lo, hi)]
        if labels[0] != labels[1]:
            return labels


def plot_dataset(path, dataset_name, by_metric, n_eligible, *, preview=False):
    """Write one compact, vector PDF with editable text for a dataset."""
    with mpl.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "pdf.compression": 6}):
        figure = Figure(figsize=(6.85, 3.66), facecolor="white")
        FigureCanvasPdf(figure)
        axes = figure.subplots(len(METRICS), 1, sharex=True)
        figure.subplots_adjust(left=0.219, right=0.985, top=0.865, bottom=0.137, hspace=0.32)
        ink = "#292638"
        figure.text(0.034, 0.957, dataset_name, fontsize=13, weight="bold", color=ink, va="top")
        heading = "SYNTHETIC LAYOUT PREVIEW" if preview else f"{n_eligible} DE-eligible perturbations"
        figure.text(0.982, 0.951, heading, fontsize=7.2, ha="right", va="top", color="#514D64")
        x_positions = np.arange(len(METHODS))
        for ax, metric in zip(axes, METRICS):
            frame = by_metric[metric]
            ax.set_xlim(-0.46, len(METHODS) - 0.53)
            ax.spines[["top", "right", "bottom"]].set_visible(False)
            ax.spines["left"].set_color("#858194")
            ax.spines["left"].set_linewidth(0.42)
            ax.tick_params(axis="x", length=0, pad=6, labelsize=6.8, colors=ink)
            ax.tick_params(axis="y", length=2, width=0.42, pad=2, labelsize=6.3, colors="#514D64")
            arrow = "↓" if metric in ERROR_METRICS else "↑"
            label = f"{metric} {arrow}"
            if len(frame) != n_eligible:
                label += f"\n$n$ = {len(frame)}"
            ax.text(-0.238, 0.45, label, transform=ax.transAxes, fontsize=7.6,
                    weight="medium", ha="left", va="center", color=ink)
            if frame.empty:
                ax.spines["left"].set_visible(False)
                ax.set_yticks([])
                ax.text(0.5, 0.45, "No shared defined scores", transform=ax.transAxes,
                        fontsize=7, ha="center", va="center", color="#514D64")
                continue
            values = frame.to_numpy()
            lo, hi = float(values.min()), float(values.max())
            span = hi - lo or max(abs(hi) * 0.15, 0.05)
            ax.set_ylim(lo - 0.10 * span, hi + 0.30 * span)
            ax.set_yticks([lo, hi] if lo != hi else [lo])
            ax.set_yticklabels(_axis_labels(lo, hi))
            ax.spines["left"].set_bounds(lo, hi)
            ax.axhline(lo, color="#ECEAF0", linewidth=0.34, zorder=0)
            means = frame.mean().to_numpy()
            ranks = rankdata(means if metric in ERROR_METRICS else -means, method="min")
            for x, method, samples, mean, rank in zip(x_positions, METHODS, values.T, means, ranks):
                color = MODEL_COLORS.get(method, BASELINE_COLOR)
                if np.ptp(samples) > 0:
                    violin = ax.violinplot(samples, positions=[x], widths=0.77, points=72,
                                           showextrema=False, showmeans=False)
                    body = violin["bodies"][0]
                    body.set(facecolor=color, edgecolor=color, alpha=0.69, linewidth=0.25)
                ax.hlines(mean, x - 0.23, x + 0.23, color=ink, linewidth=0.56, zorder=3)
                if rank <= 3:
                    ax.text(x, hi + 0.115 * span, str(int(rank)), fontsize=6.8, color=ink,
                            ha="center", va="center", weight="bold" if rank == 1 else "normal")
        axes[-1].set_xticks(x_positions, [*MODELS, "Perturbed\nMean"])
        figure.savefig(path, format="pdf", metadata={"Title": f"Quantitative fidelity | {dataset_name}"})


def comparisons(dataset_name, by_metric):
    """Yield paired estimates and flags for supplementary table emphasis."""
    for metric, frame in by_metric.items():
        means = frame.mean()
        minimize = metric in ERROR_METRICS
        best = (means.min() if minimize else means.max()) if len(frame) else None
        baseline_mean = float(means[BASELINE]) if len(frame) else None
        for model in MODELS:
            differences = frame[model] - frame[BASELINE]
            delta, low, high = mean_ci95(differences if minimize else -differences)
            model_mean = float(means[model]) if len(frame) else None
            yield {
                "model": model, "dataset": dataset_name, "metric": metric, "n_paired": len(frame),
                "model_mean": model_mean, "perturbed_mean": baseline_mean,
                "difference": delta, "ci95_low": low, "ci95_high": high,
                "best_model_mean": best is not None and bool(np.isclose(model_mean, best, rtol=1e-12, atol=1e-12)),
                "best_baseline_mean": best is not None and bool(np.isclose(baseline_mean, best, rtol=1e-12, atol=1e-12)),
                "interval_favors_model": high is not None and high < 0,
            }


def write_supplement(path, rows, *, preview=False):
    """Write an editable HTML supplementary table with a note above its column headers."""
    title = "Supplementary Table. Quantitative fidelity relative to Perturbed Mean"
    if preview:
        title = "Synthetic layout preview | " + title
    note = (
        f"Test conditions were eligible when at least {MIN_DE_GENES} observed genes were differentially expressed. "
        f"Datasets required at least {MIN_DE_PERTURBATIONS} eligible conditions. Means use perturbations with "
        "defined scores for all methods on the same observed DE panels. Perturbed Mean uses only "
        "perturbed training cells. The signed difference is model minus Perturbed Mean for errors "
        "and Perturbed Mean minus model for correlations. Positive values favor Perturbed Mean. "
        f"Intervals are paired 95% percentile bootstrap confidence intervals "
        f"({BOOTSTRAP_RESAMPLES:,} perturbation-level resamples), conditional on the fitted models "
        "and benchmark split. Intervals are unadjusted across comparisons. Bold indicates the best mean among "
        "the nine methods or an interval lying entirely on the side favoring the model. "
        "NA indicates an unavailable estimate or interval."
    )

    def number(value):
        return "NA" if value is None else f"{value:.4g}"

    def cell(value, bold=False):
        return f"<td><strong>{value}</strong></td>" if bold else f"<td>{value}</td>"

    body = []
    previous = None
    for row in rows:
        group = (row["dataset"], row["metric"])
        marker = ' class="block-start"' if group != previous else ""
        interval = "NA"
        if row["difference"] is not None:
            interval = number(row["difference"])
            if row["ci95_low"] is not None:
                interval += f" [{number(row['ci95_low'])}, {number(row['ci95_high'])}]"
            else:
                interval += " [NA]"
        body.append(
            f"<tr{marker}>" + cell(escape(row["model"])) + cell(escape(row["dataset"]))
            + cell(f"{escape(row['metric'])} <span class=\"count\">({row['n_paired']})</span>")
            + cell(number(row["model_mean"]), row["best_model_mean"])
            + cell(number(row["perturbed_mean"]), row["best_baseline_mean"])
            + cell(interval, row["interval_favors_model"]) + "</tr>"
        )
        previous = group
    html = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><title>{escape(title)}</title>
<style>
body {{ margin: 2.5rem auto; padding: 0 1rem; max-width: 61rem;
        color: #252239; font: 14px/1.4 Arial, sans-serif; }}
table {{ width: 100%; border-collapse: collapse; border-bottom: 1.5px solid #373247; }}
caption {{ text-align: left; padding-bottom: 1rem; }}
caption strong {{ display: block; margin-bottom: 0.6rem; font-size: 1.26em; }}
caption span {{ display: block; color: #423e51; }}
thead {{ border-top: 1.5px solid #373247; border-bottom: 1px solid #373247; }}
th, td {{ text-align: left; padding: 0.32rem 0.58rem; }}
th:nth-child(n+4), td:nth-child(n+4) {{ text-align: right; font-variant-numeric: tabular-nums; }}
tr.block-start td {{ border-top: 0.55px solid #d6d3dd; padding-top: 0.46rem; }}
.count {{ color: #605b6d; font-size: 0.90em; }}
@media print {{
  body {{ margin: 0; max-width: none; font-size: 9pt; }}
  thead {{ display: table-header-group; }}
  tr {{ break-inside: avoid; }}
}}
</style>
<table>
<caption><strong>{escape(title)}</strong><span>{escape(note)}</span></caption>
<thead><tr><th>Model</th><th>Dataset</th><th>Metric (paired <i>n</i>)</th>
<th>Model mean</th><th>Perturbed Mean</th><th>Difference [95% CI]</th></tr></thead>
<tbody>{"".join(body)}</tbody>
</table></html>
"""
    path.write_text(html, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--prediction-root", type=Path, default=PREDICTION_ROOT)
    parser.add_argument("--division-root", type=Path, default=DIVISION_ROOT)
    parser.add_argument("--de-root", type=Path, default=DE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    args = parser.parse_args()

    predictions = {(item.dataset, item.method): item
                   for item in discover_predictions(args.prediction_root, tasks=(TASK,)) if item.method in MODELS}
    table_rows, blocked = [], []
    for dataset in dict.fromkeys(args.datasets):
        de_path = args.de_root / TASK / dataset / "default" / "summary.json"
        if not de_path.is_file():
            blocked.append(f"{dataset}: missing observed DE summary {de_path}")
            continue
        summary, labels, eligible = load_de_labels(de_path, dataset)
        if not eligible:
            n = sum(label["n_de_genes"] >= MIN_DE_GENES for label in labels.values())
            print(f"{dataset}: excluded ({n} of {MIN_DE_PERTURBATIONS} required qualifying perturbations).")
            continue

        benchmark = args.division_root / TASK / f"{dataset}.h5ad"
        missing_models = [model for model in MODELS if (dataset, model) not in predictions]
        if missing_models or not benchmark.is_file():
            reasons = []
            if not benchmark.is_file():
                reasons.append(f"missing prepared H5AD {benchmark}")
            if missing_models:
                reasons.append(f"missing model NPZs for {', '.join(missing_models)}")
            blocked.append(f"{dataset}: {len(eligible)} qualifying perturbations, {' and '.join(reasons)}")
            continue

        panel, test_cells, conditions, train_mean = load_benchmark(benchmark, summary, labels, eligible)
        scores = {model: score_model(predictions[dataset, model], panel, test_cells, conditions) for model in MODELS}
        scores[BASELINE] = {name: score_condition(train_mean[None, c.genes], c) for name, c in conditions.items()}
        by_metric = common_metric_scores(scores, conditions)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        figure_path = args.output_dir / f"{dataset}_quantitative_fidelity.pdf"
        plot_dataset(figure_path, DATASETS[dataset], by_metric, len(eligible))
        table_rows.extend(comparisons(DATASETS[dataset], by_metric))
        print(f"{dataset}: {len(eligible)} qualifying perturbations. Saved {figure_path}.")

    if table_rows:
        write_supplement(args.output_dir / "supplementary_quantitative_fidelity.html", table_rows)
        pd.DataFrame(table_rows).to_csv(
            args.output_dir / "supplementary_quantitative_fidelity.tsv", sep="\t", index=False,
        )
    for message in blocked:
        print(f"Input unavailable for {message}", file=sys.stderr)
    if blocked:
        return 1
    if not table_rows:
        print("No selected dataset satisfies the observed DE eligibility criteria.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
