"""Evaluate perturbation specificity in the six unseen single-gene screens.

PCC-ΔPert follows Systema's training reference: an equally weighted mean of
the centroids of the distinct training perturbations. Subtract this vector
from the predicted and observed centroids before correlating the residuals
over each condition's observed DE genes. A condition requires at least 10
observed DE genes and a dataset requires at least five qualifying conditions.
This uses all qualifying observed DE genes instead of a fixed top-k panel.

PDS follows the Arc 2025 Virtual Cell Challenge L1 rank and normalization:
1 - (rank - 1) / N. The query for each predicted condition is ranked against
the observed effects of all N test perturbations. This benchmark uses every
gene in the training panel, one common observed training-control centroid
for both sides, and average ranks for exact ties. These choices preserve the
full-panel comparison and remove tie-breaking by label order. DE eligibility
does not apply to PDS. The 2026 challenge uses a different cosine variant.

Perturbed Mean is the pooled mean over perturbed training cells, consistent
with quantitative_fidelity.py. It differs from the equally weighted Systema
reference when training conditions have unequal cell counts. PCC-ΔPert is
undefined for constant residuals, including the baseline when both means
coincide. Defined scores are shown per method. The paired 95% confidence
intervals use only perturbations with defined scores for both methods and
condition on the benchmark split and the PDS candidate pool.

Sources:
    https://www.nature.com/articles/s41587-025-02777-8
    https://arcinstitute.org/news/behind-the-data-virtual-cell-challenge
    https://github.com/ArcInstitute/cell-eval2/blob/main/docs/metrics.md

Run with the benchmark data requirements and Matplotlib from the repository root::

    python -m evaluate.perturbation_specificity
    python -m evaluate.perturbation_specificity --datasets adamson --metrics pds
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from html import escape
from pathlib import Path
import sys

import matplotlib as mpl
from matplotlib.backends.backend_pdf import FigureCanvasPdf
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluate.common import (
    BASELINE_COLOR, BOOTSTRAP_RESAMPLES, DE_ROOT, DIVISION_ROOT,
    MIN_DE_GENES, MIN_DE_PERTURBATIONS, MODEL_COLORS, PREDICTION_ROOT, ROOT,
    discover_predictions, mean_ci95,
)
from evaluate.DE_genes import ExpressionFile
from evaluate.evaluation import _counts, _scalar, _strings, canonical_condition
from evaluate.quantitative_fidelity import BASELINE, DATASETS, MODELS as CELL_MODELS, READ_CHUNK, TASK, load_de_labels

MODELS = (*CELL_MODELS, "PIE")
METHODS = (*MODELS, BASELINE)
METRIC_NAMES = {"pcc-delta-pert": "PCC-ΔPert", "pds": "PDS"}
OUTPUT_DIR = ROOT / "output" / "pdf" / "perturbation_specificity"


@dataclass
class Screen:
    panel: pd.Index
    test_cells: pd.DataFrame
    conditions: tuple[str, ...]
    truth: np.ndarray
    control: np.ndarray
    systema_reference: np.ndarray
    perturbed_mean: np.ndarray


def load_screen(path, dataset):
    """Aggregate authoritative split centroids from the prepared H5AD in row blocks."""
    data = ExpressionFile(path)
    try:
        obs = data.obs
        panel = pd.Index(data.uns.get("gene_panel", {}).get("ordered_genes", []))
        columns = data.var.index.get_indexer(panel) if panel.is_unique else np.array([-1])
        if len(panel) < 2 or np.any(columns < 0):
            raise ValueError(f"Invalid prepared training gene panel: {path}")
        if set(obs.dataset.astype(str)) != {dataset} or obs.cell_line.nunique() != 1:
            raise ValueError(f"Expected one dataset and cell line matching {dataset}: {path}")
        labels = obs.condition.astype(str).to_numpy()
        splits = obs["split"].astype(str).to_numpy()
        train = splits == "train"
        test = splits == "test"
        train_names = sorted(set(labels[train & ~data.ctrl]))
        test_names = tuple(sorted(set(labels[test & ~data.ctrl])))
        if not (train_names and test_names and data.ctrl.any()) or np.any(data.ctrl & ~train):
            raise ValueError(f"Expected training controls, training perturbations, and test perturbations: {path}")
        if set(train_names).intersection(test_names) or any(
            "+" in name or canonical_condition(name) != name for name in (*train_names, *test_names)
        ):
            raise ValueError(f"Expected disjoint, canonical single-gene train and test conditions: {path}")

        order = ["ctrl", *train_names, *test_names]
        groups = pd.Categorical(labels, categories=order).codes
        active = train | test
        sums = np.zeros((len(order), len(panel)), dtype=float)
        for first in range(0, len(obs), READ_CHUNK):
            rows = np.arange(first, min(first + READ_CHUNK, len(obs)))
            keep = active[rows]
            if keep.any():
                np.add.at(sums, groups[rows[keep]], data.dense(rows, columns, READ_CHUNK)[keep])
        counts = np.bincount(groups[active], minlength=len(order))
        centroids = sums / counts[:, None]
        split_at = 1 + len(train_names)
        reference = centroids[1:split_at].mean(axis=0)
        train_counts = counts[1:split_at]
        pooled = sums[1:split_at].sum(axis=0) / train_counts.sum()
        if np.all(train_counts == train_counts[0]):
            pooled = reference.copy()
        return Screen(panel, obs.loc[test].copy(), test_names, centroids[split_at:],
                      centroids[0], reference, pooled)
    finally:
        data.close()


def prediction_centroids(artifact, screen):
    """Align cell predictions or cell-count-weighted PIE batch means to the test roster."""
    test = screen.test_cells
    with artifact.open() as archive:
        if "fold" in archive and _scalar(archive, "fold") != artifact.fold:
            raise ValueError(f"Prediction fold disagrees with the prepared benchmark: {artifact.path}")
        if _scalar(archive, "expression_scale") != "log1p_normalized":
            raise ValueError(f"Expected log1p-normalized expression: {artifact.path}")
        n = archive["condition"].size
        conditions = np.array([canonical_condition(c) for c in _strings(archive["condition"], n, "condition")])
        batches = _strings(archive["batch"], n, "batch")
        for field in ("dataset", "cell_line"):
            values = _strings(archive[field], n, field, scalar=True)
            if set(values) != set(test[field].astype(str)):
                raise ValueError(f"Prediction {field} disagrees with the prepared benchmark: {artifact.path}")
        genes = pd.Index(_strings(archive["gene_names"], len(screen.panel), "gene_names"))
        columns = genes.get_indexer(screen.panel) if genes.is_unique else np.array([-1])
        if np.any(columns < 0):
            raise ValueError(f"Prediction genes must match the complete training panel: {artifact.path}")

        representation = _scalar(archive, "representation", "cell")
        weights = np.ones(n)
        if representation == "cell":
            ids = pd.Index(_strings(archive["cell_ids"], n, "cell_ids"))
            rows = ids.get_indexer(test.index) if ids.is_unique else np.array([-1])
            if (n != len(test) or np.any(rows < 0)
                    or not np.array_equal(conditions[rows], test.condition.astype(str).to_numpy())
                    or not np.array_equal(batches[rows], test.batch.astype(str).to_numpy())):
                raise ValueError(f"Prediction cells and their condition/batch labels must match the test split: {artifact.path}")
        elif representation == "batch_mean":
            weights = _counts(archive["n_cells"], n, "n_cells")
            pairs = list(zip(conditions, batches))
            expected = Counter(zip(test.condition.astype(str), test.batch.astype(str)))
            if len(set(pairs)) != n or dict(zip(pairs, weights.astype(int))) != expected:
                raise ValueError(f"Batch-mean predictions must cover each test condition/batch and its true cell count: {artifact.path}")
        else:
            raise ValueError(f"Unsupported prediction representation {representation}: {artifact.path}")

        pred = archive["pred"]
        if pred.shape != (n, len(genes)) or pred.dtype.kind not in "fiu" or not np.isfinite(pred).all():
            raise ValueError(f"Invalid prediction matrix: {artifact.path}")
        return np.stack([
            np.average(pred[np.ix_(rows, columns)], weights=weights[rows], axis=0)
            for rows in (np.flatnonzero(conditions == name) for name in screen.conditions)
        ])


def de_panels(screen, summary, labels, eligible):
    """Align per-condition observed DE panels to the prepared benchmark."""
    test = screen.test_cells
    counts = Counter(test.condition.astype(str))
    if (set(summary["gene_names"]) != set(screen.panel) or counts.keys() != labels.keys()
            or set(test.cell_line.astype(str)) != {summary["cell_line"]}
            or any(row["n_test_cells"] != counts[name] for name, row in labels.items())):
        raise ValueError("Observed DE cache and prepared H5AD use different panels, contexts, or test conditions")
    positions = {name: i for i, name in enumerate(screen.conditions)}
    return {name: (positions[name], screen.panel.get_indexer(labels[name]["de_genes"])) for name in eligible}


def pcc_delta_pert(pred, truth, reference, panels):
    """Evaluate Pearson correlations relative to the training perturbation reference."""
    result = {}
    for name, (row, genes) in panels.items():
        ref = reference[genes]
        x = pred[row, genes] - ref
        y = truth[row, genes] - ref
        tolerance = 64 * np.finfo(float).eps * max(1, np.max(np.abs(ref)))
        result[name] = float(pearsonr(x, y).statistic) if min(np.ptp(x), np.ptp(y)) > tolerance else np.nan
    return result


def pds(pred, truth, control):
    """Return full-panel L1 discrimination scores with Arc 2025 normalization and midranks."""
    distances = cdist(pred - control, truth - control, metric="cityblock")
    matches = distances.diagonal()[:, None]
    closer = (distances < matches).sum(axis=1)
    tied = (distances == matches).sum(axis=1)
    return 1 - (closer + (tied - 1) / 2) / len(truth)


def metric_scores(metric, screen, predictions, panels):
    if metric == "pcc-delta-pert":
        return pd.DataFrame({
            method: pcc_delta_pert(pred, screen.truth, screen.systema_reference, panels)
            for method, pred in predictions.items()
        })
    return pd.DataFrame({
        method: pds(pred, screen.truth, screen.control) for method, pred in predictions.items()
    }, index=screen.conditions)


def plot_metric(path, dataset, metric, scores, *, preview=False):
    """Save a compact box-and-points panel as an editable vector PDF."""
    ink = "#292638"
    with mpl.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "pdf.compression": 6}):
        figure = Figure(figsize=(6.85, 2.65), facecolor="white")
        FigureCanvasPdf(figure)
        ax = figure.subplots()
        figure.subplots_adjust(left=0.108, right=0.985, top=0.80, bottom=0.22)
        figure.text(0.035, 0.943, dataset, fontsize=12.5, weight="bold", color=ink, va="top")
        headline = "SYNTHETIC LAYOUT PREVIEW" if preview else f"{len(scores)} test perturbations"
        figure.text(0.983, 0.931, headline, ha="right", va="top", fontsize=7.1, color="#514D64")
        ax.grid(axis="y", color="#E7E4ED", linewidth=0.43)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        for side in ("bottom", "left"):
            ax.spines[side].set(linewidth=0.45, color="#817C91")
        ax.set_ylabel(f"{METRIC_NAMES[metric]} ↑", color=ink, fontsize=9, labelpad=6)
        ticks = [0, .25, .5, .75, 1] if metric == "pds" else [-1, -.5, 0, .5, 1]
        ax.set_yticks(ticks, [f"{tick:g}" for tick in ticks])
        ax.set_ylim(ticks[0] - .045, 1.045 if metric == "pds" else 1.085)
        ax.tick_params(axis="y", labelsize=7, length=2.4, width=0.45, colors="#514D64")
        ax.tick_params(axis="x", labelsize=7.2, length=0, pad=5, colors=ink)
        ax.set_xlim(-0.5, len(METHODS) - 0.5)
        jitter = np.random.default_rng(0).uniform(-0.19, 0.19, len(scores))
        labels = []
        for position, method in enumerate(METHODS):
            color = MODEL_COLORS.get(method, BASELINE_COLOR)
            valid = scores[method].notna().to_numpy()
            values = scores.loc[valid, method].to_numpy()
            label = "Perturbed\nMean" if method == BASELINE else method
            labels.append(f"{label}\n(n={len(values)})" if len(values) != len(scores) else label)
            if not len(values):
                ax.text(position, 0.49, "NA", transform=ax.get_xaxis_transform(),
                        ha="center", va="center", fontsize=8, color="#6E697E")
                continue
            ax.boxplot(
                values, positions=[position], widths=.58, patch_artist=True, manage_ticks=False,
                showfliers=False, boxprops={"facecolor": mpl.colors.to_rgba(color, .21),
                                           "edgecolor": color, "linewidth": .55},
                whiskerprops={"color": color, "linewidth": .48},
                capprops={"color": color, "linewidth": .48},
                medianprops={"color": ink, "linewidth": .72},
            )
            ax.scatter(position + jitter[valid], values, s=5.8, color=color,
                       alpha=.62, linewidths=0, zorder=3)
        ax.set_xticks(range(len(METHODS)), labels)
        figure.savefig(path, format="pdf", metadata={"Title": f"{METRIC_NAMES[metric]} | {dataset}"})


def comparisons(dataset, metric, scores):
    """Compare each method with Perturbed Mean on shared defined perturbations."""
    baseline = scores[BASELINE].dropna()
    for model in MODELS:
        model_scores = scores[model].dropna()
        paired = scores[[BASELINE, model]].dropna()
        delta, low, high = mean_ci95(paired[BASELINE] - paired[model])
        yield {
            "model": model, "dataset": dataset, "metric": METRIC_NAMES[metric],
            "n_model": len(model_scores), "n_baseline": len(baseline), "n_paired": len(paired),
            "model_mean": float(model_scores.mean()) if len(model_scores) else None,
            "perturbed_mean": float(baseline.mean()) if len(baseline) else None,
            "difference": delta, "ci95_low": low, "ci95_high": high,
            "interval_favors_model": high is not None and high < 0,
        }


def write_supplement(path, rows, *, preview=False):
    """Write a manuscript-style HTML table with the comparison note above the header."""
    title = "Supplementary Table. Perturbation specificity relative to Perturbed Mean"
    if preview:
        title = f"Synthetic layout preview | {title}"
    note = (
        f"PCC-ΔPert uses observed DE genes for conditions with at least {MIN_DE_GENES} DE genes "
        f"in datasets with at least {MIN_DE_PERTURBATIONS} qualifying conditions. PDS uses all test "
        "perturbations and genes in the training panel and follows the Arc 2025 L1 rank normalization "
        "with midranks for ties. The Systema reference weights training perturbations equally. "
        "Perturbed Mean weights perturbed training cells equally. Means use each method's defined "
        "scores. Contrasts are Perturbed Mean minus model on the shared defined conditions. "
        f"Intervals are unadjusted paired 95% percentile bootstrap intervals ({BOOTSTRAP_RESAMPLES:,} "
        "perturbation-level resamples), conditional on the fitted models, split, and PDS candidate pool. "
        "Bold indicates an interval lying entirely below zero, favoring the model. NA indicates "
        "an unavailable estimate or interval, including correlations with constant residuals."
    )

    def fmt(value):
        return "NA" if value is None else f"{value:.4g}"

    body = []
    previous = None
    for row in rows:
        group = (row["dataset"], row["metric"])
        marker = ' class="group"' if group != previous else ""
        interval = fmt(row["difference"])
        if row["difference"] is not None:
            ci = (f"{fmt(row['ci95_low'])}, {fmt(row['ci95_high'])}"
                  if row["ci95_low"] is not None else "NA")
            interval += f" [{ci}]"
        if row["interval_favors_model"]:
            interval = f"<strong>{interval}</strong>"
        body.append(
            f"<tr{marker}><td>{escape(row['model'])}</td><td>{escape(row['dataset'])}</td>"
            f"<td>{escape(row['metric'])}</td><td>{fmt(row['model_mean'])} ({row['n_model']})</td>"
            f"<td>{fmt(row['perturbed_mean'])} ({row['n_baseline']})</td>"
            f"<td>{row['n_paired']}</td><td>{interval}</td></tr>"
        )
        previous = group
    path.write_text(f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><title>{escape(title)}</title>
<style>
body {{ margin: 2rem auto; padding: 0 1rem; max-width: 64rem; color: #252239;
        font: 14px/1.45 Arial, sans-serif; }}
table {{ width: 100%; border-collapse: collapse; border-bottom: 1.5px solid #373247; }}
caption {{ text-align: left; padding-bottom: 1rem; }}
caption strong {{ display: block; margin-bottom: .55rem; font-size: 1.25em; }}
caption span {{ display: block; color: #423e51; }}
thead {{ border-top: 1.5px solid #373247; border-bottom: 1px solid #373247; }}
th, td {{ text-align: left; padding: .33rem .57rem; }}
th:nth-child(n+4), td:nth-child(n+4) {{ text-align: right; font-variant-numeric: tabular-nums; }}
.group td {{ border-top: .55px solid #d6d3dd; }}
@media print {{
  body {{ margin: 0; max-width: none; font-size: 9pt; }}
  thead {{ display: table-header-group; }}
  tr {{ break-inside: avoid; }}
}}
</style>
<table><caption><strong>{escape(title)}</strong><span>{escape(note)}</span></caption>
<thead><tr><th>Model</th><th>Dataset</th><th>Metric</th><th>Model mean (<i>n</i>)</th>
<th>Perturbed Mean (<i>n</i>)</th><th>Paired <i>n</i></th><th>Difference [95% CI]</th></tr></thead>
<tbody>{"".join(body)}</tbody></table></html>
""", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--prediction-root", type=Path, default=PREDICTION_ROOT)
    parser.add_argument("--division-root", type=Path, default=DIVISION_ROOT)
    parser.add_argument("--de-root", type=Path, default=DE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--metrics", nargs="+", choices=METRIC_NAMES, default=list(METRIC_NAMES))
    args = parser.parse_args()
    files = {(item.dataset, item.method): item
             for item in discover_predictions(args.prediction_root, tasks=(TASK,)) if item.method in MODELS}
    table_rows, blocked = [], []
    for dataset in dict.fromkeys(args.datasets):
        metrics = list(dict.fromkeys(args.metrics))
        if "pcc-delta-pert" in metrics:
            de_path = args.de_root / TASK / dataset / "default" / "summary.json"
            if not de_path.is_file():
                blocked.append(f"{dataset} PCC-ΔPert: missing observed DE summary {de_path}")
                metrics.remove("pcc-delta-pert")
            else:
                summary, labels, eligible = load_de_labels(de_path, dataset)
                if not eligible:
                    n = sum(row["n_de_genes"] >= MIN_DE_GENES for row in labels.values())
                    print(f"{dataset} PCC-ΔPert: excluded ({n} of {MIN_DE_PERTURBATIONS} required qualifying perturbations).")
                    metrics.remove("pcc-delta-pert")
        if not metrics:
            continue
        benchmark = args.division_root / TASK / f"{dataset}.h5ad"
        missing = [model for model in MODELS if (dataset, model) not in files]
        if not benchmark.is_file() or missing:
            reasons = ([] if benchmark.is_file() else [f"missing prepared H5AD {benchmark}"])
            if missing:
                reasons.append(f"missing NPZs for {', '.join(missing)}")
            blocked.append(f"{dataset} {', '.join(METRIC_NAMES[m] for m in metrics)}: {' and '.join(reasons)}")
            continue

        screen = load_screen(benchmark, dataset)
        panels = de_panels(screen, summary, labels, eligible) if "pcc-delta-pert" in metrics else None
        predictions = {model: prediction_centroids(files[dataset, model], screen) for model in MODELS}
        predictions[BASELINE] = np.broadcast_to(screen.perturbed_mean, screen.truth.shape)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for metric in metrics:
            scores = metric_scores(metric, screen, predictions, panels)
            path = args.output_dir / f"{dataset}_{metric}.pdf"
            plot_metric(path, DATASETS[dataset], metric, scores)
            table_rows.extend(comparisons(DATASETS[dataset], metric, scores))
            print(f"{dataset} {METRIC_NAMES[metric]}: {len(scores)} test perturbations. Saved {path}.")

    if table_rows:
        write_supplement(args.output_dir / "supplementary_perturbation_specificity.html", table_rows)
        pd.DataFrame(table_rows).to_csv(
            args.output_dir / "supplementary_perturbation_specificity.tsv", sep="\t", index=False,
        )
    for message in blocked:
        print(f"Input unavailable for {message}", file=sys.stderr)
    return int(bool(blocked))


if __name__ == "__main__":
    sys.exit(main())
