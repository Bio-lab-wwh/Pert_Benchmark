"""Evaluate context specificity in the prepared held-out cell-line folds.

For each source cell line and perturbation, subtract the mean of the observed
training controls of that line from its perturbed training-cell centroid.
The shared reference is the arithmetic mean of these effects across the source
cell lines that contain the perturbation in training. Each contributing cell
line has equal weight. The Perturbation Mean baseline predicts this shared
effect in the target line, or equivalently adds it to the target control
centroid to obtain a predicted expression profile.

Both Pearson metrics use the complete prepared fold gene panel. PCC-delta
correlates the predicted and observed target effects after subtracting the
same observed target control centroid. PCC-ΔCtx, inspired by Systema, first
subtracts the perturbation-specific shared source effect from both target
effects, then correlates the resulting residuals. Each correlation is
calculated across genes for one perturbation. The target controls are pooled
within their cell line and are available in the prepared training split.
Source validation cells and target perturbation cells do not contribute to
the shared source reference.

Constant or unavailable residuals yield undefined PCC-ΔCtx. In particular,
the Perturbation Mean residual is exactly zero. For each model, the two
distributions and their mean change use the same perturbations with both
scores defined. When no paired scores exist, the plot and table retain any
defined conventional PCC scores. The two-sided paired bootstrap interval is
for PCC-ΔCtx minus PCC-delta, with perturbations as the resampling unit.

Run from the repository root with the benchmark data requirements and Matplotlib::

    python -m evaluate.context_specificity
    python -m evaluate.context_specificity --datasets replogle_k562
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
from scipy.stats import gaussian_kde

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluate.common import (
    BASELINE_COLOR, BOOTSTRAP_RESAMPLES, DIVISION_ROOT, MODEL_COLORS, PREDICTION_ROOT,
    ROOT, discover_predictions, mean_ci95,
)
from evaluate.DE_genes import ExpressionFile
from evaluate.evaluation import canonical_condition
from evaluate.perturbation_specificity import prediction_centroids
from evaluate.quantitative_fidelity import READ_CHUNK

TASK = "unseen_cell"
DATASETS = {
    "replogle_k562": "Replogle (K562)",
    "replogle_rpe1": "Replogle (RPE1)",
    "nadig_hepg2": "Nadig (HepG2)",
    "nadig_jurkat": "Nadig (Jurkat)",
}
MODELS = ("TxPert", "State", "PIE")
BASELINE = "Perturbation Mean"
METHODS = (*MODELS, BASELINE)
CONVENTIONAL = "PCC-delta"
CONTEXT = "PCC-ΔCtx"
OUTPUT_DIR = ROOT / "output" / "pdf" / "context_specificity"


@dataclass
class ContextFold:
    panel: pd.Index
    test_cells: pd.DataFrame
    conditions: tuple[str, ...]
    target_control: np.ndarray
    target_effect: np.ndarray
    shared_effect: np.ndarray
    source_counts: np.ndarray


def _read_line(path, dataset, manifest, panel):
    """Aggregate observed controls and the appropriate split's treatment centroids."""
    data = ExpressionFile(path)
    try:
        obs = data.obs
        target = manifest["target_dataset"]
        stored = data.uns.get("benchmark", {}).get("folds", {}).get(target, {})
        split_column = manifest["split_column"]
        if (list(stored.get("ordered_genes", [])) != list(panel)
                or stored.get("split_column") != split_column or stored.get("target_dataset") != target):
            raise ValueError(f"Prepared H5AD and manifest disagree on fold {target}: {path}")
        if set(obs.dataset.astype(str)) != {dataset} or obs.cell_line.nunique() != 1:
            raise ValueError(f"Expected one cell line for {dataset}: {path}")
        line = str(obs.cell_line.iloc[0])
        columns = data.var.index.get_indexer(panel)
        if np.any(columns < 0):
            raise ValueError(f"Genes from the fold panel are missing in {path}")

        split = obs[split_column].astype(str).to_numpy()
        is_target = dataset == target
        if (set(split) - {"train", "val", "test"} or not data.ctrl.any()
                or np.any(data.ctrl & (split != "train"))
                or (is_target and np.any(~data.ctrl & (split != "test")))
                or (not is_target and np.any(split == "test"))):
            raise ValueError(f"Inconsistent source/target split in {path} for fold {target}")
        treatment = ~data.ctrl & (split == ("test" if is_target else "train"))
        active = data.ctrl | treatment
        labels = obs.condition.astype(str).to_numpy()
        conditions = tuple(sorted(set(labels[treatment])))
        if not conditions or any("+" in name or canonical_condition(name) != name for name in conditions):
            raise ValueError(f"Expected canonical single perturbations in {path} for fold {target}")

        order = ["ctrl", *conditions]
        group = pd.Categorical(labels, categories=order).codes
        totals = np.zeros((len(order), len(panel)))
        for start in range(0, len(obs), READ_CHUNK):
            rows = np.arange(start, min(start + READ_CHUNK, len(obs)))
            keep = active[rows]
            if keep.any():
                block = data.dense(rows, columns, READ_CHUNK)
                np.add.at(totals, group[rows[keep]], block[keep])
        counts = np.bincount(group[active], minlength=len(order))
        centroids = totals / counts[:, None]
        control = centroids[0]
        effects = pd.DataFrame(centroids[1:] - control, index=conditions, columns=panel)
        return line, control, effects, obs.loc[treatment].copy() if is_target else None
    finally:
        data.close()


def load_context_fold(directory, target):
    """Read one held-out fold and construct an equally weighted source reference per target."""
    directory = Path(directory)
    with (directory / f"fold_{target}.json").open(encoding="utf-8") as stream:
        manifest = json.load(stream)
    sources = manifest["source_datasets"]
    panel = pd.Index(manifest["ordered_genes"])
    if (manifest["target_dataset"] != target or not sources or len(set(sources)) != len(sources)
            or target in sources or set(sources) - DATASETS.keys() or not panel.is_unique or len(panel) < 2):
        raise ValueError(f"Invalid prepared fold manifest for {target}")

    target_line, target_control, target_effects, test_cells = _read_line(
        directory / f"{target}.h5ad", target, manifest, panel,
    )
    source_effects = {}
    for dataset in sources:
        line, _, effects, _ = _read_line(directory / f"{dataset}.h5ad", dataset, manifest, panel)
        if line == target_line or line in source_effects:
            raise ValueError(f"Source and target identifiers must represent distinct cell lines in fold {target}")
        source_effects[line] = effects
    grouped = pd.concat(source_effects, names=["cell_line", "condition"]).groupby(level="condition", sort=False)
    conditions = tuple(target_effects.index)
    shared = grouped.mean().reindex(conditions)
    source_counts = grouped.size().reindex(conditions, fill_value=0).to_numpy()
    return ContextFold(panel, test_cells, conditions, target_control, target_effects.to_numpy(),
                       shared.to_numpy(), source_counts)


def pearson_rows(pred, truth):
    """Compute per-perturbation Pearson coefficients with undefined rows as NaN."""
    valid = np.isfinite(pred).all(axis=1) & np.isfinite(truth).all(axis=1)
    x, y = pred[valid], truth[valid]
    varying = (np.ptp(x, axis=1) > 0) & (np.ptp(y, axis=1) > 0)
    x = x[varying] - x[varying].mean(axis=1, keepdims=True)
    y = y[varying] - y[varying].mean(axis=1, keepdims=True)
    denom = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
    numerator = np.einsum("ij,ij->i", x, y)
    values = np.divide(numerator, denom, out=np.full(len(denom), np.nan), where=denom > 0)
    result = np.full(len(pred), np.nan)
    result[np.flatnonzero(valid)[varying]] = np.clip(values, -1, 1)
    return result


def score_effects(fold, pred_effect):
    """Evaluate both correlations for one method on identical target effects."""
    return pd.DataFrame({
        CONVENTIONAL: pearson_rows(pred_effect, fold.target_effect),
        CONTEXT: pearson_rows(pred_effect - fold.shared_effect, fold.target_effect - fold.shared_effect),
    }, index=fold.conditions)


def _plotted_scores(frame):
    paired = frame.dropna()
    if not paired.empty:
        return paired[CONVENTIONAL], paired[CONTEXT]
    return frame[CONVENTIONAL].dropna(), paired[CONTEXT]


def _draw_cloud(ax, samples, base, color):
    if len(samples) < 2 or np.ptp(samples) < 1e-12:
        ax.hlines(samples[0], base, base + .18, color=color, linewidth=.85, zorder=4)
        return
    kde = gaussian_kde(samples)
    bandwidth = float(np.sqrt(kde.covariance[0, 0]))
    grid = np.linspace(max(-1, min(samples) - 2.5 * bandwidth),
                       min(1, max(samples) + 2.5 * bandwidth), 180)
    density = kde(grid)
    width = .29 * density / density.max()
    ax.fill_betweenx(grid, base, base + width, color=color, alpha=.32, linewidth=0, zorder=2)
    ax.plot(base + width, grid, color=color, linewidth=.6, zorder=3)
    median = np.median(samples)
    ax.hlines(median, base, base + np.interp(median, grid, width), color=color, linewidth=.9, zorder=4)


def plot_fold(path, dataset, scores, n_test, *, preview=False):
    """Save a vertical raincloud comparison with editable PDF text and paths."""
    ink = "#292638"
    with mpl.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "pdf.compression": 6}):
        figure = Figure(figsize=(5.45, 3.08), facecolor="white")
        FigureCanvasPdf(figure)
        ax = figure.subplots()
        figure.subplots_adjust(left=.135, right=.974, top=.77, bottom=.18)
        figure.text(.034, .955, dataset, color=ink, fontsize=13, weight="bold", va="top")
        heading = "SYNTHETIC LAYOUT PREVIEW" if preview else f"{n_test} held-out perturbations"
        figure.text(.974, .945, heading, fontsize=7.3, color="#514D64", va="top", ha="right")
        figure.text(.034, .856, "PCC-delta points and boxes       PCC-ΔCtx half-density",
                    fontsize=7.7, color="#514D64", va="top")
        ax.spines[["right", "top"]].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set(linewidth=.46, color="#817C91")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E8E5EE", linewidth=.45)
        ax.axhline(0, color="#C7C3D2", linewidth=.55, zorder=0)
        ax.set_xlim(-.52, len(METHODS) - .48)
        ax.set_ylim(-1.04, 1.04)
        ax.set_yticks([-1, -.5, 0, .5, 1], ["−1", "−0.5", "0", "0.5", "1"])
        ax.set_ylabel("Pearson correlation", fontsize=8.7, color=ink, labelpad=5)
        ax.tick_params(axis="y", labelsize=7, length=2.5, width=.45, colors="#514D64")
        ax.tick_params(axis="x", labelsize=8, length=0, pad=6, colors=ink)
        rng = np.random.default_rng(0)
        labels = []
        for pos, method in enumerate(METHODS):
            color = MODEL_COLORS.get(method, BASELINE_COLOR)
            traditional, residual = _plotted_scores(scores[method])
            label = "Perturbation\nMean" if method == BASELINE else method
            labels.append(f"{label}\n(n={len(traditional)})" if len(traditional) != n_test else label)
            if len(traditional):
                ax.boxplot(
                    traditional, positions=[pos - .108], widths=.13, patch_artist=True,
                    showfliers=False, manage_ticks=False,
                    boxprops={"facecolor": mpl.colors.to_rgba(color, .24), "edgecolor": color, "linewidth": .58},
                    whiskerprops={"color": color, "linewidth": .52},
                    capprops={"color": color, "linewidth": .52},
                    medianprops={"color": ink, "linewidth": .78},
                )
                ax.scatter(pos - .228 + rng.uniform(-.063, .063, len(traditional)), traditional,
                           s=6.2, color=color, alpha=.67, linewidths=0, zorder=3)
            else:
                ax.text(pos - .17, 0, "NA", ha="center", va="bottom", color="#625E71", fontsize=7.4)
            if len(residual):
                _draw_cloud(ax, residual.to_numpy(), pos + .024, color)
            else:
                ax.text(pos + .177, 0, "NA", ha="center", va="bottom", color="#625E71", fontsize=7.4)
        ax.set_xticks(range(len(METHODS)), labels)
        figure.savefig(path, format="pdf", metadata={"Title": f"Context specificity | {dataset}"})


def comparisons(dataset, scores):
    """Report means and the paired change from PCC-delta to PCC-ΔCtx."""
    for method in METHODS:
        frame = scores[method]
        traditional, residual = _plotted_scores(frame)
        paired = frame.dropna()
        delta, low, high = mean_ci95(paired[CONTEXT] - paired[CONVENTIONAL])
        yield {
            "target_dataset": dataset, "method": method,
            "n_pcc_delta": len(traditional), "n_paired": len(paired),
            "mean_pcc_delta": float(traditional.mean()) if len(traditional) else None,
            "mean_pcc_delta_ctx": float(residual.mean()) if len(residual) else None,
            "mean_change": delta, "ci95_low": low, "ci95_high": high,
            "interval_below_zero": high is not None and high < 0,
        }


def write_supplement(path, rows, *, preview=False):
    """Write the manuscript-style confidence-interval table and its methods note."""
    title = "Supplementary Table. Change in Pearson correlation after adjusting for source effects"
    if preview:
        title = f"Synthetic layout preview | {title}"
    note = (
        "The shared reference averages training-control-subtracted effects equally across the available "
        "source cell lines for each perturbation. PCC-ΔCtx correlates the observed and predicted "
        "target effects after subtracting this reference. Both metrics use all genes in the held-out "
        "fold panel. Model means are paired across perturbations with both correlations defined. "
        "If no pairs are available, any defined conventional PCCs are summarized separately. "
        "Perturbation Mean predicts the shared effect, producing a zero residual and an undefined "
        "PCC-ΔCtx. Changes are PCC-ΔCtx minus PCC-delta. Intervals are unadjusted paired 95% "
        f"percentile bootstrap intervals ({BOOTSTRAP_RESAMPLES:,} perturbation-level resamples), "
        "conditional on the fitted model, benchmark split, and estimated source reference. "
        "Bold indicates an interval lying entirely below zero. NA indicates an unavailable estimate or interval."
    )

    def fmt(value):
        return "NA" if value is None else f"{value:.4g}"

    body = []
    for row in rows:
        interval = fmt(row["mean_change"])
        if row["mean_change"] is not None:
            bounds = (f"{fmt(row['ci95_low'])}, {fmt(row['ci95_high'])}"
                      if row["ci95_low"] is not None else "NA")
            interval += f" [{bounds}]"
        if row["interval_below_zero"]:
            interval = f"<strong>{interval}</strong>"
        group = ' class="group"' if row["method"] == METHODS[0] else ""
        body.append(
            f"<tr{group}><td>{escape(row['target_dataset'])}</td><td>{escape(row['method'])}</td>"
            f"<td>{fmt(row['mean_pcc_delta'])} ({row['n_pcc_delta']})</td>"
            f"<td>{fmt(row['mean_pcc_delta_ctx'])}</td><td>{row['n_paired']}</td><td>{interval}</td></tr>"
        )
    path.write_text(f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><title>{escape(title)}</title>
<style>
body {{ margin: 2rem auto; padding: 0 1rem; max-width: 61rem; color: #252239;
        font: 14px/1.45 Arial, sans-serif; }}
table {{ width: 100%; border-collapse: collapse; border-bottom: 1.5px solid #373247; }}
caption {{ padding-bottom: 1rem; text-align: left; }}
caption strong {{ display: block; margin-bottom: .55rem; font-size: 1.24em; }}
caption span {{ display: block; color: #423e51; }}
thead {{ border-top: 1.5px solid #373247; border-bottom: 1px solid #373247; }}
th, td {{ text-align: left; padding: .35rem .57rem; }}
th:nth-child(n+3), td:nth-child(n+3) {{ text-align: right; font-variant-numeric: tabular-nums; }}
.group td {{ border-top: .55px solid #d6d3dd; }}
@media print {{
  body {{ margin: 0; max-width: none; font-size: 9pt; }}
  thead {{ display: table-header-group; }}
  tr {{ break-inside: avoid; }}
}}
</style>
<table><caption><strong>{escape(title)}</strong><span>{escape(note)}</span></caption>
<thead><tr><th>Held-out dataset</th><th>Method</th><th>PCC-delta mean (<i>n</i>)</th>
<th>PCC-ΔCtx mean</th><th>Paired <i>n</i></th><th>Change [95% CI]</th></tr></thead>
<tbody>{"".join(body)}</tbody></table></html>
""", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--prediction-root", type=Path, default=PREDICTION_ROOT)
    parser.add_argument("--division-root", type=Path, default=DIVISION_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    args = parser.parse_args()

    files = {(item.dataset, item.method): item
             for item in discover_predictions(args.prediction_root, tasks=(TASK,)) if item.method in MODELS}
    directory = args.division_root / TASK
    table_rows, blocked = [], []
    for target in dict.fromkeys(args.datasets):
        reasons = []
        if not (directory / f"fold_{target}.json").is_file():
            reasons.append(f"missing fold manifest {directory / f'fold_{target}.json'}")
        missing = [model for model in MODELS if (target, model) not in files]
        if missing:
            reasons.append(f"missing NPZs for {', '.join(missing)}")
        if reasons:
            blocked.append(f"{target}: {' and '.join(reasons)}")
            continue
        try:
            fold = load_context_fold(directory, target)
        except FileNotFoundError as error:
            blocked.append(f"{target}: missing prepared H5AD {error.filename}")
            continue
        scores = {}
        for model in MODELS:
            centroids = prediction_centroids(files[target, model], fold)
            scores[model] = score_effects(fold, centroids - fold.target_control)
        scores[BASELINE] = score_effects(fold, fold.shared_effect)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        path = args.output_dir / f"{target}_context_specificity.pdf"
        plot_fold(path, DATASETS[target], scores, len(fold.conditions))
        table_rows.extend(comparisons(DATASETS[target], scores))
        supported = np.count_nonzero(fold.source_counts)
        print(f"{target}: source reference available for {supported}/{len(fold.conditions)} test perturbations. Saved {path}.")

    if table_rows:
        write_supplement(args.output_dir / "supplementary_context_specificity.html", table_rows)
        pd.DataFrame(table_rows).to_csv(args.output_dir / "supplementary_context_specificity.tsv",
                                        sep="\t", index=False)
    for message in blocked:
        print(f"Input unavailable for {message}", file=sys.stderr)
    return int(bool(blocked))


if __name__ == "__main__":
    sys.exit(main())
