"""Plot PCC-delta and PCC-ΔPert and compare Adamson library-transfer folds.

Each correlation uses the same observed DE genes for that held-out condition.
PCC-delta subtracts the target-library non-targeting control mean from both
predicted and observed centroids. PCC-ΔPert subtracts the source-library
training perturbation reference, with equal weight per training condition.
Source controls and validation cells are excluded from that reference.

Compare A_to_A with B_to_A and B_to_B with A_to_B, holding the target library,
test cells and DE gene labels fixed. For each model and metric the plotted
points/densities and the table use conditions with finite PCC in both folds.
The table reports cross minus within and a paired perturbation bootstrap CI.

Run: python -m evaluate.Adamson_batch_specificity
Outputs: four vector PDFs and batch_comparisons.tsv.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import matplotlib as mpl
from matplotlib.backends.backend_pdf import FigureCanvasPdf
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluate.common import (DE_ROOT, DIVISION_ROOT, MODEL_COLORS, PREDICTION_ROOT,
                             ROOT, PredictionFile, mean_ci95)
from evaluate.context_specificity import _draw_cloud
from evaluate.DE_genes import ExpressionFile
from evaluate.evaluation import _scalar
from evaluate.perturbation_specificity import de_panels, pcc_delta_pert, prediction_centroids
from evaluate.quantitative_fidelity import MODELS, READ_CHUNK, load_de_labels
from run_baseline.adamson_batch import FOLDS, TASK, validate_fold
from run_baseline.artifacts import sha256


OUTPUT_DIR = ROOT / "output" / "pdf" / "adamson_batch_specificity"
PAIRS = (("A", "A_to_A", "B_to_A"), ("B", "B_to_B", "A_to_B"))
METRICS = {"pcc_delta": "PCC-delta", "pcc_delta_pert": "PCC-ΔPert"}


@dataclass
class BatchScreen:
    panel: pd.Index
    test_cells: pd.DataFrame
    conditions: tuple[str, ...]
    truth: np.ndarray
    control: np.ndarray
    systema_reference: np.ndarray


def load_screen(path, fold):
    """Aggregate target controls, source training perturbations and test truth."""
    data = ExpressionFile(path)
    try:
        obs = data.obs
        validate_fold(obs, fold)
        source, target = fold.split("_to_")
        benchmark = data.uns["benchmark"]
        if (benchmark.get("task") != "unseen_perturbation_by_library"
                or benchmark.get("source_batch") != source or benchmark.get("target_batch") != target
                or obs.cell_line.nunique() != 1):
            raise ValueError(f"Invalid Adamson fold metadata: {path}")
        panel = pd.Index(data.uns["gene_panel"]["ordered_genes"])
        columns = data.var.index.get_indexer(panel)
        if len(panel) < 2 or not panel.is_unique or np.any(columns < 0):
            raise ValueError(f"Invalid ordered gene panel: {path}")

        labels = obs.condition.astype(str).to_numpy()
        train = obs.split.eq("train").to_numpy() & ~data.ctrl
        test = obs.split.eq("test").to_numpy() & ~data.ctrl
        controls = data.ctrl & obs.batch.eq(target).to_numpy()
        train_names = sorted(set(labels[train]))
        test_names = tuple(sorted(set(labels[test])))
        order = ["ctrl", *train_names, *test_names]
        groups = pd.Categorical(labels, categories=order).codes
        active = train | test | controls
        sums = np.zeros((len(order), len(panel)), dtype=float)
        for first in range(0, len(obs), READ_CHUNK):
            rows = np.flatnonzero(active[first:first + READ_CHUNK]) + first
            if len(rows):
                np.add.at(sums, groups[rows], data.dense(rows, columns, READ_CHUNK))
        counts = np.bincount(groups[active], minlength=len(order))
        centroids = sums / counts[:, None]
        split_at = 1 + len(train_names)
        return BatchScreen(panel, obs.loc[test].copy(), test_names, centroids[split_at:],
                           centroids[0], centroids[1:split_at].mean(axis=0))
    finally:
        data.close()


def load_panels(path, fold, screen):
    summary, labels, eligible = load_de_labels(path, "adamson", task=TASK, fold=fold)
    if summary.get("target_batch") != fold[-1] or not eligible:
        raise ValueError(f"Unexpected target library or too few eligible DE conditions: {path}")
    panels = de_panels(screen, summary, labels, eligible)
    return panels, summary["method"]


def verify_comparison(within, cross, within_panels, cross_panels, target):
    fields = ["condition", "batch", "dataset", "cell_line"]
    if (not within.panel.equals(cross.panel)
            or not within.test_cells[fields].astype(str).equals(cross.test_cells[fields].astype(str))
            or not np.array_equal(within.truth, cross.truth) or not np.array_equal(within.control, cross.control)):
        raise ValueError(f"Within- and cross-library folds disagree on the observed test data for {target}")
    if within_panels.keys() != cross_panels.keys() or any(
        left[0] != cross_panels[name][0] or not np.array_equal(left[1], cross_panels[name][1])
        for name, left in within_panels.items()
    ):
        raise ValueError(f"Within- and cross-library folds disagree on the DE panels for {target}")


def score_model(path, fold, model, screen, panels, input_sha256):
    artifact = PredictionFile(model, TASK, fold, path)
    # Same-target folds have identical test barcodes, so the roster alone
    # cannot catch a prediction file accidentally assigned to the other fold.
    with artifact.open() as archive:
        provenance = json.loads(_scalar(archive, "provenance_json"))
    recorded_fold = provenance.get("dataset_or_fold", provenance.get("dataset"))
    recorded_hash = provenance.get("input_sha256", provenance.get("inputs", {}).get(f"{fold}.h5ad"))
    if (provenance.get("task") != TASK or recorded_fold != fold
            or provenance.get("model", model) != model or recorded_hash != input_sha256):
        raise ValueError(f"Prediction provenance does not match this model or prepared fold: {path}")
    pred = prediction_centroids(artifact, screen)
    return pd.DataFrame({
        "pcc_delta": pcc_delta_pert(pred, screen.truth, screen.control, panels),
        "pcc_delta_pert": pcc_delta_pert(pred, screen.truth, screen.systema_reference, panels),
    })


def paired_comparisons(scores):
    """Use the same finite perturbations in each within/cross comparison."""
    paired = {fold: {model: pd.DataFrame(index=frame.index) for model, frame in by_model.items()}
              for fold, by_model in scores.items()}
    rows = []
    for target, within, cross in PAIRS:
        for model in MODELS:
            row = {"target_library": target, "model": model, "within_fold": within, "cross_fold": cross}
            for metric in METRICS:
                samples = pd.concat({"within": scores[within][model][metric],
                                     "cross": scores[cross][model][metric]}, axis=1).dropna()
                paired[within][model][metric] = samples["within"]
                paired[cross][model][metric] = samples["cross"]
                change, low, high = mean_ci95(samples["cross"] - samples["within"])
                direction = "unavailable"
                if change is not None:
                    direction = "unchanged" if abs(change) <= 1e-12 else ("up" if change > 0 else "down")
                row.update({f"{metric}_{name}": value for name, value in {
                    "n_paired": len(samples), "within_mean": samples["within"].mean(),
                    "cross_mean": samples["cross"].mean(), "cross_minus_within": change,
                    "direction": direction, "ci95_low": low, "ci95_high": high,
                }.items()})
            rows.append(row)
    return paired, pd.DataFrame(rows)


def plot_fold(path, fold, scores, n_eligible):
    """Match the context-specificity visual grammar with tighter model spacing."""
    source, target = fold.split("_to_")
    setting = "Within library" if source == target else "Across libraries"
    ink = "#292638"
    positions = np.arange(len(MODELS)) * .71
    rng = np.random.default_rng(0)
    with mpl.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "pdf.compression": 6}):
        figure = Figure(figsize=(6.05, 2.73), facecolor="white")
        FigureCanvasPdf(figure)
        ax = figure.subplots()
        figure.subplots_adjust(left=.095, right=.982, top=.78, bottom=.15)
        figure.text(.023, .953, f"Adamson  {source} → {target}", color=ink, fontsize=12, weight="bold", va="top")
        figure.text(.98, .944, f"{setting}  ·  {n_eligible} DE-eligible perturbations", ha="right", va="top",
                    color="#514D64", fontsize=7)
        figure.text(.023, .853, "PCC-delta points and boxes     PCC-ΔPert half-density",
                    color="#514D64", fontsize=7.5, va="top")
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set(linewidth=.46, color="#817C91")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E8E5EE", linewidth=.45)
        ax.axhline(0, color="#C7C3D2", linewidth=.55, zorder=0)
        ax.set(xlim=(-.32, positions[-1] + .34), ylim=(-1.04, 1.04), ylabel="Pearson correlation")
        ax.yaxis.label.set(size=8, color=ink)
        ax.set_yticks([-1, -.5, 0, .5, 1])
        ax.set_xticks(positions, MODELS)
        ax.tick_params(axis="x", labelsize=7.2, length=0, pad=5, colors=ink)
        ax.tick_params(axis="y", labelsize=7, length=2.5, width=.45, colors="#514D64")
        for pos, model in zip(positions, MODELS):
            color = MODEL_COLORS[model]
            traditional = scores[model]["pcc_delta"].dropna().to_numpy()
            residual = scores[model]["pcc_delta_pert"].dropna().to_numpy()
            if len(traditional):
                ax.boxplot(traditional, positions=[pos - .089], widths=.105, patch_artist=True,
                           showfliers=False, manage_ticks=False,
                           boxprops={"facecolor": mpl.colors.to_rgba(color, .24), "edgecolor": color, "linewidth": .58},
                           whiskerprops={"color": color, "linewidth": .52},
                           capprops={"color": color, "linewidth": .52},
                           medianprops={"color": ink, "linewidth": .78})
                ax.scatter(pos - .198 + rng.uniform(-.054, .054, len(traditional)), traditional,
                           s=5.4, color=color, alpha=.68, linewidths=0, zorder=3)
            else:
                ax.text(pos - .14, 0, "NA", ha="center", va="bottom", fontsize=6.5, color=ink)
            if len(residual):
                _draw_cloud(ax, residual, pos + .018, color)
            else:
                ax.text(pos + .16, 0, "NA", ha="center", va="bottom", fontsize=6.5, color=ink)
        figure.savefig(path, format="pdf", metadata={"Title": f"Adamson library specificity | {fold}"})


def run(args):
    h5ads = {fold: args.division_root / TASK / f"{fold}.h5ad" for fold in FOLDS}
    labels = {fold: args.de_root / TASK / "adamson" / fold / "summary.json" for fold in FOLDS}
    predictions = {(fold, model): args.prediction_root / model / "result" / TASK / f"{fold}.npz"
                   for fold in FOLDS for model in MODELS}
    missing = [p for p in (*h5ads.values(), *labels.values(), *predictions.values()) if not p.is_file()]
    if missing:
        raise FileNotFoundError("Missing Adamson evaluation inputs:\n" + "\n".join(map(str, missing)))

    screens = {fold: load_screen(path, fold) for fold, path in h5ads.items()}
    panels, methods = zip(*(load_panels(labels[fold], fold, screens[fold]) for fold in FOLDS))
    panels = dict(zip(FOLDS, panels))
    if any(method != methods[0] for method in methods[1:]):
        raise ValueError("Use the same observed DE method and thresholds for all four folds")
    for target, within, cross in PAIRS:
        verify_comparison(screens[within], screens[cross], panels[within], panels[cross], target)
    scores = {}
    for fold in FOLDS:
        input_sha256 = sha256(h5ads[fold])
        scores[fold] = {model: score_model(predictions[fold, model], fold, model, screens[fold],
                                           panels[fold], input_sha256) for model in MODELS}
    paired, table = paired_comparisons(scores)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for fold in FOLDS:
        path = args.output_dir / f"{fold}_specificity.pdf"
        plot_fold(path, fold, paired[fold], len(panels[fold]))
        print(f"Saved {path}")
    comparison_path = args.output_dir / "batch_comparisons.tsv"
    table.to_csv(comparison_path, sep="\t", index=False, na_rep="NA", float_format="%.8g")
    print(f"Saved {comparison_path}")
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--prediction-root", type=Path, default=PREDICTION_ROOT)
    parser.add_argument("--division-root", type=Path, default=DIVISION_ROOT)
    parser.add_argument("--de-root", type=Path, default=DE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
