"""Rank held-out Adamson targets for IRE1α induction and compare model ranks.

Use the requested signed mean of predicted expression minus observed non-
targeting controls over the measured Fig. 3F IRE1α-up genes. This adapts
Adamson's gene-list approach. Fig. 5D's primary score used a trained random
forest; the signed mean here follows the supplied formula without truncation.
Each candidate uses the same gene list and control centroid. SEC61B remains
a candidate, and its transcript is omitted from the score so direct repression
does not contribute to estimated IRE1α activation. The screen uses saved test
predictions only and never fits a model.

Lower errors, higher PCC/Spearman/PDS, and a lower SEC61B candidate rank are better.
Exact ties use competition ranks (1, 2, 2, 4). The rank matrix reports Kendall
tau-b and exact rank agreement with the screening column when available.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib as mpl
from matplotlib.backends.backend_pdf import FigureCanvasPdf
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluate.Adamson_upr_pds import DATASET, UPR_PROGRAMS
from evaluate.common import DIVISION_ROOT, PREDICTION_ROOT, ROOT, PredictionFile
from evaluate.perturbation_specificity import load_screen, prediction_centroids
from evaluate.quantitative_fidelity import METRICS as NUMERIC, MODELS, TASK
from run_baseline.LPM.backend import require_genept_prediction


MODEL_LABELS = {"LPM": "LPM + GenePT"}
TARGET = "SEC61B"
APPLICATION = "SEC61B screen"
SPECIFICITY = ("PCC-ΔPert", "PDS")
LOWER_IS_BETTER = {"MAE", "MSE", "RMSE", "Wasserstein", APPLICATION}
OUTPUT_DIR = ROOT / "output" / "pdf" / "adamson_ire1_screen"
NUMERIC_TSV = ROOT / "output/pdf/quantitative_fidelity/supplementary_quantitative_fidelity.tsv"
SPECIFICITY_TSV = ROOT / "output/pdf/perturbation_specificity/supplementary_perturbation_specificity.tsv"
INK = "#232D3B"
MUTED = "#566476"
ACCENT = "#16796C"
TRACK = "#DCE3E9"
RANK_COLORS = ListedColormap(["#1F5279", "#4378A1", "#72A0C0", "#96B9D0",
                             "#B8CEE0", "#CFDEEB", "#E1EAF2", "#EEF3F7"])
PDF_STYLE = {"font.family": "DejaVu Sans", "pdf.fonttype": 42, "pdf.compression": 6}


def read_means(path, metrics):
    frame = pd.read_csv(path, sep="\t")
    selected = frame.loc[frame["dataset"].str.casefold().eq(DATASET)
                         & frame["model"].isin(MODELS) & frame["metric"].isin(metrics)]
    means = selected.pivot(index="model", columns="metric", values="model_mean").reindex(
        index=MODELS, columns=metrics,
    )
    if not np.isfinite(means.to_numpy(dtype=float)).all():
        raise ValueError(f"Expected a finite Adamson mean for every requested model and metric: {path}")
    return means


def candidate_screen(pred, control, columns, conditions):
    score = pd.Series((pred[:, columns] - control[columns]).mean(axis=1), index=conditions)
    return pd.DataFrame({"score": score, "rank": score.rank(method="min", ascending=False).astype(int)})


def model_ranks(means):
    return pd.DataFrame({
        metric: means[metric].rank(method="min", ascending=metric in LOWER_IS_BETTER)
        for metric in means
    })


def rank_agreement(ranks):
    target = ranks[APPLICATION]
    if target.isna().any():
        return {}, []
    tau = {}
    exact = []
    for metric in (*NUMERIC, *SPECIFICITY):
        tau[metric] = float(kendalltau(ranks[metric], target, variant="b").statistic)
        if ranks[metric].equals(target):
            exact.append(metric)
    return tau, exact


def plot_screen(path, candidate_rank, observed_rank, n_candidates, n_genes):
    with mpl.rc_context(PDF_STYLE):
        figure = Figure(figsize=(7.1, 3.72), facecolor="white")
        FigureCanvasPdf(figure)
        figure.text(.04, .951, "SEC61B in the IRE1α screen", fontsize=15, color=INK, weight="bold", va="top")
        figure.text(.04, .856, f"{n_candidates} held-out targets  ·  {n_genes} IRE1α-up genes  ·  Higher activation ranks first",
                    fontsize=8.2, color=MUTED, va="top")
        if candidate_rank.isna().any():
            figure.text(.965, .932, "MODEL PREDICTIONS PENDING", color=MUTED, fontsize=7.5, ha="right", va="top")
        ax = figure.subplots()
        figure.subplots_adjust(left=.04, right=.964, bottom=.165, top=.767)
        ax.set(xlim=(-.245, 1.241), ylim=(-.65, len(candidate_rank) - .40))
        ax.set_axis_off()
        truth_pos = (observed_rank - 1) / (n_candidates - 1)
        ax.vlines(truth_pos, -.42, len(candidate_rank) - .58, color=ACCENT, linewidth=.9,
                  linestyles=(0, (2.6, 2.4)), alpha=.68, zorder=1)
        for row, (model, rank) in enumerate(candidate_rank.items()):
            y = len(candidate_rank) - row - 1
            ax.plot([0, 1], [y, y], color=TRACK, solid_capstyle="round", linewidth=3.4, zorder=0)
            ax.text(-.227, y, MODEL_LABELS.get(model, model), color=INK, fontsize=9.4, va="center")
            label = "Pending" if pd.isna(rank) else f"Rank {int(rank)} / {n_candidates}"
            ax.text(1.22, y, label, color=MUTED, fontsize=8.3, va="center", ha="right")
            if pd.notna(rank):
                position = (rank - 1) / (n_candidates - 1)
                ax.scatter(position, y, s=45, color=ACCENT, edgecolor="white", linewidth=.7, zorder=2)
        ax.text(0, -.59, "1  Best", color=MUTED, fontsize=7.6, va="top")
        ax.text(1, -.59, str(n_candidates), color=MUTED, fontsize=7.6, va="top", ha="right")
        figure.text(.04, .059, f"Dashed line: observed SEC61B rank {observed_rank} / {n_candidates}",
                    fontsize=7.8, color=ACCENT, va="bottom")
        figure.savefig(path, format="pdf", metadata={"Title": "Adamson SEC61B IRE1α screening"})


def plot_rankings(path, ranks, tau, exact):
    pending = ranks[APPLICATION].isna().any()
    if not pending:
        ranks = ranks.sort_values(APPLICATION, kind="stable")
    n_models = len(ranks)
    agreement_y = n_models + .59
    names = ["MAE", "MSE", "RMSE", "PCC-\ndelta", "Spearman-\ndelta", "Wasserstein",
             "PCC-ΔPert", "PDS", "SEC61B"]
    groups = ((0, 6, "Quantitative fidelity", "#E4EDF5"), (6, 8, "Perturbation specificity", "#E8E6F3"),
              (8, 9, "Application", "#DDEFEA"))
    with mpl.rc_context(PDF_STYLE):
        figure = Figure(figsize=(8.72, 4.07), facecolor="white")
        FigureCanvasPdf(figure)
        figure.text(.033, .956, "Adamson model rankings", color=INK, fontsize=15, weight="bold", va="top")
        figure.text(.033, .866, "Rank 1 is best  ·  Exact ties share a rank", color=MUTED, fontsize=8.5, va="top")
        if pending:
            figure.text(.97, .928, "SCREENING COLUMN PENDING", color=MUTED, fontsize=7.8, ha="right", va="top")
        ax = figure.subplots()
        figure.subplots_adjust(left=.035, right=.972, bottom=.145, top=.788)
        ax.set(xlim=(-1.55, 9.025), ylim=(n_models + 1.05, -1.88))
        ax.set_axis_off()
        for start, stop, label, color in groups:
            ax.add_patch(Rectangle((start+.045, -1.77), stop-start-.09, .65, facecolor=color, linewidth=0))
            ax.text((start+stop)/2, -1.445, label, color=INK,
                    fontsize=8.45 if stop-start > 2 else 7.35, weight="bold", ha="center", va="center")
        for x, label in enumerate(names):
            ax.text(x+.5, -.53, label, color=INK, fontsize=8, ha="center", va="center", linespacing=1.0)
        for y, (model, row) in enumerate(ranks.iterrows()):
            ax.text(-.12, y+.5, MODEL_LABELS.get(model, model), ha="right", va="center", color=INK, fontsize=9)
            for x, value in enumerate(row):
                valid = pd.notna(value)
                rank = int(value) if valid else None
                color = RANK_COLORS(rank-1) if valid else "#F1F3F6"
                text_color = "white" if valid and rank <= 2 else INK if valid else MUTED
                ax.add_patch(Rectangle((x+.045, y+.05), .91, .90, facecolor=color, linewidth=0))
                ax.text(x+.5, y+.5, str(rank) if valid else "—", color=text_color,
                        ha="center", va="center", fontsize=9.2, weight="bold" if rank == 1 else "normal")
        ax.hlines(n_models + .12, 0, 9, color=TRACK, linewidth=.75)
        ax.text(-.12, agreement_y, "τ-b vs screen", ha="right", va="center", color=MUTED, fontsize=8)
        for x, metric in enumerate((*NUMERIC, *SPECIFICITY)):
            assoc = tau.get(metric, np.nan)
            ax.text(x+.5, agreement_y, f"{assoc:+.2f}" if np.isfinite(assoc) else "—",
                    color=ACCENT if metric in exact else MUTED, fontsize=7.8, va="center", ha="center")
        ax.text(8.5, agreement_y, "—", color=MUTED, fontsize=7.8, va="center", ha="center")
        note = "Exact agreements with screening: " + (", ".join(exact) if exact else "none")
        if pending:
            note = "Numerical and specificity ranks use the existing Adamson summaries. Screening requires model NPZs."
        figure.text(.045, .053, note, fontsize=7.5, color=MUTED, va="bottom")
        figure.savefig(path, format="pdf", metadata={"Title": "Adamson model rank comparison"})


def run(args):
    reference = args.reference_h5ad
    if reference is None:
        standard = DIVISION_ROOT / TASK / f"{DATASET}.h5ad"
        reference = standard if standard.is_file() else DIVISION_ROOT / f"{DATASET}.h5ad"
    files = {model: args.prediction_root / model / "result" / TASK / f"{DATASET}.npz" for model in MODELS}
    inputs = [reference, args.numeric_tsv, args.specificity_tsv]
    if not args.layout_only:
        inputs.extend(files.values())
    missing = [path for path in inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing Adamson inputs:\n" + "\n".join(map(str, missing)))
    if not args.layout_only:
        require_genept_prediction(files["LPM"])

    screen = load_screen(reference, DATASET)
    if TARGET not in screen.conditions or len(screen.conditions) < 2:
        raise ValueError("The Adamson test split must include SEC61B and other candidates")
    genes = set(UPR_PROGRAMS["IRE1α-up"]) - {TARGET}
    if args.exclude_candidate_genes:
        # Use one common gene set and remove all direct candidate genes uniformly.
        genes.difference_update(screen.conditions)
    columns = np.flatnonzero(screen.panel.isin(genes))
    if not len(columns):
        raise ValueError("The prepared Adamson panel contains no eligible Fig. 3F IRE1α-up genes after exclusions")
    observed = candidate_screen(screen.truth, screen.control, columns, screen.conditions)
    observed_rank = int(observed.loc[TARGET, "rank"])

    means = pd.concat([read_means(args.numeric_tsv, NUMERIC), read_means(args.specificity_tsv, SPECIFICITY)], axis=1)
    screening_ranks = pd.Series(np.nan, index=MODELS, dtype=float)
    if not args.layout_only:
        for model, path in files.items():
            artifact = PredictionFile(model, TASK, DATASET, path)
            pred = prediction_centroids(artifact, screen)
            candidates = candidate_screen(pred, screen.control, columns, screen.conditions)
            screening_ranks.loc[model] = candidates.loc[TARGET, "rank"]
            print(f"{MODEL_LABELS.get(model, model)}: {TARGET} rank {int(screening_ranks.loc[model])}/{len(candidates)} "
                  f"(score {candidates.loc[TARGET, 'score']:.6g})")
    means[APPLICATION] = screening_ranks
    ranks = model_ranks(means)
    tau, exact = rank_agreement(ranks)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_without_candidate_genes" if args.exclude_candidate_genes else "_without_sec61b"
    if args.layout_only:
        suffix += "_layout"
    plot_screen(args.output_dir / f"adamson_ire1_screen{suffix}.pdf", screening_ranks,
                observed_rank, len(screen.conditions), len(columns))
    plot_rankings(args.output_dir / f"adamson_model_rankings{suffix}.pdf", ranks, tau, exact)
    print(f"Observed {TARGET}: rank {observed_rank}/{len(screen.conditions)}; "
          f"genes: {', '.join(screen.panel[columns])}")
    print(ranks.rename(index=MODEL_LABELS).to_string())
    if tau:
        print("Kendall tau-b vs screening: " + ", ".join(f"{key}={value:+.3f}" for key, value in tau.items()))
    print(f"Saved the two figures to {args.output_dir}")
    return ranks, screening_ranks, observed_rank


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--prediction-root", type=Path, default=PREDICTION_ROOT)
    parser.add_argument("--reference-h5ad", type=Path)
    parser.add_argument("--numeric-tsv", type=Path, default=NUMERIC_TSV)
    parser.add_argument("--specificity-tsv", type=Path, default=SPECIFICITY_TSV)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--layout-only", action="store_true",
                        help="Use real observed and aggregate results, leaving model screening ranks pending")
    parser.add_argument("--exclude-candidate-genes", action="store_true",
                        help="Also omit other candidate genes from the shared IRE1α panel")
    args = parser.parse_args()
    try:
        run(args)
    except FileNotFoundError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
