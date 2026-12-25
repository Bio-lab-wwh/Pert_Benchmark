"""Compare full-panel and UPR-program PDS on Adamson's unseen targets.

The UPR panel is the union of the IRE1α-up, PERK-up and ATF6-up groups
annotated in the independent epistasis experiment in Adamson et al. Fig. 3F,
intersected with the prepared expression panel. Symbols use current HGNC names.
Both scores use the Arc 2025 L1 PDS and midranks implemented in
perturbation_specificity.py. Each prediction is ranked against the same
complete set of observed held-out perturbation centroids in both calculations.
No test conditions are filtered by their differential-expression strength.

Run: python -m evaluate.Adamson_upr_pds
The default output is output/pdf/adamson_upr_pds/adamson_upr_pds.pdf.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib as mpl
from matplotlib.backends.backend_pdf import FigureCanvasPdf
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluate.common import DIVISION_ROOT, PREDICTION_ROOT, ROOT, PredictionFile
from evaluate.perturbation_specificity import load_screen, pds, prediction_centroids
from evaluate.quantitative_fidelity import MODELS, TASK


DATASET = "adamson"
OUTPUT = ROOT / "output" / "pdf" / "adamson_upr_pds" / "adamson_upr_pds.pdf"
# Ordered blocks from Fig. 3F. Former aliases include VIMP (SELENOS),
# C19orf10 (MYDGF), C6orf48 (SNHG32), GARS (GARS1), WARS (WARS1), and SELK (SELENOK).
UPR_PROGRAMS = {
    "IRE1α-up": (
        "DERL2 SLC35B1 DNAJB9 TMED2 SERP1 SELENOS ERLEC1 ARMCX3 TIMM17A SEC61A1 "
        "SEC61B PPIB TMED9 MYDGF SSR2 NANS OSTC SSR3 SSR1 MTDH"
    ).split(),
    "PERK-up": (
        "DDIT3 TRIB3 DDIT4 SNHG8 ZFAS1 SNHG32 PSPH XBP1 CTH MTHFD2 EIF4EBP1 EIF1 "
        "CEBPG SOCS2 SESN2 CEBPB YDJC OXLD1 CCPG1 BEX2 IDH1 LMO4 MAP3K8 HAX1 "
        "HOXB9 FAM89A ST6GALNAC1 PCK2 GARS1 MAP1B RGS16 TSC22D3 WARS1 PHGDH "
        "PSAT1 ATF4 PIM1 SLC3A2 EIF1B PPP1R15A CCNB1IP1 BTG1 EPB41L4A-AS1"
    ).split(),
    "ATF6-up": "DNAJB11 MANF HSP90B1 DNAJC3 SELENOK CDK2AP2 CRELD2 PDIA6 PDIA4 CALR TMEM50B HYOU1".split(),
}
UP = "#BA322F"
DOWN = "#237253"
INK = "#252D43"
LIGHT = "#9FBBDB"
DARK = "#244979"


def upr_columns(panel):
    """Keep a single shared UPR gene subset for every query and candidate."""
    coverage = {name: int(panel.isin(genes).sum()) for name, genes in UPR_PROGRAMS.items()}
    missing = [name for name, count in coverage.items() if not count]
    if missing:
        raise ValueError(f"No genes from these UPR programs occur in the expression panel: {missing}")
    candidates = set().union(*UPR_PROGRAMS.values())
    return np.flatnonzero(panel.isin(candidates)), coverage


def compare_pds(pred, screen, columns):
    """Only the genes used for L1 distance change between these paired scores."""
    return pd.DataFrame({
        "full_pds": pds(pred, screen.truth, screen.control),
        "upr_pds": pds(pred[:, columns], screen.truth[:, columns], screen.control[columns]),
    }, index=screen.conditions)


def summarize(scores):
    rows = []
    for model in MODELS:
        frame = scores[model]
        change = frame["upr_pds"] - frame["full_pds"]
        tied = np.isclose(change.to_numpy(), 0.0, rtol=0, atol=1e-12)
        up = int(((change > 0) & ~tied).sum())
        down = int(((change < 0) & ~tied).sum())
        n = len(change)
        rows.append({"model": model, "n_pairs": n, "up": up, "down": down, "unchanged": int(tied.sum()),
                     "mean_full": frame["full_pds"].mean(), "mean_upr": frame["upr_pds"].mean()})
    return pd.DataFrame(rows).set_index("model")


def plot_comparison(path, scores, summary, n_full_genes, n_upr_genes, *, preview=False):
    """Draw paired marks and annotations as editable PDF text and vector paths."""
    n = int(summary["n_pairs"].iloc[0])
    jitter = np.random.default_rng(0).uniform(-.075, .075, size=n)
    positions = np.arange(len(MODELS))
    with mpl.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "pdf.compression": 6}):
        figure = Figure(figsize=(7.05, 3.0), facecolor="white")
        FigureCanvasPdf(figure)
        ax = figure.subplots()
        figure.subplots_adjust(left=.075, right=.984, top=.705, bottom=.163)
        figure.text(.024, .962, "Adamson  |  Full-panel and UPR PDS", color=INK,
                    fontsize=12.2, weight="bold", va="top")
        note = "LAYOUT PREVIEW · ILLUSTRATIVE DATA" if preview else f"{n} paired held-out perturbations"
        figure.text(.98, .953, note, color=UP if preview else "#526077", fontsize=7.1,
                    weight="bold" if preview else "normal", ha="right", va="top")
        figure.text(.024, .874, "●", color=LIGHT, fontsize=8, va="top")
        figure.text(.047, .874, f"Full panel ({n_full_genes:,} genes)", color=INK, fontsize=8, va="top")
        figure.text(.280, .874, "●", color=DARK, fontsize=8, va="top")
        figure.text(.303, .874, f"UPR panel ({n_upr_genes:,} genes)", color=INK, fontsize=8, va="top")
        figure.text(.98, .874, "Direction of change with UPR", color="#526077",
                    fontsize=7.2, ha="right", va="top")

        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set(linewidth=.55, color="#788398")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#E1E7EF", linewidth=.55)
        ax.set(xlim=(-.43, positions[-1] + .43), ylim=(-.025, 1.025), ylabel="PDS")
        ax.yaxis.label.set(size=8.5, color=INK)
        ax.set_yticks([0, .25, .5, .75, 1], ["0", "0.25", "0.5", "0.75", "1"])
        ax.set_xticks(positions, MODELS)
        ax.tick_params(axis="x", labelsize=7.6, length=0, pad=6, colors=INK)
        ax.tick_params(axis="y", labelsize=7, length=2.6, width=.5, colors="#526077")

        for center, model in zip(positions, MODELS):
            frame = scores[model]
            left, right = center - .18 + jitter, center + .18 + jitter
            full, upr = frame["full_pds"].to_numpy(), frame["upr_pds"].to_numpy()
            segments = np.stack([np.column_stack([left, full]), np.column_stack([right, upr])], axis=1)
            ax.add_collection(LineCollection(segments, colors="#96A5BA", linewidths=.47, alpha=.44, zorder=2))
            ax.scatter(left, full, s=11.5, color=LIGHT, edgecolors="white", linewidths=.2, alpha=.87, zorder=3)
            ax.scatter(right, upr, s=11.5, color=DARK, edgecolors="white", linewidths=.2, alpha=.88, zorder=3)
            row = summary.loc[model]
            for height, arrow, key, color in ((1.15, "↑", "up", UP),
                                               (1.08, "↓", "down", DOWN),
                                               (1.01, "=", "unchanged", "#526077")):
                ax.text(center, height, f"{arrow} {row[key] / n:.0%}",
                        transform=ax.get_xaxis_transform(), color=color, fontsize=7.2,
                        ha="center", va="bottom", clip_on=False)
        figure.savefig(path, format="pdf", metadata={"Title": note if preview else "Adamson UPR panel PDS"})


def run(args):
    reference = args.reference_h5ad
    if reference is None:
        standard = DIVISION_ROOT / TASK / f"{DATASET}.h5ad"
        reference = standard if standard.is_file() else DIVISION_ROOT / f"{DATASET}.h5ad"
    files = {model: args.prediction_root / model / "result" / TASK / f"{DATASET}.npz" for model in MODELS}
    missing = [path for path in (reference, *files.values()) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing Adamson inputs:\n" + "\n".join(map(str, missing)))

    screen = load_screen(reference, DATASET)
    if len(screen.conditions) < 2:
        raise ValueError("PDS requires at least two held-out perturbations in its candidate pool")
    columns, coverage = upr_columns(screen.panel)
    scores = {}
    for model, path in files.items():
        artifact = PredictionFile(model, TASK, DATASET, path)
        pred = prediction_centroids(artifact, screen)
        scores[model] = compare_pds(pred, screen, columns)
    summary = summarize(scores)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plot_comparison(args.output, scores, summary, len(screen.panel), len(columns))
    print("UPR gene coverage: " + ", ".join(f"{name} {count}/{len(UPR_PROGRAMS[name])}"
                                           for name, count in coverage.items()))
    print(summary.to_string(float_format=lambda value: f"{value:.4f}"))
    print(f"Saved {args.output}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--prediction-root", type=Path, default=PREDICTION_ROOT)
    parser.add_argument("--reference-h5ad", type=Path,
                        help="Adamson H5AD for the unseen-perturbation split")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="Destination vector PDF")
    args = parser.parse_args()
    if args.output.suffix.lower() != ".pdf":
        parser.error("--output must end in .pdf")
    try:
        run(args)
    except FileNotFoundError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
