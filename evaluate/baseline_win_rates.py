"""Plot metric-level win rates against Perturbed Mean from the two supplementary TSVs.

Each model–dataset pair contributes at most once per metric. Both input
tables store paired contrasts oriented so that negative values favor the
model. A confidence-interval win requires the upper bound of the paired
95% interval to be strictly below zero. A point-estimate win requires the
mean paired contrast to be strictly below zero. Exact zero is counted as a
non-win. A missing interval or point estimate is excluded from the
corresponding denominator. These percentages summarize available benchmark
comparisons and can use different method or dataset rosters across metrics.

Run from the repository root with Matplotlib installed. Matplotlib 3.9.4
can be used in a Python 3.9 environment::

    python -m evaluate.baseline_win_rates
    python -m evaluate.baseline_win_rates --quantitative-tsv path/to/quantitative.tsv --specificity-tsv path/to/specificity.tsv
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
import math
from pathlib import Path


PDF_ROOT = Path(__file__).resolve().parent.parent / "output" / "pdf"
QUANTITATIVE_TSV = PDF_ROOT / "quantitative_fidelity" / "supplementary_quantitative_fidelity.tsv"
SPECIFICITY_TSV = PDF_ROOT / "perturbation_specificity" / "supplementary_perturbation_specificity.tsv"
OUTPUT_DIR = PDF_ROOT / "baseline_win_rates"

QUANTITATIVE = ("MAE", "MSE", "RMSE", "PCC-delta", "Spearman-delta", "Wasserstein")
SPECIFICITY = ("PCC-ΔPert", "PDS")
GROUPS = (
    ("Quantitative fidelity", QUANTITATIVE, "#859BBD"),
    ("Perturbation specificity", SPECIFICITY, "#539A80"),
)
REQUIRED_FIELDS = {"model", "dataset", "metric", "n_paired", "difference", "ci95_low", "ci95_high"}


@dataclass
class Tally:
    """Model–dataset win counts and defined-comparison counts for one metric."""

    ci_wins: int = 0
    ci_total: int = 0
    point_wins: int = 0
    point_total: int = 0


def _number(value):
    value = value.strip()
    if not value or value.casefold() in {"na", "nan"}:
        return None
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"Expected a finite estimate, received {value!r}")
    return result


def read_win_rates(path, metrics):
    """Tally strict wins in the expected metrics while rejecting duplicated comparisons."""
    tallies = {metric: Tally() for metric in metrics}
    seen = set()
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        missing = REQUIRED_FIELDS - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path}: missing TSV columns {', '.join(sorted(missing))}")
        for row in reader:
            try:
                metric = row["metric"].strip()
                if metric not in tallies:
                    continue
                key = (metric, row["dataset"].strip(), row["model"].strip())
                if not all(key) or key in seen:
                    raise ValueError(f"missing identifier or duplicate comparison {key}")
                seen.add(key)
                n_paired = int(row["n_paired"])
                if n_paired < 0:
                    raise ValueError("n_paired must be nonnegative")
                difference = _number(row["difference"])
                lo, hi = _number(row["ci95_low"]), _number(row["ci95_high"])
                tally = tallies[metric]
                if n_paired and difference is not None:
                    tally.point_total += 1
                    tally.point_wins += int(difference < 0)
                if n_paired >= 2 and lo is not None and hi is not None:
                    if lo > hi:
                        raise ValueError("lower confidence bound exceeds upper confidence bound")
                    tally.ci_total += 1
                    tally.ci_wins += int(hi < 0)
            except (AttributeError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{reader.line_num}: {error}") from error
    if not seen:
        raise ValueError(f"{path}: no rows for the requested metrics")
    return tallies


def _percentage(wins, total):
    if not total:
        return "NA"
    percent = (Decimal(100 * wins) / total).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
    return f"{percent}%"


def plot_win_rates(path, tallies, *, confidence_interval):
    """Draw an editable vector PDF with common 0–100% rails and explicit counts."""
    from matplotlib import rc_context
    from matplotlib.backends.backend_pdf import FigureCanvasPdf
    from matplotlib.figure import Figure
    from matplotlib.patches import FancyBboxPatch

    width, height = 465, 323
    title = "Entire 95% CI favors the model" if confidence_interval else "Paired mean favors the model"
    subject = "Share of model–dataset comparisons outperforming Perturbed Mean"
    threshold = ("Wins have a paired 95% upper confidence bound below zero." if confidence_interval
                 else "Wins have a mean paired contrast below zero.")
    ink, secondary, track = "#242A35", "#535D6C", "#E9ECF0"

    with rc_context({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "pdf.use14corefonts": False,
        "text.usetex": False,
    }):
        figure = Figure(figsize=(width / 72, height / 72), facecolor="white")
        canvas = FigureCanvasPdf(figure)
        ax = figure.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(0, height))
        ax.set_axis_off()

        def text(x, y, label, size, *, color=ink, bold=False, align="left"):
            ax.text(x, y, label, fontsize=size, color=color, fontweight="bold" if bold else "normal",
                    ha=align, va="baseline")

        def rounded_rect(x, y, w, h, radius, color):
            ax.add_patch(FancyBboxPatch(
                (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                facecolor=color, linewidth=0,
            ))

        text(16, 298, title, 15, bold=True)
        text(16, 282, subject, 9, color=secondary)
        bar_x, bar_width = 121, 239
        percent_x, count_x = 411, 450
        text(percent_x, 258, "Win rate", 7.5, color=secondary, align="right")
        text(count_x, 258, "Wins/n", 7.5, color=secondary, align="right")

        y = 257
        for group, metrics, color in GROUPS:
            rounded_rect(16, y + .4, 7, 7, 1.5, color)
            text(28, y, group.upper(), 8.5, bold=True)
            y -= 18
            for metric in metrics:
                tally = tallies[metric]
                if confidence_interval:
                    wins, total = tally.ci_wins, tally.ci_total
                else:
                    wins, total = tally.point_wins, tally.point_total
                text(16, y - 2.8, metric, 9.5)
                rounded_rect(bar_x, y - 5.3, bar_width, 10.6, 3, track)
                if wins and total:
                    fill_width = bar_width * wins / total
                    rounded_rect(bar_x, y - 5.3, fill_width, 10.6, min(3, fill_width / 2), color)
                text(percent_x, y - 2.8, _percentage(wins, total), 9.5, bold=True, align="right")
                text(count_x, y - 2.8, f"{wins}/{total}", 8, color=secondary, align="right")
                y -= 21
            y -= 5

        ax.plot([16, 450], [41, 41], color=track, linewidth=.55)
        text(16, 26, threshold, 8, color=secondary)
        text(16, 14, "Each bar uses its own valid comparisons. Ties count as non-wins.", 8, color=secondary)
        canvas.print_pdf(path, metadata={"Title": title, "Subject": subject})


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--quantitative-tsv", type=Path, default=QUANTITATIVE_TSV)
    parser.add_argument("--specificity-tsv", type=Path, default=SPECIFICITY_TSV)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    try:
        tallies = read_win_rates(args.quantitative_tsv, QUANTITATIVE)
        tallies.update(read_win_rates(args.specificity_tsv, SPECIFICITY))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for filename, confidence_interval in (
        ("baseline_win_rates_95ci.pdf", True),
        ("baseline_win_rates_point_estimate.pdf", False),
    ):
        path = args.output_dir / filename
        try:
            plot_win_rates(path, tallies, confidence_interval=confidence_interval)
        except ImportError as error:
            parser.exit(1, f"Could not load the Matplotlib PDF backend: {error}\n"
                           'For Python 3.9, install with: python -m pip install "matplotlib==3.9.4"\n')
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
