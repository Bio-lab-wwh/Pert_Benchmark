"""Shared inputs, figure colors, and reporting rules for the perturbation benchmark.

Prediction archives follow the contract in evaluate/evaluation.py. The default
layout is run_baseline/<model>/result/<task>/<dataset>.npz. PDAttn is excluded
from the evaluation roster because it is unpublished. Figure colors are fixed
across tasks and are adapted from the muted palette of the manuscript overview.
Simple reference baselines use neutral gray.

For differential-expression (DE) analyses, eligibility is determined exclusively
from the observed DE calls for the dataset and test fold. A test perturbation
is eligible if at least 10 genes are called differentially expressed on the
prespecified evaluation panel. A dataset is included within a task only if at
least five test perturbations meet this criterion. The same eligible set is
used for every method. The inclusion criteria apply only to DE analyses.

Numerical estimates are unweighted means over test perturbations. For each
dataset and metric, two-sided 95% percentile bootstrap confidence intervals
are calculated from 10,000 resamples of perturbations. Model-versus-baseline
contrasts use the same resampled perturbations for both methods and include
only pairs with defined scores. The contrast is oriented so positive values
favor the model. These intervals describe variation across test perturbations
conditional on the fitted models and benchmark split. They do not estimate
variation across training runs or independent biological replicates. Dependence
among perturbations, such as shared targets in combination screens, can limit
the interpretation of these intervals. An interval containing zero does not
establish equivalence.

Example commands from the repository root::

    python -m evaluate.common --analysis inventory
    python -m evaluate.common --analysis de --output de_eligibility.tsv
    python -m evaluate.common --analysis numeric --output numeric_summary.tsv
    python -m evaluate.common --analysis numeric --baseline perturbation_mean=/path/to/results

An explicitly supplied baseline directory contains <task>/<dataset>.npz.
The default layout also recognizes perturbation_mean, control_mean, and additive
as baseline directory names. Missing intervals and undefined scores are written
as empty TSV fields.
The DE command reports eligibility for downstream DE scoring.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evaluate.evaluation import METRICS, _scalar, _strings, canonical_condition, evaluate_npz


ROOT = Path(__file__).resolve().parent.parent
PREDICTION_ROOT = ROOT / "run_baseline"
DIVISION_ROOT = ROOT / "divide" / "result"
DE_ROOT = ROOT / "evaluate" / "DE_genes"
TASKS = ("unseen_pert", "double_pert", "unseen_cell")

MODEL_COLORS = {
    "biolord": "#976198",     # muted orchid
    "GEARS": "#535DA0",      # indigo
    "LPM": "#6C8350",        # sage green
    "PerturbNet": "#B96578",  # dusty rose
    "PIE": "#745A96",        # violet
    "PRIM": "#AC794C",       # warm ochre
    "scGPT": "#4D7FA6",      # slate blue
    "scouter": "#508C88",    # muted teal
    "State": "#994866",      # mauve
    "TxPert": "#C28379",     # clay pink
}
BASELINE_COLOR = "#777777"
BASELINE_NAMES = ("perturbation_mean", "control_mean", "additive")
MIN_DE_GENES = 10
MIN_DE_PERTURBATIONS = 5
CONFIDENCE_LEVEL = 0.95
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
LOWER_IS_BETTER = frozenset(("MAE", "MSE", "Wasserstein"))


@dataclass(frozen=True)
class PredictionFile:
    """A model or baseline prediction archive for one benchmark context."""

    method: str
    task: str
    dataset: str
    path: Path
    is_baseline: bool = False

    @property
    def color(self):
        return BASELINE_COLOR if self.is_baseline else MODEL_COLORS[self.method]

    @property
    def fold(self):
        return self.dataset if self.task == "unseen_cell" else None

    def open(self):
        """Open the pickle-free archive as a context manager."""
        return np.load(self.path, allow_pickle=False)


def discover_predictions(root=PREDICTION_ROOT, *, tasks=TASKS, baselines=None):
    """Find available archives in the runner layout and optional baseline directories."""
    root = Path(root)
    tasks = tuple(dict.fromkeys(tasks))
    if set(tasks) - set(TASKS):
        raise ValueError(f"Unknown benchmark tasks: {sorted(set(tasks) - set(TASKS))}")
    baseline_roots = {name: root / name / "result" for name in BASELINE_NAMES}
    reserved = {name.casefold() for name in MODEL_COLORS} | {"pdattn"}
    for name, directory in (baselines or {}).items():
        directory = Path(directory)
        if not name.strip() or name.casefold() in reserved:
            raise ValueError(f"Invalid simple baseline name: {name!r}")
        if any(part.casefold() == "pdattn" for part in directory.resolve().parts):
            raise ValueError(f"PDAttn is excluded from evaluation: {directory}")
        if not directory.is_dir():
            raise FileNotFoundError(f"Baseline results directory does not exist: {directory}")
        baseline_roots[name] = directory

    for is_baseline, directories in (
        (False, {name: root / name / "result" for name in MODEL_COLORS}),
        (True, baseline_roots),
    ):
        for method, directory in directories.items():
            for task in tasks:
                for path in sorted((directory / task).glob("*.npz")):
                    if path.is_file() and not path.name.startswith("."):
                        yield PredictionFile(method, task, path.stem, path, is_baseline)


def eligible_de_conditions(summary):
    """Return eligible condition names from an observed DE cache summary."""
    eligible = tuple(sorted(
        canonical_condition(row["condition"]) for row in summary["conditions"]
        if row["n_de_genes"] >= MIN_DE_GENES
    ))
    return eligible if len(eligible) >= MIN_DE_PERTURBATIONS else ()


def load_de_summary(artifact, de_root=DE_ROOT):
    """Read the observed DE summary and verify its context and gene panel against an NPZ."""
    fold = artifact.fold or "default"
    path = Path(de_root) / artifact.task / artifact.dataset / fold / "summary.json"
    with path.open(encoding="utf-8") as stream:
        summary = json.load(stream)
    expected_context = (artifact.task, artifact.dataset, fold)
    if tuple(summary[key] for key in ("task", "dataset", "fold")) != expected_context:
        raise ValueError(f"Observed DE summary identifies a different test context: {path}")

    genes = summary["gene_names"]
    counts = {canonical_condition(row["condition"]): row["n_de_genes"]
              for row in summary["conditions"]}
    if len(counts) != len(summary["conditions"]) or len(set(genes)) != len(genes):
        raise ValueError(f"Duplicate conditions or genes in observed DE summary: {path}")
    if any(type(count) is not int or not 0 <= count <= len(genes) for count in counts.values()):
        raise ValueError(f"Invalid observed DE gene counts: {path}")
    with artifact.open() as archive:
        raw_conditions = archive["condition"]
        n_rows = raw_conditions.size
        conditions = {
            canonical_condition(name) for name in _strings(raw_conditions, n_rows, "condition")
        }
        datasets = _strings(archive["dataset"], n_rows, "dataset", scalar=True)
        cell_lines = _strings(archive["cell_line"], n_rows, "cell_line", scalar=True)
        prediction_genes = _strings(archive["gene_names"], len(genes), "gene_names")
        if (set(datasets) != {artifact.dataset} or set(cell_lines) != {summary["cell_line"]}
                or ("fold" in archive and _scalar(archive, "fold") != artifact.fold)):
            raise ValueError(f"Prediction NPZ identifies a different test context: {artifact.path}")
        if set(prediction_genes) != set(genes) or conditions != set(counts):
            raise ValueError(f"Prediction NPZ and observed DE summary use different genes or test conditions: {artifact.path}")
    return summary


def mean_ci95(values):
    """Return the mean and percentile 95% interval for finite perturbation scores."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Bootstrap input must be a one-dimensional vector of finite scores")
    n = values.size
    if not n:
        return None, None, None
    estimate = float(values.mean())
    if n == 1:
        return estimate, None, None
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = np.empty(BOOTSTRAP_RESAMPLES)
    for start in range(0, BOOTSTRAP_RESAMPLES, 256):
        block = means[start:start + 256]
        indices = rng.integers(n, size=(block.size, n))
        block[:] = values[indices].mean(axis=1)
    tail = (1 - CONFIDENCE_LEVEL) / 2
    low, high = np.quantile(means, (tail, 1 - tail))
    return estimate, float(low), float(high)


def _score_rows(artifact, report, baseline=None, baseline_report=None):
    subjects = {row["condition"]: row for row in report["per_condition"]}
    references = {} if baseline is None else {
        row["condition"]: row for row in baseline_report["per_condition"]
    }
    if baseline is not None:
        same_context = (
            report["cell_line"] == baseline_report["cell_line"]
            and set(report["gene_names"]) == set(baseline_report["gene_names"])
            and subjects.keys() == references.keys()
            and all(
                (row["test_subgroup"], row["batch_weights"])
                == (references[name]["test_subgroup"], references[name]["batch_weights"])
                for name, row in subjects.items()
            )
        )
        if not same_context:
            raise ValueError(f"Model and baseline benchmark inputs differ: {artifact.path} and {baseline.path}")

    for metric in METRICS:
        scores, baseline_scores = [], []
        for name, row in sorted(subjects.items()):
            value = row["metrics"][metric]
            other = references[name]["metrics"][metric] if baseline is not None else None
            if value is None or (baseline is not None and other is None):
                continue
            scores.append(value)
            if baseline is not None:
                baseline_scores.append(other)
        point, low, high = mean_ci95(scores)
        baseline_point, baseline_low, baseline_high = mean_ci95(baseline_scores)
        delta, delta_low, delta_high = None, None, None
        if baseline_scores:
            differences = np.asarray(scores) - np.asarray(baseline_scores)
            if metric in LOWER_IS_BETTER:
                differences = -differences
            delta, delta_low, delta_high = mean_ci95(differences)
        yield {
            **_inventory_row(artifact), "metric": metric, "n_test_perturbations": len(subjects),
            "n_scored_perturbations": len(scores), "mean": point, "ci95_low": low, "ci95_high": high,
            "baseline": baseline.method if baseline is not None else None, "baseline_mean": baseline_point,
            "baseline_ci95_low": baseline_low, "baseline_ci95_high": baseline_high,
            "improvement": delta, "improvement_ci95_low": delta_low, "improvement_ci95_high": delta_high,
        }


def numeric_summary(artifacts, division_root=DIVISION_ROOT):
    """Yield dataset-level estimates and paired contrasts using the existing numerical evaluator."""
    groups = defaultdict(list)
    for artifact in artifacts:
        groups[artifact.task, artifact.dataset].append(artifact)
    for (task, dataset), files in groups.items():
        reference = Path(division_root) / task / f"{dataset}.h5ad"
        reports = {}
        for artifact in files:
            report = evaluate_npz(
                artifact.path, reference_h5ad=reference if reference.is_file() else None,
                fold=artifact.fold, write_report=False,
            )
            if (report["dataset"], report["fold"]) != (dataset, artifact.fold):
                raise ValueError(f"Prediction metadata disagrees with its benchmark path: {artifact.path}")
            reports[artifact] = report
        baselines = [artifact for artifact in files if artifact.is_baseline]
        for artifact, report in reports.items():
            yield from _score_rows(artifact, report)
            if not artifact.is_baseline:
                for baseline in baselines:
                    yield from _score_rows(artifact, report, baseline, reports[baseline])


def _inventory_row(artifact):
    return {
        "method": artifact.method, "task": artifact.task, "dataset": artifact.dataset,
        "fold": artifact.fold, "is_baseline": artifact.is_baseline, "color": artifact.color,
        "source_npz": str(artifact.path.resolve()),
    }


def _de_rows(artifacts, de_root):
    for artifact in artifacts:
        summary = load_de_summary(artifact, de_root)
        eligible = set(eligible_de_conditions(summary))
        n_qualifying = sum(row["n_de_genes"] >= MIN_DE_GENES for row in summary["conditions"])
        for row in summary["conditions"]:
            condition = canonical_condition(row["condition"])
            yield {
                **_inventory_row(artifact), "condition": condition, "n_true_de_genes": row["n_de_genes"],
                "n_qualifying_perturbations": n_qualifying, "dataset_included": bool(eligible),
                "perturbation_included": condition in eligible,
            }


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--analysis", choices=("inventory", "de", "numeric"), default="inventory",
                        help="List prediction archives, report DE eligibility, or summarize numerical scores.")
    parser.add_argument("--prediction-root", type=Path, default=PREDICTION_ROOT)
    parser.add_argument("--division-root", type=Path, default=DIVISION_ROOT)
    parser.add_argument("--de-root", type=Path, default=DE_ROOT)
    parser.add_argument("--task", choices=TASKS, action="append", help="Select a task. Repeat to select multiple tasks.")
    parser.add_argument("--baseline", action="append", default=[], metavar="NAME=DIR",
                        help="Read a simple baseline from DIR/<task>/<dataset>.npz. Repeat for multiple baselines.")
    parser.add_argument("--output", type=Path, help="Write the TSV to this path instead of standard output.")
    args = parser.parse_args()
    baselines = {}
    for value in args.baseline:
        name, separator, directory = value.partition("=")
        name = name.strip()
        if not separator or not name or not directory or name in baselines:
            parser.error(f"Expected a unique baseline NAME=DIR, received {value!r}")
        baselines[name] = directory
    try:
        artifacts = list(discover_predictions(args.prediction_root, tasks=args.task or TASKS, baselines=baselines))
        if not artifacts:
            parser.error(f"No eligible prediction NPZs found under {args.prediction_root}")
        if args.analysis == "de":
            rows = list(_de_rows(artifacts, args.de_root))
        elif args.analysis == "numeric":
            rows = list(numeric_summary(artifacts, args.division_root))
        else:
            rows = [_inventory_row(artifact) for artifact in artifacts]
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))

    stream = sys.stdout if args.output is None else args.output.open("w", encoding="utf-8", newline="")
    try:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    finally:
        if args.output is not None:
            stream.close()


if __name__ == "__main__":
    main()
