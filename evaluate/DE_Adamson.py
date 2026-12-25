"""Cache observed, target-library DE for the four Adamson batch folds.

Compare every test perturbation with all non-targeting controls from its own
target library. A_to_A and B_to_A use A; B_to_B and A_to_B use B. The paired
folds must have identical measured test and reference cells and expression.
Membership uses q < 0.05 by default after one BH correction over the complete
prepared panel. Significant genes are ordered by absolute log2 fold change.
Use --min-abs-log2fc to also require a minimum effect size. These cell-level
labels describe the measured response within a library.

Run: python -m evaluate.DE_Adamson
Output: evaluate/DE_genes/adamson_batch/adamson/<fold>/summary.json and the
standard per-condition NPZ and TSV caches. The task index is under adamson_batch.
"""
from __future__ import annotations

if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contextlib import ExitStack

import numpy as np
import pandas as pd

from evaluate.DE_genes import (VERSION, ExpressionFile, context_specs, de_parser,
                               json_write, log, process_context, validate_args)
from run_baseline.adamson_batch import FOLDS, TASK, validate_fold


def verify_shared_truth(left, right, target, args):
    """Check each same-target pair before computing any DE result."""
    def observed_rows(data):
        obs = data.obs
        return np.flatnonzero((obs.batch.eq(target) & (obs.is_control | obs.split.eq("test"))).to_numpy())

    left_rows, right_rows = observed_rows(left), observed_rows(right)
    fields = ["condition", "is_control", "batch", "dataset", "cell_line"]
    left_obs = left.obs.iloc[left_rows][fields].astype(str)
    right_obs = right.obs.iloc[right_rows][fields].astype(str)
    if not left_obs.equals(right_obs):
        raise ValueError(f"Adamson target {target}: folds disagree on test or reference cell IDs or labels")
    columns = np.arange(len(left.var))
    for start in range(0, len(left_rows), args.chunk_rows):
        block = slice(start, start + args.chunk_rows)
        a = left.dense(left_rows[block], columns, args.chunk_rows)
        b = right.dense(right_rows[block], columns, args.chunk_rows)
        if not np.array_equal(a, b):
            raise ValueError(f"Adamson target {target}: folds disagree on measured test or reference expression")


def run(args):
    validate_args(args)
    if not np.isfinite(args.min_abs_log2fc) or args.min_abs_log2fc < 0:
        raise ValueError("Minimum absolute log2 fold change must be finite and nonnegative")
    records = []
    with ExitStack() as stack:
        files = {}
        panel = None
        for fold in FOLDS:
            data = ExpressionFile(args.division_root / TASK / f"{fold}.h5ad")
            stack.callback(data.close)
            validate_fold(data.obs, fold)
            source, target = fold.split("_to_")
            benchmark = data.uns.get("benchmark", {})
            if (benchmark.get("task") != "unseen_perturbation_by_library"
                    or benchmark.get("source_batch") != source or benchmark.get("target_batch") != target):
                raise ValueError(f"Adamson fold name and benchmark metadata disagree: {data.path}")
            _, _, genes = context_specs(data, TASK)[0]
            if not genes or genes != list(data.var.index) or (panel is not None and genes != panel):
                raise ValueError("All Adamson folds must use the same ordered gene panel")
            panel = genes
            files[fold] = data

        verify_shared_truth(files["A_to_A"], files["B_to_A"], "A", args)
        verify_shared_truth(files["B_to_B"], files["A_to_B"], "B", args)
        for fold, data in files.items():
            target = fold.split("_to_")[1]
            record = process_context(data, TASK, fold, "split", panel, args, control_batch=target,
                                     min_abs_log2fc=args.min_abs_log2fc)
            records.append({**record, "target_batch": target})

    folder = args.output_root / TASK
    pd.DataFrame(records).to_csv(folder / "coverage.tsv", sep="\t", index=False)
    json_write(folder / "index.json", {"version": VERSION, "contexts": records})
    log(f"[Completion] Cached Adamson DE for {len(records)} folds in {folder}")
    return records


def main():
    parser = de_parser("Screen observed DE in each Adamson library fold against its own controls.")
    parser.add_argument("--min-abs-log2fc", type=float, default=0.0,
                        help="Require |log2 fold change| at least this large after full-panel BH (default: 0).")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
