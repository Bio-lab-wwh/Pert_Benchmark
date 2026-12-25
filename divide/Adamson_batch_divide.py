"""Prepare four Adamson library folds for unseen single-gene perturbations.

Raw libraries 5 and 10 are reported as A and B. Both have non-targeting
controls, and 49 target genes had at least 50 annotated cells in each library
before expression quality control and prior-coverage filtering. The eligible
intersection is recomputed from the prepared counts.

All folds use the same seed-0 condition split as Unseen_pert.py. Training and
validation perturbations come from the source library. Test perturbations
come from the target library. For a fixed target library, the within-library
and cross-library folds use exactly the same test cells. Training and
validation cell counts are matched per condition between A and B. Source
controls are training controls. In a cross-library fold, target controls
are test references, identified by is_control, and excluded from training.

The shared gene panel uses controls from the other Adamson libraries for HVG
selection and includes every eligible target. By default the raw input is
data/dataset/unseen_pert/Adamson. Run from the project root with
python -m divide.Adamson_batch_divide. Results and standard sidecars go to
divide/result/adamson_batch/{A_to_A,B_to_B,A_to_B,B_to_A}.*.
"""
from __future__ import annotations

if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import json
from pathlib import Path
import tempfile

import numpy as np

from divide._common import (SEED, annotate_conditions, condition_split, initialize,
                            load_and_normalize, log, normalize_panel, panel_for,
                            parser, strings, subset_rows_owned, target_union,
                            write_artifact)


LIBRARIES = {"A": "5", "B": "10"}
FOLDS = (("A", "A"), ("B", "B"), ("A", "B"), ("B", "A"))
MIN_CELLS = 50


def common_conditions(obs):
    counts = obs.loc[~obs.is_control].groupby(["condition", "batch"], observed=True).size()
    counts = counts.unstack(fill_value=0).reindex(columns=list(LIBRARIES.values()), fill_value=0)
    return sorted(counts.index[counts.ge(MIN_CELLS).all(axis=1)])


def balanced_source_rows(obs, split):
    """Select equal cell counts from A and B for each source-side condition."""
    rng = np.random.default_rng(SEED)
    batch = obs.batch.to_numpy()
    condition = obs.condition.to_numpy()
    keep = np.zeros(len(obs), dtype=bool)
    for name in sorted(split["train"] + split["val"]):
        rows_by_batch = [np.flatnonzero((batch == label) & (condition == name)) for label in LIBRARIES]
        n_cells = min(map(len, rows_by_batch))
        for rows in rows_by_batch:
            selected = rows if len(rows) == n_cells else rng.choice(rows, n_cells, replace=False)
            keep[selected] = True
    return keep


def run(args):
    folder = args.output_dir / "adamson_batch"
    if not args.overwrite:
        for source, target in FOLDS:
            existing = next(folder.glob(f"{source}_to_{target}.*"), None)
            if existing is not None:
                raise FileExistsError(f"Refusing to overwrite {existing}; use --overwrite explicitly")

    priors = initialize(args)
    raw = load_and_normalize("adamson", args, priors)
    original_batch = raw.obs.batch.astype(str)
    controls = raw.obs.is_control
    missing_controls = set(LIBRARIES.values()) - set(original_batch[controls])
    if missing_controls:
        raise ValueError(f"Adamson libraries without eligible controls: {sorted(missing_controls)}")
    selected_batches = original_batch.isin(LIBRARIES.values())
    shared = common_conditions(raw.obs.loc[selected_batches])
    if len(shared) < 4:
        raise ValueError(f"Only {len(shared)} common Adamson conditions have at least {MIN_CELLS} cells in each library")
    split = condition_split(shared)
    log(f"[Adamson library eligibility] {len(shared)} common conditions; "
        + ", ".join(f"{label} = {len(names)}" for label, names in split.items()))

    panel, hvgs = panel_for(raw[controls & ~selected_batches], args, required_targets=target_union(shared))
    keep = selected_batches & (controls | raw.obs.condition.isin(shared))
    raw = subset_rows_owned(raw, keep.to_numpy())
    out = normalize_panel(raw, panel, args)
    out.obs["batch"] = out.obs.batch.astype(str).map({library: label for label, library in LIBRARIES.items()})
    out.obs["control_pool"] = [json.dumps(parts, separators=(",", ":")) for parts in
                               zip(out.obs.dataset, out.obs.cell_line, out.obs.batch)]
    out.var["highly_variable"] = out.var_names.isin(hvgs)
    out.uns["gene_panel"] = {"ordered_genes": strings(panel), "hvg_genes": strings(hvgs),
                            "hvg_source": "Adamson_controls_from_libraries_outside_A_and_B"}

    source_rows = balanced_source_rows(out.obs, split)
    test_rows = out.obs.condition.isin(split["test"])
    controls = out.obs.is_control
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="adamson_folds_", dir=folder) as work:
        staged = Path(work)
        for source, target in FOLDS:
            source_batch = out.obs.batch.eq(source)
            target_batch = out.obs.batch.eq(target)
            fold = out[(source_batch & (source_rows | controls)) | (target_batch & (test_rows | controls))].copy()
            annotate_conditions(fold, split, task="unseen_perturbation_by_library")
            target_controls_split = "train" if source == target else "test"
            if source != target:
                target_controls = fold.obs.is_control & fold.obs.batch.eq(target)
                fold.obs.loc[target_controls, "split"] = target_controls_split
            fold.uns["benchmark"].update({"source_batch": source, "target_batch": target,
                                          "raw_library_by_batch": LIBRARIES.copy(),
                                          "min_cells_per_condition_per_library": MIN_CELLS,
                                          "source_condition_cell_counts_matched": True,
                                          "target_controls_split": target_controls_split,
                                          "controls_in_training": source == target})
            write_artifact(fold, staged, f"{source}_to_{target}", priors)
        for artifact in staged.iterdir():
            artifact.replace(folder / artifact.name)
    log(f"[Adamson library folds] Saved all four folds to {folder}")


def main():
    run(parser("Construct four Adamson within- and cross-library condition-disjoint folds.").parse_args())


if __name__ == "__main__":
    main()
