"""Prepare four leave-one-dataset-out cell-line transfer folds with seed 0.

Exactly one H5AD is exported per source dataset. Each contains the union of all
four fold panels and four split columns; each fold's exact ordered panel is
stored in uns['benchmark']['folds'] and in a separate JSON manifest. To train a
fold, concatenate the four datasets after slicing ALL of them to that fold's
ordered panel. Target-cell controls are training observations; all target-cell
perturbed observations are test observations. No cell pairing is performed.
Dataset union panels and target-specific fold panels are also exported as
ordered gene lists, annotated TSV tables and provenance JSON sidecars.
"""
from __future__ import annotations

if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gc
from pathlib import Path
import tempfile

import anndata as ad
import numpy as np

from divide._common import (CELL_KEYS, SEED, conditions, initialize, load_and_normalize,
                            log, normalize_panel, panel_for, parser, strings,
                            subset_rows_owned, target_union, write_artifact, write_json)


def source_cell_validation(obs):
    """Approximately 10% validation within each dataset/batch/condition stratum.

    Controls always remain training. Each condition retains training cells.
    The nearest attainable per-stratum integer is used, with at least one cell
    retained in training; singleton strata therefore have no validation cell.
    """
    result = np.full(len(obs), "train", dtype=object)
    rng = np.random.default_rng(SEED)
    frame = obs.reset_index(drop=True)
    # Preserve the established categorical grouping behavior across pandas versions.
    for _, rows in frame.loc[~frame.is_control].groupby(
        ["dataset", "batch", "condition"], sort=True, observed=False
    ).groups.items():
        rows = np.asarray(sorted(rows), dtype=int)
        n_val = min(len(rows) - 1, int(np.floor(len(rows) * 0.10 + 0.5)))
        if n_val:
            result[rng.permutation(rows)[:n_val]] = "val"
    return result


def fold_labels(obs, target_key):
    if set(obs.dataset) == {target_key}:
        return np.where(obs.is_control.to_numpy(), "train", "test")
    return source_cell_validation(obs)


def run(args):
    priors = initialize(args)
    folder = args.output_dir / "unseen_cell"
    folder.mkdir(parents=True, exist_ok=True)
    # Disk staging prevents simultaneous retention of four full expression
    # matrices. Temporary count files are deleted on success or failure.
    with tempfile.TemporaryDirectory(prefix="pert_cell_folds_", dir=folder) as tmp:
        staged = {}
        gene_sets, condition_sets, filtering = {}, {}, {}
        for key in CELL_KEYS:
            raw = load_and_normalize(key, args, priors)
            gene_sets[key] = set(raw.var_names)
            condition_sets[key] = set(conditions(raw))
            filtering[key] = raw.uns["filtering"]
            staged[key] = Path(tmp) / f"{key}.h5ad"
            raw.write_h5ad(staged[key], compression=None)
            del raw
            gc.collect()
        shared_genes = set.intersection(*gene_sets.values())
        shared_conditions = set.intersection(*condition_sets.values())
        unavailable = {c for c in shared_conditions if not target_union([c]) <= shared_genes}
        shared_conditions -= unavailable
        if not shared_conditions:
            raise ValueError("No common eligible perturbations remain across all four cell lines")
        log(f"[Cross-cell intersection] {len(shared_genes)} measured genes; {len(shared_conditions)} common perturbations; {len(unavailable)} conditions excluded because targets are absent from the common gene panel.")
        fold_panels, fold_hvgs = {}, {}
        common_targets = target_union(shared_conditions)
        for target in CELL_KEYS:
            raw = ad.read_h5ad(staged[target])
            panel, hvgs = panel_for(raw, args, candidates=shared_genes, required_targets=common_targets)
            fold_panels[target], fold_hvgs[target] = panel, hvgs
            del raw
            gc.collect()
        union_panel = sorted(set().union(*map(set, fold_panels.values())))
        folds = {target: {"target_dataset": target, "source_datasets": strings(k for k in CELL_KEYS if k != target),
                           "split_column": f"split_fold_{target}", "ordered_genes": strings(fold_panels[target]),
                           "hvg_genes": strings(fold_hvgs[target]), "hvg_source": "target_cell_line_controls_only",
                           "target_controls_in_training": True} for target in CELL_KEYS}
        manifests = {target: {**spec, "source_training_condition_counts": {}, "validation_cells": {},
                               "training_cells": {}, "test_cells": {}} for target, spec in folds.items()}
        for key in CELL_KEYS:
            raw = ad.read_h5ad(staged[key])
            before = set(conditions(raw))
            keep = raw.obs.is_control | raw.obs.condition.isin(shared_conditions)
            raw = subset_rows_owned(raw, keep.to_numpy())
            excluded = before - shared_conditions
            raw.uns["cross_cell_intersection"] = {"n_conditions_removed": len(excluded),
                                                   "removed_conditions": strings(sorted(excluded)),
                                                   "common_conditions": strings(sorted(shared_conditions)),
                                                   "n_common_measured_genes": len(shared_genes)}
            log(f"[Cross-cell eligibility] {key}: {len(excluded)} nonshared conditions excluded; {len(shared_conditions)} retained.")
            out = normalize_panel(raw, union_panel, args)
            del raw
            gc.collect()
            for target in CELL_KEYS:
                column = f"split_fold_{target}"
                labels = fold_labels(out.obs, target)
                out.obs[column] = labels
                out.var[f"panel_fold_{target}"] = out.var_names.isin(fold_panels[target])
                out.var[f"hvg_fold_{target}"] = out.var_names.isin(fold_hvgs[target])
                for label in ("train", "val", "test"):
                    manifests[target][f"{ 'training' if label == 'train' else 'validation' if label == 'val' else 'test'}_cells"][key] = int((labels == label).sum())
                if key != target:
                    observed = set(out.obs.loc[(labels == "train") & ~out.obs.is_control, "condition"])
                    if observed != shared_conditions:
                        raise AssertionError(f"Source training does not cover every target perturbation: {key}")
                    manifests[target]["source_training_condition_counts"][key] = len(observed)
                log(f"[Fold] Target = {target}; dataset = {key}; " + "; ".join(f"{label} = {int((labels == label).sum())}" for label in ("train", "val", "test")))
            out.uns["benchmark"] = {"task": "unseen_cell_line", "seed": SEED,
                                     "split_unit": "leave_one_dataset_out_with_source_cell_validation",
                                     "validation_fraction": 0.10, "validation_strata": "source_dataset_batch_condition",
                                     "validation_rounding": "nearest_per_stratum_with_at_least_one_training_cell",
                                     "common_conditions": strings(sorted(shared_conditions)),
                                     "union_panel": strings(union_panel), "folds": folds}
            write_artifact(out, folder, key, priors, overwrite=args.overwrite)
            del out
            gc.collect()
        for target, manifest in manifests.items():
            write_json(folder / f"fold_{target}.json", manifest)


def load_fold(result_dir, target):
    """Load an exact fold panel and expose its split as obs['split']."""
    if target not in CELL_KEYS:
        raise KeyError(target)
    import json
    folder = Path(result_dir)
    manifest = json.loads((folder / f"fold_{target}.json").read_text(encoding="utf-8"))
    parts = []
    for key in CELL_KEYS:
        obj = ad.read_h5ad(folder / f"{key}.h5ad")
        obj = obj[:, manifest["ordered_genes"]].copy()
        obj.obs["split"] = obj.obs[f"split_fold_{target}"].astype(str)
        parts.append(obj)
    # Pool row indices refer to individual files and must be rebuilt after
    # concatenation; never propagate stale positions into the combined fold.
    result = ad.concat(parts, join="inner", merge="same", uns_merge=None)
    from divide._common import add_control_metadata
    add_control_metadata(result)
    result.uns["benchmark"] = manifest
    result.uns["expression_state"] = "log1p_normalized"
    result.uns["normalization"] = dict(parts[0].uns["normalization"])
    result.uns["log1p"] = {"base": None}
    return result


def main():
    run(parser("Construct four leave-one-dataset-out cell-line transfer folds.").parse_args())


if __name__ == "__main__":
    main()
