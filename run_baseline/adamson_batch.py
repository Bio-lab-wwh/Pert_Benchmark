"""Shared wiring for prediction-only Adamson library folds."""

TASK = "adamson_batch"
FOLDS = ("A_to_A", "B_to_B", "A_to_B", "B_to_A")


def validate_fold(obs, key):
    """Enforce the source/test boundary, including reference-only test controls."""
    if key not in FOLDS:
        raise ValueError(f"Unknown Adamson library fold: {key}")
    source, target = key.split("_to_")
    split = obs.split.astype(str)
    batch = obs.batch.astype(str)
    control = obs.is_control.astype(bool)
    if (set(obs.dataset.astype(str)) != {"adamson"} or set(split) != {"train", "val", "test"}
            or set(batch[split.isin(["train", "val"])]) != {source}
            or set(batch[split.eq("test")]) != {target}):
        raise ValueError(f"Invalid train/validation/test library assignment for {key}")
    control_roles = {(source, "train"), (target, "test")} if source != target else {(source, "train")}
    if set(zip(batch[control], split[control])) != control_roles:
        raise ValueError(f"Invalid control library/split assignment for {key}")
    conditions = [set(obs.condition[~control & split.eq(label)]) for label in ("train", "val", "test")]
    if not all(conditions) or sum(map(len, conditions)) != len(set.union(*conditions)):
        raise ValueError(f"Expected nonempty, condition-disjoint perturbation splits for {key}")


def prediction_pairs(data, path, task, key):
    """Use the established pairing algorithm without extra files for Adamson."""
    from run_baseline.match import load_pairs, match_controls, save_pairs

    if task == TASK:
        validate_fold(data.obs, key)
        return match_controls(data, allow_test_controls=True)
    if path.exists():
        return load_pairs(path, data)
    pairs = match_controls(data)
    save_pairs(pairs, path)
    return pairs
