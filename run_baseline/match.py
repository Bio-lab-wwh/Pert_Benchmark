"""Shared, reproducible random control matching for perturbation models.

Python API::
    from run_baseline.match import match_controls, save_pairs, load_pairs
    pairs = match_controls(adata, split='test')
    # Cross-cell artifacts: match_controls(adata, fold='replogle_k562', split='test')
    save_pairs(pairs, 'test_pairs.npz')
    pairs = load_pairs('test_pairs.npz', adata)
    target_X = adata.X[pairs.target_index.to_numpy()]
    control_X = adata.X[pairs.control_index.to_numpy()]

Matching is uniform WITH replacement, as in TxPert's batch-matched random
control path. Pools are rebuilt from obs and restricted to dataset, cell_line
and batch. Training controls are the default. Library-transfer benchmarks can
opt in to same-batch test references for test perturbations only.
Controls can be reused by multiple perturbed cells. One control is selected
per perturbed cell, without averaging, expression changes or label changes.

The fixed base seed is 0. A SHA-256-derived per-cell PCG64 stream makes a cell's
pair independent of row order, target subset, model, worker and call order,
provided its eligible control pool is unchanged. This follows TxPert's pool
semantics, not its mutable global NumPy random-number sequence. Training may
shuffle pair rows, but models should reuse the same saved pairing manifest.
Generate the table once before constructing a dataloader, not per mini-batch.

Indices refer to the CURRENT input object. Saved cell IDs are authoritative;
load_pairs remaps indices after reordering and rejects changed annotations.
Expression and H5AD layers are never loaded by this module's CLI.

CLI examples::
    python run_baseline/match.py --input divide/result/unseen_pert/adamson.h5ad --output adamson_pairs.npz
    python run_baseline/match.py --input divide/result/unseen_cell/replogle_k562.h5ad --fold replogle_k562 --split test --output k562_test_pairs.npz

Omitting --split matches all perturbed cells once for subsequent split-specific
selection. A cross-cell file requires --fold or an explicit --split-column.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 0
VERSION = "batch_matched_per_cell_pcg64_v1"
GROUP_COLUMNS = ("dataset", "cell_line", "batch")
PAIR_COLUMNS = ("target_index", "control_index", "target_cell_id", "control_cell_id",
                "condition", "target_split", "dataset", "cell_line", "batch", "pool_key", "n_controls")


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=True, separators=(",", ":"),
                                      sort_keys=True).encode("utf-8")).hexdigest()


def _frame(data, *, fold=None, split_column=None):
    obs = data if isinstance(data, pd.DataFrame) else data.obs
    required = set(GROUP_COLUMNS) | {"condition", "is_control"}
    if not required <= set(obs):
        raise ValueError(f"Missing required observation columns: {sorted(required - set(obs))}")
    if fold is not None:
        expected = f"split_fold_{fold}"
        if split_column is not None and split_column != expected:
            raise ValueError("fold and split_column specify different partitions")
        split_column = expected
    elif split_column is None:
        split_column = "split"
    if split_column not in obs:
        raise ValueError(f"Missing {split_column!r}; cross-cell artifacts require fold or split_column")
    frame = obs[list(GROUP_COLUMNS) + ["condition", "is_control", split_column]].copy()
    if frame.isna().any().any():
        raise ValueError("Missing pool, control, condition or split annotations")
    if not frame.is_control.isin([True, False, 0, 1]).all():
        raise ValueError("is_control must contain boolean or binary values")
    frame["is_control"] = frame.is_control.to_numpy(dtype=bool)
    frame.index = pd.Index(obs.index.map(str), name=None)
    if not frame.index.is_unique:
        raise ValueError("Cell identifiers must be unique, including after string conversion")
    for column in list(GROUP_COLUMNS) + ["condition", split_column]:
        frame[column] = frame[column].astype(str)
        if frame[column].str.strip().isin(["", "nan", "None", "<NA>"]).any():
            raise ValueError(f"Missing or empty annotation in {column}")
    if not np.array_equal(frame.is_control.to_numpy(), frame.condition.eq("ctrl").to_numpy()):
        raise ValueError("is_control disagrees with the canonical ctrl condition")
    if not frame[split_column].isin(["train", "val", "test"]).all():
        raise ValueError("Split labels must be train, val or test")
    return frame, split_column


def _indices(values, n, name):
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional integer row positions")
    if not array.size:
        return np.empty(0, dtype=np.int64)
    if array.dtype.kind not in "iu" or np.any(array < 0) or np.any(array >= n):
        raise ValueError(f"{name} contains invalid integer row positions")
    if len(np.unique(array)) != len(array):
        raise ValueError(f"{name} must not contain duplicate positions")
    return array.astype(np.int64)


def _obs_signature(frame, split_column):
    columns = list(GROUP_COLUMNS) + ["condition", "is_control", split_column]
    ordered = frame.sort_index()
    records = [[str(cell), *values] for cell, values in
               zip(ordered.index, ordered[columns].itertuples(index=False, name=None))]
    return _digest(records)


def _pair_signature(pairs):
    columns = [c for c in PAIR_COLUMNS if c not in {"target_index", "control_index"}]
    return _digest(pairs.sort_values("target_cell_id")[columns].to_dict("records"))


def match_controls(data, *, split=None, fold=None, split_column=None,
                   target_indices=None, eligible_control_indices=None, allow_test_controls=False):
    """Return one reproducible control pair per requested perturbation observation.

    Input may be AnnData or its obs dataframe. Optional indices are positional
    indices in this input, not source-file or uns['control_pools'] positions.
    Without target_indices, output follows the input's observation order.
    With target_indices, output follows the supplied target order. Explicitly
    requesting controls or targets from the wrong split raises an error.
    Opt-in test controls take precedence only for test targets in their own pool.
    """
    frame, column = _frame(data, fold=fold, split_column=split_column)
    if split not in {None, "train", "val", "test"}:
        raise ValueError("split must be train, val, test or None")
    ctrl = frame.is_control.to_numpy()
    labels = frame[column].to_numpy()
    target_mask = ~ctrl & (True if split is None else labels == split)
    targets = (np.flatnonzero(target_mask) if target_indices is None else
               _indices(target_indices, len(frame), "target_indices"))
    if not target_mask[targets].all():
        raise ValueError("Requested targets contain controls or observations outside the requested split")
    allowed = ctrl & (labels == "train")
    if allow_test_controls:
        allowed |= ctrl & (labels == "test")
    if eligible_control_indices is not None:
        selected = _indices(eligible_control_indices, len(frame), "eligible_control_indices")
        if not allowed[selected].all():
            raise ValueError("Requested controls are outside the permitted control splits")
        allowed[:] = False
        allowed[selected] = True
    cell_ids = frame.index.to_numpy(dtype=str)
    pool_values = frame[list(GROUP_COLUMNS)].to_numpy(dtype=str)
    pools = {}
    for i in np.flatnonzero(allowed):
        key = (tuple(pool_values[i]), labels[i])
        pools.setdefault(key, []).append(int(i))
    for key, rows in pools.items():
        pools[key] = np.asarray(sorted(rows, key=lambda i: cell_ids[i]), dtype=np.int64)
    records = []
    # Keyed streams are deterministic for each target; no global RNG is modified.
    for target in targets:
        row = frame.iloc[target]
        key = tuple(row[c] for c in GROUP_COLUMNS)
        choices = pools.get((key, "train"))
        if allow_test_controls and row[column] == "test":
            choices = pools.get((key, "test"), choices)
        if choices is None or not len(choices):
            raise ValueError(f"No eligible same-dataset, same-cell-line, same-batch controls for {cell_ids[target]}: {key}")
        stream = int(_digest([VERSION, SEED, cell_ids[target], list(key)]), 16)
        rng = np.random.Generator(np.random.PCG64(stream))
        control = int(choices[rng.integers(len(choices))])
        records.append((int(target), control, cell_ids[target], cell_ids[control], row.condition,
                        row[column], *key, json.dumps(key, separators=(",", ":")), len(choices)))
    result = pd.DataFrame.from_records(records, columns=PAIR_COLUMNS)
    for name in ("target_index", "control_index", "n_controls"):
        result[name] = result[name].astype(np.int64)
    result.attrs["matching"] = {"version": VERSION, "seed": SEED, "replacement": True,
                                 "group_columns": list(GROUP_COLUMNS), "split_column": column,
                                 "requested_split": split, "fold": fold,
                                 "control_split": "test_reference_or_train" if allow_test_controls else "train",
                                 "rng": "per_cell_SHA256_keyed_PCG64",
                                 "obs_signature": _obs_signature(frame, column),
                                 "eligible_control_ids": sorted(cell_ids[allowed].tolist()),
                                 "numpy_version": np.__version__, "n_pairs": len(result)}
    result.attrs["matching"]["pairs_signature"] = _pair_signature(result)
    return result


def save_pairs(pairs, path, *, overwrite=False):
    """Save a portable, pickle-free NPZ pairing manifest plus readable TSV/JSON."""
    path = Path(path)
    if path.suffix != ".npz":
        raise ValueError("Pairing manifests must use the .npz suffix")
    metadata = pairs.attrs.get("matching")
    if metadata is None or metadata["pairs_signature"] != _pair_signature(pairs):
        raise ValueError("Pair table lacks valid matching provenance or was modified")
    if path.exists() and not overwrite:
        raise FileExistsError(f"Existing pairing manifest: {path}; specify overwrite=True")
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {name: pairs[name].to_numpy(dtype=np.int64 if name in
               {"target_index", "control_index", "n_controls"} else str) for name in PAIR_COLUMNS}
    arrays["metadata_json"] = np.asarray(json.dumps(metadata, ensure_ascii=True, sort_keys=True))
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    pairs.to_csv(path.with_suffix(".tsv.gz"), sep="\t", index=False, compression="gzip")
    path.with_suffix(".json").write_text(json.dumps(metadata, indent=2, ensure_ascii=True), encoding="utf-8")


def load_pairs(path, data):
    """Validate a saved manifest and remap durable cell IDs to current row positions."""
    with np.load(path, allow_pickle=False) as saved:
        metadata = json.loads(saved["metadata_json"].item())
        pairs = pd.DataFrame({name: saved[name] for name in PAIR_COLUMNS})
    if metadata.get("version") != VERSION or metadata.get("seed") != SEED:
        raise ValueError("Unsupported matching version or seed")
    if metadata.get("pairs_signature") != _pair_signature(pairs):
        raise ValueError("Pairing manifest integrity check failed")
    frame, column = _frame(data, split_column=metadata["split_column"])
    if metadata["obs_signature"] != _obs_signature(frame, column):
        raise ValueError("Observation annotations changed; regenerate the pairing manifest")
    targets = frame.index.get_indexer(pairs.target_cell_id)
    controls = frame.index.get_indexer(pairs.control_cell_id)
    if np.any(targets < 0) or np.any(controls < 0):
        raise ValueError("Saved cell IDs are absent from the current observations")
    if frame.is_control.iloc[targets].any() or not frame.is_control.iloc[controls].all():
        raise ValueError("Saved target/control roles do not match current annotations")
    target_splits = frame[column].iloc[targets].to_numpy()
    control_splits = frame[column].iloc[controls].to_numpy()
    allowed = control_splits == "train"
    if metadata.get("control_split") == "test_reference_or_train":
        allowed |= (control_splits == "test") & (target_splits == "test")
    if not allowed.all():
        raise ValueError("Saved controls are outside the permitted control splits")
    if not pairs.control_cell_id.isin(metadata["eligible_control_ids"]).all():
        raise ValueError("Saved controls are outside the declared eligible pool")
    for name in GROUP_COLUMNS:
        a = frame[name].iloc[targets].to_numpy()
        b = frame[name].iloc[controls].to_numpy()
        if not np.array_equal(a, b) or not np.array_equal(a, pairs[name].to_numpy()):
            raise ValueError(f"Saved pairs violate matching constraints for {name}")
    pairs["target_index"], pairs["control_index"] = targets, controls
    pairs.attrs["matching"] = metadata
    return pairs


def main():
    parser = argparse.ArgumentParser(description="Save fair seed-0, within-cell-line and within-batch random control pairs.")
    parser.add_argument("--input", type=Path, required=True, help="A prepared dataset H5AD file.")
    parser.add_argument("--output", type=Path, required=True, help="Output pairing manifest (.npz).")
    parser.add_argument("--split", choices=("train", "val", "test"), default=None)
    parser.add_argument("--fold", default=None)
    parser.add_argument("--split-column", default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    import h5py
    try:
        from anndata.io import read_elem
    except ImportError:
        from anndata.experimental import read_elem
    with h5py.File(args.input, "r") as f:
        obs = read_elem(f["obs"])
    pairs = match_controls(obs, split=args.split, fold=args.fold, split_column=args.split_column)
    save_pairs(pairs, args.output, overwrite=args.overwrite)
    print(f"[Control matching] seed = {SEED}; pairs = {len(pairs)}; pools = {pairs.pool_key.nunique()}; unique selected controls = {pairs.control_cell_id.nunique()}; sampling with replacement.", flush=True)
    print(f"[Pairing manifest] Saved {args.output}; matching scope = dataset, cell_line, batch; controls restricted to training.", flush=True)


if __name__ == "__main__":
    main()
