"""Lazy H5AD reads and resumable metadata for fixed State benchmark folds.

Only benchmark metadata is held in RAM. No counts layer, SE features or staged
H5AD is loaded here. inputs.py writes a bounded, restartable official H5AD bridge;
official.py delegates sets, control mapping and collation to cell-load.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

CELL_KEYS = ("replogle_k562", "replogle_rpe1", "nadig_hepg2", "nadig_jurkat")


def groups_for(obs, split, include_controls):
    selected = obs.split.eq(split).to_numpy(copy=True)
    if not include_controls:
        selected &= ~obs.is_control.to_numpy(dtype=bool)
    rows = np.flatnonzero(selected)
    frame = obs.iloc[rows]
    groups = frame.groupby(["dataset", "cell_line", "batch", "condition"], sort=True, observed=True).indices
    return {tuple(map(str, key)): rows[positions] for key, positions in groups.items()}


def control_pools(obs):
    rows = np.flatnonzero(obs.is_control.to_numpy(dtype=bool))
    frame = obs.iloc[rows]
    if not frame.split.eq("train").all():
        raise ValueError("All reference controls must be training observations")
    pools = frame.groupby(["dataset", "cell_line", "batch"], sort=True, observed=True).indices
    return {tuple(map(str, key)): rows[positions] for key, positions in pools.items()}


class ExpressionReader:
    """H5 handles are opened lazily, never inherited/pickled across workers."""

    def __init__(self, paths, offsets, columns):
        self.paths = tuple(map(str, paths))
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.columns = tuple(np.asarray(p, dtype=np.int64) for p in columns)
        self._handles = {}
        self._pid = os.getpid()

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_handles"] = {}
        return state

    def close(self):
        for handle in getattr(self, "_handles", {}).values():
            handle.close()
        self._handles = {}

    def __del__(self):
        self.close()

    def read(self, global_rows):
        import h5py
        try:
            from anndata.io import sparse_dataset
        except ImportError:
            from anndata.experimental import sparse_dataset
        if self._pid != os.getpid():
            self.close()
            self._pid = os.getpid()
        rows = np.asarray(global_rows, dtype=np.int64)
        if rows.ndim != 1 or (rows < 0).any() or (rows >= self.offsets[-1]).any():
            raise ValueError("Expression rows out of range")
        result = np.empty((len(rows), len(self.columns[0])), dtype=np.float32)
        file_ids = np.searchsorted(self.offsets[1:], rows, side="right")
        for fi in np.unique(file_ids):
            positions = np.flatnonzero(file_ids == fi)
            local = rows[positions] - self.offsets[fi]
            unique, inverse = np.unique(local, return_inverse=True)
            if int(fi) not in self._handles:
                self._handles[int(fi)] = h5py.File(self.paths[fi], "r")
            node = self._handles[int(fi)]["X"]
            if isinstance(node, h5py.Group):
                values = sparse_dataset(node)[unique, :][:, self.columns[fi]].toarray()
            else:
                values = np.asarray(node[unique, :])[:, self.columns[fi]]
            result[positions] = values[inverse]
        if not np.isfinite(result).all() or (result < 0).any():
            raise ValueError("Input X must contain finite nonnegative prepared log1p expression")
        return result


@dataclass
class Fold:
    obs: pd.DataFrame
    genes: list
    reader: ExpressionReader
    pools: dict
    control_reference: dict


def load_fold(folder, target, cache=None):
    from run_baseline.State.cache import read_metadata, save_metadata
    import h5py
    try:
        from anndata.io import read_elem
    except ImportError:
        from anndata.experimental import read_elem
    folder = Path(folder)
    manifest = json.loads((folder / f"fold_{target}.json").read_text(encoding="utf-8"))
    genes = list(map(str, manifest["ordered_genes"]))
    if manifest["target_dataset"] != target or not genes or len(genes) != len(set(genes)):
        raise ValueError("Malformed target-fold manifest")
    if cache is not None:
        cache = Path(cache)
        ready = cache / "fold.pkl.gz"
        if ready.is_file():
            fold = read_metadata(ready)
            if not isinstance(fold, Fold) or fold.genes != genes:
                raise ValueError("State cached fold type/gene panel mismatch")
            print(f"[State prepare/reuse] {target}: validated fold metadata restored; expression remains lazy", flush=True)
            return fold
    parts, paths, columns, offsets = [], [], [], [0]
    reference = None
    for ds in CELL_KEYS:
        path = folder / f"{ds}.h5ad"
        part = cache / f"{ds}.pkl.gz" if cache is not None else None
        if part is not None and part.is_file():
            saved = read_metadata(part)
            if saved["dataset"] != ds or saved["target"] != target or saved["genes"] != genes:
                raise ValueError("State cached dataset metadata mismatch")
            obs, positions = saved["obs"], saved["columns"]
            if ds == target:
                reference = saved["reference"]
            paths.append(path)
            columns.append(positions)
            parts.append(obs)
            offsets.append(offsets[-1]+len(obs))
            print(f"[State prepare/reuse] {ds}: {len(obs)} cell metadata rows restored", flush=True)
            continue
        print(f"[State prepare/read] {ds}: reading annotations/control reference; X and count layers stay on disk", flush=True)
        with h5py.File(path, "r") as handle:
            if read_elem(handle["uns/expression_state"]) != "log1p_normalized":
                raise ValueError(f"Expected prepared log1p expression: {path}")
            stored = list(map(str, read_elem(handle[f"uns/benchmark/folds/{target}/ordered_genes"])))
            if stored != genes:
                raise ValueError("H5AD and fold manifest panels/order disagree")
            var = read_elem(handle["var"])
            if not var.index.is_unique:
                raise ValueError("Duplicated input genes")
            positions = var.index.get_indexer(genes)
            if (positions < 0).any():
                raise ValueError("Fold panel contains unmeasured genes")
            obs = read_elem(handle["obs"])
            split_column = f"split_fold_{target}"
            obs = obs[["dataset", "cell_line", "batch", "condition", "is_control", split_column]].copy()
            obs["split"] = obs.pop(split_column).astype(str)
            for col in ("dataset", "cell_line", "batch", "condition"):
                if obs[col].isna().any():
                    raise ValueError(f"Missing {col} annotations")
                obs[col] = obs[col].astype(str)
            if set(obs.dataset) != {ds}:
                raise ValueError("Dataset identity mismatch")
            if not np.array_equal(obs.is_control.to_numpy(dtype=bool), obs.condition.eq("ctrl").to_numpy()):
                raise ValueError("Inconsistent control labels")
            if not set(obs.split) <= {"train", "val", "test"}:
                raise ValueError("Invalid split labels")
            if ds == target:
                if not np.array_equal(obs.split.to_numpy(), np.where(obs.is_control, "train", "test")):
                    raise ValueError("Target fold must have training controls and held-out perturbations only")
                means = np.asarray(read_elem(handle["varm/control_means"]), dtype=np.float32)[positions].T
                pool_keys = [tuple(map(str, json.loads(str(k)))) for k in read_elem(handle["uns/control_mean_columns"])]
                reference = {pool: mean for pool, mean in zip(pool_keys, means)}
            elif obs.split.eq("test").any():
                raise ValueError("Source cells cannot enter the target test set")
        if part is not None:
            save_metadata(part, {"dataset": ds, "target": target, "genes": genes, "obs": obs,
                                 "columns": positions, "reference": reference if ds == target else None})
            print(f"[State prepare/saved] {ds}: {len(obs)} cell metadata rows; interruption can resume", flush=True)
        paths.append(path)
        columns.append(positions)
        parts.append(obs)
        offsets.append(offsets[-1]+len(obs))
    obs = pd.concat(parts, axis=0)
    if not obs.index.is_unique:
        raise ValueError("Input cell IDs must be unique across all four datasets")
    print(f"[State prepare/validate] {target}: building groups and checking fixed splits for {len(obs)} cells", flush=True)
    pools = control_pools(obs)
    target_pools = {pool for pool in pools if pool[0] == target}
    if set(reference or {}) != target_pools or any(
            mean.shape != (len(genes),) or not np.isfinite(mean).all() or (mean < 0).any()
            for mean in reference.values()):
        raise ValueError("Invalid or incomplete cached target control means")
    for key in groups_for(obs, "train", True) | groups_for(obs, "val", False) | groups_for(obs, "test", False):
        if key[:3] not in pools:
            raise ValueError(f"No same-dataset/line/batch training controls: {key[:3]}")
    perts = sorted(set(obs.loc[obs.split.eq("train"), "condition"]))
    wanted = set(obs.loc[obs.split.isin(["val", "test"]), "condition"])
    if not wanted <= set(perts):
        raise ValueError("ST one-hot transfer requires every validation/test perturbation in source training")
    for split in ("train", "val", "test"):
        if not groups_for(obs, split, split == "train"):
            raise ValueError(f"Empty {split} fold")
    reader = ExpressionReader(paths, offsets, columns)
    # Vocabularies belong to the official data module, not this metadata reader.
    fold = Fold(obs, genes, reader, pools, reference)
    if cache is not None:
        save_metadata(cache / "fold.pkl.gz", fold)
        # Full publication is atomic. A crash during deletion still leaves a
        # valid full-fold cache, which is checked before the individual parts.
        for ds in CELL_KEYS:
            (cache / f"{ds}.pkl.gz").unlink(missing_ok=True)
    print(f"[State prepare/ready] {target}: metadata validated and recovery cache committed", flush=True)
    return fold


