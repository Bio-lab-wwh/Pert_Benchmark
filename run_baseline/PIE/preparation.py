"""Bounded-memory, restartable preparation of benchmark PIE response labels."""
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time

import numpy as np

from run_baseline.artifacts import atomic_json, atomic_npz, sha256


def close_arrays(arrays):
    for array in arrays.values():
        if isinstance(array, np.memmap):
            array.flush()
            array._mmap.close()


def publish_metadata(path, meta, arrays):
    """Publish the official format after the mapped arrays have been flushed."""
    for array in arrays.values():
        if isinstance(array, np.memmap):
            array.flush()
    hashes = {name: sha256(path / name) for name in arrays}
    atomic_json(path / "meta.json", meta.model_copy(update={"array_sha256": hashes}).model_dump(mode="json"))


class ControlCache:
    """Reuse batch-matched controls; never cache validation/test responses."""
    def __init__(self, matrix, pools, means, megabytes):
        self.matrix, self.pools, self.means = matrix, pools, means
        self.limit = megabytes * 1024 * 1024
        self.entries, self.size = OrderedDict(), 0
        self.lock = threading.Lock()

    def get(self, pool):
        with self.lock:
            if pool in self.entries:
                value, size = self.entries.pop(pool)
                self.entries[pool] = value, size
                return value
            block = self.matrix[self.pools[pool]]
            dense_bytes = block.shape[0] * block.shape[1] * np.dtype(np.float32).itemsize
            # Dense controls avoid repeatedly slicing the same sparse rows. For
            # large control pools, CSC keeps column slicing bounded instead.
            if dense_bytes <= self.limit:
                block = block.toarray()
                size = block.nbytes
            else:
                block = block.tocsc()
                size = block.data.nbytes + block.indices.nbytes + block.indptr.nbytes
            value = (block, np.asarray(self.means[pool], dtype=np.float64))
            while self.entries and self.size + size > self.limit:
                _, (_, old_size) = self.entries.popitem(last=False)
                self.size -= old_size
            if size <= self.limit:
                self.entries[pool] = value, size
                self.size += size
            return value


def prepare_dataset(work, ds, key, task, args, config, genes, fold):
    from pie.data.preprocessed import PreprocessedMeta
    from run_baseline.PIE.data import context_id, read_dataset, response_labels, split_groups

    path = work / "data" / ds
    part_file = path / "prepared_part.json"
    if part_file.is_file():
        part = json.loads(part_file.read_text(encoding="utf-8"))
        if part["dataset"] != ds or not (path / "meta.json").is_file() or not (path / "part_test.npz").is_file():
            raise ValueError(f"Incomplete dataset preparation marker: {path}")
        print(f"[Prepare/reuse] {ds}: completed response labels retained", flush=True)
        return part
    print(f"[Read] {ds}: reading X/obs/var for fold={fold}; count layers are not read", flush=True)
    x, obs, axis = read_dataset(args.division_root / task / f"{ds}.h5ad", ds, task, fold, genes)
    pools, groups = split_groups(obs)
    means = {pool: np.asarray(x[rows].mean(axis=0)).ravel().astype(np.float32)
             for pool, rows in pools.items()}
    contexts = sorted({context_id(line, batch, split) for _, line, batch, split, _ in groups})
    ctx_index = {c: i for i, c in enumerate(contexts)}
    perts = sorted({k[-1] for k in groups})
    pert_index = {p: i for i, p in enumerate(perts)}
    n, g = len(groups), len(axis)
    meta = PreprocessedMeta(format_version=1, dataset=ds, genes=list(axis), context_to_id=ctx_index,
                            pert_to_id=pert_index, pert_ensembl={}, pert_kind="gene", control_label="ctrl",
                            num_rows=n, num_genes=g, num_contexts=len(contexts), num_perts=len(perts),
                            controls_only=False, tool_version="benchmark_response_labels_v2", array_sha256={})
    identity = meta.model_dump(mode="json")
    progress_file = path / "prepare_progress.json"
    progress = json.loads(progress_file.read_text(encoding="utf-8")) if progress_file.is_file() else None
    complete = (path / "meta.json").is_file()
    if complete:
        old = json.loads((path / "meta.json").read_text(encoding="utf-8"))
        old["array_sha256"] = {}
        if old != identity:
            raise ValueError(f"Completed preparation metadata changed: {path}")
        done = n  # Includes complete directories written by the previous adapter.
    elif progress is not None:
        if progress["identity"] != identity or not 0 <= progress["next_row"] <= n:
            raise ValueError(f"Preparation recovery metadata changed: {path}")
        done = progress["next_row"]
    else:
        done = 0
    path.mkdir(parents=True, exist_ok=True)
    specs = {"fold_changes.npy": ((n, g), np.float32, 0), "fdr.npy": ((n, g), np.float32, 1),
             "tested.npy": ((n, g), np.bool_, False), "lfc_true.npy": ((n, g), np.float64, np.nan),
             "delta_p.npy": ((n, g), np.float32, 0), "ctx_ids.npy": ((n,), np.int32, 0),
             "pert_ids.npy": ((n,), np.int32, 0), "ctrl_means.npy": ((len(contexts), g), np.float32, 0)}
    arrays = {}
    truth_map = None
    executor = None
    cursor = done
    truth_cursor = 0
    try:
        for name, (shape, dtype, fill) in specs.items():
            if complete or progress_file.is_file():
                array = np.load(path / name, mmap_mode="r+")
                if array.shape != shape or array.dtype != dtype:
                    raise ValueError(f"Preparation array shape/dtype mismatch: {path / name}")
            else:
                array = np.lib.format.open_memmap(path / name, mode="w+", dtype=dtype, shape=shape)
                array[:] = fill
            arrays[name] = array
        n_test = sum(k[3] == "test" for k in groups)
        truth_file = path / "part_truth.npy"
        have_truth = truth_file.is_file() and progress_file.is_file()
        truth_done = int(progress.get("truth_rows", 0)) if have_truth and progress else 0
        if not 0 <= truth_done <= n_test:
            raise ValueError(f"Invalid test-plan recovery position: {truth_file}")
        truth_cursor = truth_done
        if n_test:
            truth_map = (np.load(truth_file, mmap_mode="r+") if have_truth else
                         np.lib.format.open_memmap(truth_file, mode="w+", dtype=np.float32, shape=(n_test, g)))
            if truth_map.shape != (n_test, g) or truth_map.dtype != np.float32:
                raise ValueError(f"Test-plan recovery shape/dtype mismatch: {truth_file}")
        mapped = dict(arrays)
        if truth_map is not None:
            mapped["truth"] = truth_map

        def commit():
            for array in mapped.values():
                array.flush()
            atomic_json(progress_file, {"identity": identity, "next_row": cursor, "truth_rows": truth_cursor})

        commit()
        cache = ControlCache(x, pools, means, config["prepare_control_cache_mb"])
        workers = config["prepare_workers"]
        executor = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
        items = list(groups.items())

        def compute(index):
            group, cells = items[index]
            if group[3] not in ("train", "val"):
                return None
            pool = group[:3]
            return response_labels(x, cells, pools[pool], config, control=cache.get(pool))

        split_files = {s: {} for s in ("train", "val", "test")}
        test = {name: [] for name in ("truth", "n_cells", "condition", "batch", "dataset", "cell_line",
                                     "context", "dir_index", "row_index", "test_subgroup")}
        subgroup = obs.test_subgroup.astype(str).to_numpy() if "test_subgroup" in obs else None
        train_conditions, training_rows, test_index = set(), 0, 0
        started, last_log = time.monotonic(), time.monotonic()
        print(f"[Prepare/start] {ds}: {done}/{n} rows cached, {g} genes, CPU workers={workers}", flush=True)
        chunk = config["prepare_checkpoint_rows"]
        # Reconstruct cheap row metadata first; DE is resumed only after done.
        for start in range(0, n, chunk):
            stop = min(start + chunk, n)
            pending = list(range(max(start, done), stop))
            values = iter(executor.map(compute, pending) if executor else map(compute, pending))
            for row in range(start, stop):
                (dataset, line, batch, split, condition), cells = items[row]
                context, pool = context_id(line, batch, split), (dataset, line, batch)
                arrays["ctrl_means.npy"][ctx_index[context]] = means[pool]
                arrays["ctx_ids.npy"][row] = ctx_index[context]
                arrays["pert_ids.npy"][row] = pert_index[condition]
                split_files[split].setdefault(f"{ds}.{context}", []).append(condition)
                if row >= done:
                    value = next(values)
                    if value is not None:
                        fc, fdr, lfc, delta = value
                        arrays["fold_changes.npy"][row], arrays["fdr.npy"][row] = fc, fdr
                        arrays["lfc_true.npy"][row], arrays["delta_p.npy"][row] = lfc, delta
                        arrays["tested.npy"][row] = True
                if split == "train":
                    train_conditions.add(condition)
                    training_rows += 1
                elif split == "test":
                    if test_index >= truth_done:
                        truth_map[test_index] = np.asarray(x[cells].mean(axis=0)).ravel().astype(np.float32)
                        truth_cursor = test_index + 1
                    test["truth"].append(truth_map[test_index])
                    test["n_cells"].append(len(cells))
                    for name, value in (("condition", condition), ("batch", batch), ("dataset", ds),
                                        ("cell_line", line), ("context", context), ("dir_index", 0), ("row_index", row)):
                        test[name].append(value)
                    labels = set(subgroup[cells]) if subgroup is not None else {"not_test"}
                    if len(labels) != 1:
                        raise ValueError("Inconsistent test subgroup labels")
                    test["test_subgroup"].append(next(iter(labels)))
                    test_index += 1
                cursor = max(cursor, row + 1)
                now = time.monotonic()
                if now - last_log >= 30:
                    rate = max(cursor - done, 0) / max(now - started, 0.001)
                    eta = f"{(n-cursor)/rate/60:.1f} min" if rate > 0 else "reusing"
                    print(f"[Prepare/progress] {ds}: {cursor}/{n}; {rate:.2f} rows/s; ETA {eta}", flush=True)
                    commit()
                    last_log = now
            commit()
        numeric = {"n_cells", "dir_index", "row_index"}
        for name in test:
            test[name] = np.asarray(test[name], dtype=np.float32 if name == "truth" else np.int64 if name in numeric else str)
        test["truth"] = test["truth"].reshape((-1, g))
        if ds == key:
            test["gene_names"] = axis.to_numpy(dtype=str)
            used = sorted({(ds, line, batch) for d, line, batch, split, _ in groups if split == "test"})
            test["control_mean"] = np.stack([means[p] for p in used])
            test["n_control_cells"] = np.asarray([len(pools[p]) for p in used], dtype=np.int64)
            for j, name in enumerate(("control_dataset", "control_cell_line", "control_batch")):
                test[name] = np.asarray([p[j] for p in used], dtype=str)
        atomic_npz(path / "part_test.npz", test)
        if not complete:
            publish_metadata(path, meta, arrays)
        part = {"dataset": ds, "split_files": split_files, "training_rows": training_rows,
                "train_conditions": sorted(train_conditions)}
        atomic_json(part_file, part)
        print(f"[Prepare] {ds}: {n} batch/split response rows, {g} genes; saved for recovery", flush=True)
        return part
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
        # If one row failed mid-write, cursor still points before that row.
        if arrays and len(arrays) == len(specs):
            for array in arrays.values():
                array.flush()
            if truth_map is not None:
                truth_map.flush()
            atomic_json(progress_file, {"identity": identity, "next_row": cursor, "truth_rows": truth_cursor})
        close_arrays(arrays)
        if truth_map is not None:
            close_arrays({"truth": truth_map})
