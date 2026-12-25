"""Prepared H5AD -> batch/split-specific pseudobulk rows for the official PIE API.

Split-qualified context IDs allow source-cell validation without overlapping
official (dataset, context, perturbation) keys. Source tokens still use the real
cell identity. Test responses never become label or evidence arrays.
"""
from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import shutil

import numpy as np

from run_baseline.artifacts import atomic_json, atomic_npz

SINGLE_KEYS = ("adamson", "nan_gwas", "nan_rqc", "xu", "yao_kd", "yao_ko")
CELL_KEYS = ("replogle_k562", "replogle_rpe1", "nadig_hepg2", "nadig_jurkat")


def context_id(cell_line, batch, split):
    return json.dumps([str(cell_line), str(batch), str(split)], ensure_ascii=True, separators=(",", ":"))


def context_line(context):
    values = json.loads(context)
    if not isinstance(values, list) or len(values) != 3:
        raise ValueError(f"Malformed benchmark context: {context}")
    return str(values[0])


def split_groups(obs):
    """Training controls are the only reference for every split and condition."""
    ctrl = obs.is_control.to_numpy(dtype=bool)
    if not np.array_equal(ctrl, obs.condition.astype(str).eq("ctrl").to_numpy()):
        raise ValueError("is_control and condition disagree")
    if not obs.loc[ctrl, "split"].eq("train").all():
        raise ValueError("All controls must be training observations")
    if not set(obs.split.astype(str)) <= {"train", "val", "test"}:
        raise ValueError("Unknown split labels")
    pools, groups = defaultdict(list), defaultdict(list)
    for i, row in enumerate(obs.itertuples()):
        pool = (str(row.dataset), str(row.cell_line), str(row.batch))
        if bool(row.is_control):
            pools[pool].append(i)
        else:
            groups[(*pool, str(row.split), str(row.condition))].append(i)
    for ds, line, batch, split, condition in groups:
        if not pools.get((ds, line, batch)):
            raise ValueError(f"Missing same-dataset/line/batch training controls: {(ds, line, batch)}")
    return dict(pools), dict(sorted(groups.items()))


def bh_adjust(p):
    p = np.asarray(p, dtype=np.float64)
    order = np.argsort(p, kind="stable")
    ranked = p[order] * len(p) / np.arange(1, len(p)+1)
    adjusted = np.minimum.accumulate(ranked[::-1])[::-1]
    result = np.empty_like(p)
    result[order] = np.minimum(adjusted, 1.0)
    return result


def response_labels(matrix, rows, controls, config, control=None):
    """Two-sided tie/continuity-corrected MWU, one BH over the entire panel.

    The response is computed only from the supplied train OR validation cells,
    against complete training controls from that batch. No test-DE cache is read.
    """
    from scipy.stats import mannwhitneyu
    n_genes = matrix.shape[1]
    response = matrix[rows]
    mean_x = np.asarray(response.mean(axis=0), dtype=np.float64).ravel()
    if control is None:
        reference = matrix[controls]
        mean_c = np.asarray(reference.mean(axis=0), dtype=np.float64).ravel()
    else:
        reference, mean_c = control
    p = np.empty(n_genes, dtype=np.float64)
    width = max(1, min(config["de_gene_chunk"], config["max_rank_elements"] // (len(rows)+len(controls))))
    for start in range(0, n_genes, width):
        stop = min(start+width, n_genes)
        x = response[:, start:stop].toarray().astype(np.float64)
        block = reference[:, start:stop]
        c = np.asarray(block if isinstance(block, np.ndarray) else block.toarray(), dtype=np.float64)
        values = mannwhitneyu(x, c, axis=0, alternative="two-sided", method="asymptotic",
                              use_continuity=True).pvalue
        all_tied = (np.ptp(x, axis=0) == 0) & (np.ptp(c, axis=0) == 0) & (x[0] == c[0])
        p[start:stop] = np.where(all_tied, 1.0, values)
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite training/validation MWU p-values")
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        fc = np.expm1(mean_x) / np.expm1(mean_c)
        fc[(mean_x == 0) & (mean_c == 0)] = 1.0
        lfc = np.log2(fc)
    # PIE's own losses exclude fc<=0 or nonfinite fc for the LFC loss.
    return fc.astype(np.float32), bh_adjust(p).astype(np.float32), lfc, (mean_x-mean_c).astype(np.float32)


def read_dataset(path, key, task, fold=None, genes=None):
    import h5py
    import pandas as pd
    from scipy import sparse
    try:
        from anndata.io import read_elem
    except ImportError:
        from anndata.experimental import read_elem
    with h5py.File(path, "r") as handle:
        if read_elem(handle["uns/expression_state"]) != "log1p_normalized":
            raise ValueError("Expected prepared log1p_normalized input; no renormalization performed")
        obs, var = read_elem(handle["obs"]), read_elem(handle["var"])
        if not obs.index.is_unique or not var.index.is_unique:
            raise ValueError("Input cell/gene names must be unique")
        matrix = sparse.csr_matrix(read_elem(handle["X"]), dtype=np.float32)
        if task == "unseen_cell":
            stored = list(map(str, read_elem(handle[f"uns/benchmark/folds/{fold}/ordered_genes"])))
            if stored != genes:
                raise ValueError("Fold manifest and H5AD gene panel/order disagree")
            positions = var.index.get_indexer(genes)
            if (positions < 0).any():
                raise ValueError("Missing fold genes")
            matrix, var = matrix[:, positions], var.iloc[positions]
            obs["split"] = obs[f"split_fold_{fold}"].astype(str)
            if key == fold:
                expected = np.where(obs.is_control, "train", "test")
                if not np.array_equal(obs.split.to_numpy(), expected):
                    raise ValueError("Target fold must contain training controls and test perturbations only")
            elif obs.split.eq("test").any():
                raise ValueError("Source datasets cannot contain test cells")
        else:
            stored = list(map(str, read_elem(handle["uns/gene_panel/ordered_genes"])))
            if stored != list(map(str, var.index)):
                raise ValueError("H5AD ordered gene panel disagrees with X")
    if set(obs.dataset.astype(str)) != {key}:
        raise ValueError("Dataset identity mismatch")
    if not np.isfinite(matrix.data).all() or (matrix.data < 0).any():
        raise ValueError("Invalid log1p expression")
    return matrix, obs, pd.Index(var.index.astype(str))


def merge_fold_directories(work, dirs, split_files, test):
    """Replogle-Nadig is ONE donor dataset in the official within-dataset recipe.

    Keep that semantic even though the benchmark stores four input H5ADs. This
    avoids enabling the cross-dataset evidence-provenance branch accidentally.
    """
    from pie.data.preprocessed import PreprocessedDir, PreprocessedMeta
    from run_baseline.PIE.preparation import close_arrays, publish_metadata
    destination = work / "data/replogle_nadig"
    # A crash during publication can restart the merge without recomputing DE.
    if destination.exists():
        if destination.is_symlink() or destination.resolve().parent != (work / "data").resolve():
            raise ValueError("Unsafe merged staging path")
        shutil.rmtree(destination)
    destination.mkdir(parents=True)
    parts = [PreprocessedDir.open(Path(path)) for path in dirs]
    genes = parts[0].genes
    if any(part.genes != genes for part in parts):
        raise ValueError("Cross-cell inputs must have identical ordered fold panels")
    contexts = [c for part in parts for c in part.contexts]
    if len(contexts) != len(set(contexts)):
        raise ValueError("Cross-cell biological contexts are duplicated across input datasets")
    context_map = {c: i for i, c in enumerate(contexts)}
    perts = sorted({p for part in parts for p in part.perts})
    pert_map = {p: i for i, p in enumerate(perts)}
    arrays = {}
    n_rows = sum(part.meta.num_rows for part in parts)
    print(f"[Merge] streaming {n_rows} response rows to disk; no full-array concatenation", flush=True)
    for name, attr in (("fold_changes.npy", "fold_changes"), ("fdr.npy", "fdr"),
                       ("tested.npy", "tested"), ("lfc_true.npy", "lfc_true"), ("delta_p.npy", "delta_p")):
        arrays[name] = np.lib.format.open_memmap(destination / name, mode="w+", dtype=getattr(parts[0], attr).dtype,
                                                shape=(n_rows, len(genes)))
        offset = 0
        for part in parts:
            source = getattr(part, attr)
            for start in range(0, len(source), 256):
                arrays[name][offset+start:offset+start+min(256, len(source)-start)] = source[start:start+256]
            offset += part.meta.num_rows
    arrays["ctrl_means.npy"] = np.lib.format.open_memmap(
        destination / "ctrl_means.npy", mode="w+", dtype=np.float32, shape=(len(contexts), len(genes)))
    offset = 0
    for part in parts:
        arrays["ctrl_means.npy"][offset:offset+len(part.contexts)] = part.ctrl_means
        offset += len(part.contexts)
    arrays["ctx_ids.npy"] = np.asarray([context_map[c] for part in parts for c, p in part.row_keys()], dtype=np.int32)
    arrays["pert_ids.npy"] = np.asarray([pert_map[p] for part in parts for c, p in part.row_keys()], dtype=np.int32)
    offsets = np.cumsum([0] + [part.meta.num_rows for part in parts])
    for i, di in enumerate(test["dir_index"]):
        test["row_index"][i] += int(offsets[di])
        test["dir_index"][i] = 0
    for split, mapping in split_files.items():
        split_files[split] = {f"replogle_nadig.{key.partition('.')[2]}": values for key, values in mapping.items()}
    meta = PreprocessedMeta(format_version=1, dataset="replogle_nadig", genes=genes,
                            context_to_id=context_map, pert_to_id=pert_map, pert_ensembl={}, pert_kind="gene",
                            control_label="ctrl", num_rows=int(offsets[-1]), num_genes=len(genes),
                            num_contexts=len(contexts), num_perts=len(perts), controls_only=False,
                            tool_version="benchmark_response_labels_v2", array_sha256={})
    for name in ("ctx_ids.npy", "pert_ids.npy"):
        np.save(destination / name, arrays[name])
    publish_metadata(destination, meta, arrays)
    close_arrays(arrays)
    # Close the staging memory maps before deleting their files (Windows too).
    for part in parts:
        for array in part._arrays.values():
            array._mmap.close()
    del parts, arrays
    # The caller publishes prepared.json before deleting the completed parts.
    return [str(destination.resolve())]


def remove_staging_parts(work, keys):
    for ds in keys:
        staging = work / "data" / ds
        if staging.is_symlink() or staging.resolve().parent != (work / "data").resolve():
            raise ValueError("Unsafe per-dataset staging path")
        if staging.exists():
            shutil.rmtree(staging)


def prepare_job(work, key, task, args, config):
    from run_baseline.PIE.preparation import prepare_dataset
    folder = args.division_root / task
    fold = key if task == "unseen_cell" else None
    keys = CELL_KEYS if fold else (key,)
    genes = None
    if fold:
        manifest = json.loads((folder / f"fold_{fold}.json").read_text(encoding="utf-8"))
        genes = list(map(str, manifest["ordered_genes"]))
        if manifest["target_dataset"] != fold or len(genes) != len(set(genes)):
            raise ValueError("Invalid fold manifest")
    split_files = {s: {} for s in ("train", "val", "test")}
    test = {name: [] for name in ("truth", "n_cells", "condition", "batch", "dataset", "cell_line",
                                 "context", "dir_index", "row_index", "test_subgroup")}
    row_names = tuple(test)
    train_conditions, dirs, training_rows = set(), [], 0
    for di, ds in enumerate(keys):
        part = prepare_dataset(work, ds, key, task, args, config, genes, fold)
        path = work / "data" / ds
        dirs.append(str(path.resolve()))
        training_rows += part["training_rows"]
        train_conditions.update(part["train_conditions"])
        for split in split_files:
            split_files[split].update(part["split_files"][split])
        with np.load(path / "part_test.npz", allow_pickle=False) as archive:
            for name in row_names:
                values = archive[name]
                test[name].append(np.full(values.shape, di, dtype=np.int64) if name == "dir_index" else values)
            if ds == key:
                for name in ("gene_names", "control_mean", "n_control_cells", "control_dataset", "control_cell_line", "control_batch"):
                    test[name] = archive[name]
    row_names = ("truth", "n_cells", "condition", "batch", "dataset", "cell_line", "context",
                 "dir_index", "row_index", "test_subgroup")
    for name in row_names:
        test[name] = np.concatenate(test[name], axis=0)
    if fold:
        dirs = merge_fold_directories(work, dirs, split_files, test)
    for split, payload in split_files.items():
        if not payload:
            raise ValueError(f"Empty {split} response split")
        atomic_json(work / f"{split}.json", payload)
    numeric = {"n_cells", "dir_index", "row_index"}
    for name in ("truth", "n_cells", "condition", "batch", "dataset", "cell_line", "context",
                 "dir_index", "row_index", "test_subgroup"):
        test[name] = np.asarray(test[name], dtype=np.float32 if name == "truth" else np.int64 if name in numeric else str)
    test["train_conditions"] = np.asarray(sorted(train_conditions), dtype=str)
    atomic_npz(work / "test_plan.npz", test)
    result = {"dirs": dirs, "training_rows": training_rows,
              "dataset_weights": {"replogle_nadig": 1.0} if fold else {key: 1.0}}
    atomic_json(work / "prepared.json", result)
    if fold:
        remove_staging_parts(work, keys)
    return result
