"""Fixed-split TxPert benchmark training, resumable epochs and unified NPZ evaluation.

The official repository supplies inference recipes but no fit/early-stop recipe.
Architecture, mean controls, AdamW defaults and seed follow the public GAT code.
The 100-epoch budget and validation-PCC checkpoint selection are adapter settings.
No test metrics are used during fitting. Successful runs retain only NPZ + metrics.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import traceback

from run_baseline.common import ROOT, configure_gpu
from run_baseline.adamson_batch import FOLDS as ADAMSON_FOLDS, TASK as ADAMSON_BATCH, validate_fold
from run_baseline.artifacts import atomic_json, atomic_npz, sha256
from run_baseline.TxPert.backend import UPSTREAM, resolve_prior

HERE = Path(__file__).resolve().parent
SINGLE_KEYS = ("adamson", "nan_gwas", "nan_rqc", "xu", "yao_kd", "yao_ko")
CELL_KEYS = ("replogle_k562", "replogle_rpe1", "nadig_hepg2", "nadig_jurkat")


def validate_config(config):
    for name in ("epochs", "batch_size", "test_batch_size", "graph_top_k"):
        if type(config[name]) is not int or config[name] <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if config["batch_size"] < 2 or config["num_workers"] != 0:
        raise ValueError("BatchNorm requires batch_size >= 2; num_workers must be 0")
    if config["control_mode"] != "batch_mean":
        raise ValueError("The official GAT recipes use batch_mean controls")
    if config["model_selection"] not in {"best_validation_pcc", "last_epoch"}:
        raise ValueError("Unsupported model_selection")
    if config["graph"] not in {"auto", "string", "official_go", "provided_go"}:
        raise ValueError("Unsupported graph")
    patience = config["early_stopping_patience"]
    if patience is not None and (type(patience) is not int or patience < 1):
        raise ValueError("early_stopping_patience must be null or a positive integer")
    if patience is not None and config["model_selection"] != "best_validation_pcc":
        raise ValueError("Early stopping requires best_validation_pcc selection")
    import math
    if not math.isfinite(config["lr"]) or config["lr"] <= 0:
        raise ValueError("lr must be finite and positive")
    if not math.isfinite(config["weight_decay"]) or config["weight_decay"] < 0:
        raise ValueError("weight_decay must be finite and nonnegative")


def input_files(key, task, args):
    folder = args.division_root / task
    if task == "unseen_cell":
        return [folder / f"{k}.h5ad" for k in CELL_KEYS] + [folder / f"fold_{key}.json"]
    return [folder / f"{key}.h5ad"]


def provenance_for(key, task, args, config, prior):
    recipe = "config-x-cell-gat.yaml" if task == "unseen_cell" else "config-gat.yaml"
    files = input_files(key, task, args)
    code = [*sorted(p for p in HERE.glob("*.py") if not p.name.startswith("test_")), ROOT / "run_baseline/artifacts.py",
            ROOT / "run_baseline/common.py", ROOT / "divide/_common.py",
            *sorted((UPSTREAM / "gspp").rglob("*.py")), UPSTREAM / "configs" / recipe]
    result = {"task": task, "dataset_or_fold": key, "config": config,
              "inputs": {p.name: sha256(p) for p in files},
              "prior_kind": prior[0], "prior_sha256": sha256(prior[1]),
              "annotation_sha256": sha256(args.gene_annotation),
              "vocabulary_sha256": sha256(UPSTREAM / "data/gears_gene_set.csv"),
              "code_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in code},
              "training_policy": {
                  "official": "GAT recipe architecture, seed=1, batch_size=64, batch-mean controls; AdamW lr=0.001 weight_decay=0, no scheduler",
                  "adapter": "prepared splits/CP10k panel retained; epoch budget and checkpoint selection configurable; no test evaluation during fit",
                  "early_stopping": "not published in public training recipe; disabled by default",
                  "validation": "batch-centered condition-macro Pearson delta on prepared validation cells"}}
    signature = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    return result, signature


def load_data(key, task, args):
    import anndata as ad
    import h5py
    import numpy as np
    from scipy import sparse
    try:
        from anndata.io import read_elem
    except ImportError:
        from anndata.experimental import read_elem

    def read_expression(path, genes=None):
        # read_h5ad(backed='r') can still materialize layers['counts'].
        # Read just X and the required annotations directly from the H5AD.
        with h5py.File(path, "r") as handle:
            if read_elem(handle["uns/expression_state"]) != "log1p_normalized":
                raise ValueError(f"Expected prepared log1p_normalized H5AD: {path}")
            obs, var = read_elem(handle["obs"]), read_elem(handle["var"])
            if not var.index.is_unique:
                raise ValueError("Source gene names must be unique")
            matrix = sparse.csr_matrix(read_elem(handle["X"]), dtype=np.float32)
            stored = None
            if genes is not None:
                stored = list(map(str, read_elem(handle[f"uns/benchmark/folds/{key}/ordered_genes"])))
                positions = var.index.get_indexer(genes)
                if (positions < 0).any():
                    raise ValueError("Fold panel is absent from a source dataset")
                matrix, var = matrix[:, positions], var.loc[genes]
        return ad.AnnData(X=matrix, obs=obs, var=var), stored

    files = input_files(key, task, args)
    if task == "unseen_cell":
        manifest = json.loads(files[-1].read_text(encoding="utf-8"))
        genes = list(map(str, manifest["ordered_genes"]))
        if manifest["target_dataset"] != key or len(genes) != len(set(genes)):
            raise ValueError("Invalid fold manifest")
        parts = []
        for dataset, path in zip(CELL_KEYS, files):
            part, stored = read_expression(path, genes)
            if stored != genes:
                raise ValueError("Fold manifest and H5AD gene order disagree")
            if set(part.obs.dataset.astype(str)) != {dataset}:
                raise ValueError("Source dataset identity mismatch")
            part.obs["split"] = part.obs[f"split_fold_{key}"].astype(str)
            target = part.obs.is_control.to_numpy(dtype=bool)
            if dataset == key and not np.all(part.obs.split.to_numpy() == np.where(target, "train", "test")):
                raise ValueError("Target perturbations must all be test; target controls must be train")
            if dataset != key and part.obs.split.eq("test").any():
                raise ValueError("Only the target cell line may enter test")
            parts.append(part)
        data = ad.concat(parts, join="inner", merge="same", uns_merge="same")
    else:
        data, _ = read_expression(files[0])
    if not data.obs_names.is_unique or not data.var_names.is_unique:
        raise ValueError("Cell and gene identifiers must be unique")
    if not np.isfinite(data.X.data).all() or (data.X.data < 0).any():
        raise ValueError("Invalid prepared expression")
    ctrl = data.obs.is_control.to_numpy(dtype=bool)
    if not np.array_equal(ctrl, data.obs.condition.astype(str).eq("ctrl")):
        raise ValueError("Inconsistent control annotations")
    if task == ADAMSON_BATCH:
        validate_fold(data.obs, key)
    elif not data.obs.loc[ctrl, "split"].eq("train").all():
        raise ValueError("All control reference cells must belong to training")
    if not set(data.obs.split.astype(str)) <= {"train", "val", "test"}:
        raise ValueError("Invalid split labels")
    return data


def control_references(data, *, allow_test_controls=False):
    """Use complete same-batch pools, including test references when enabled."""
    import numpy as np
    frame = data.obs
    columns = ["dataset", "cell_line", "batch"]
    keys = [tuple(map(str, row)) for row in frame[columns].itertuples(index=False, name=None)]
    pool_rows = {}
    splits = ("train", "test") if allow_test_controls else ("train",)
    for i in np.flatnonzero(frame.is_control.to_numpy(dtype=bool) & frame.split.isin(splits).to_numpy()):
        pool_rows.setdefault(keys[i], []).append(i)
    pools = sorted(pool_rows)
    lookup = {key: i for i, key in enumerate(pools)}
    missing = set(keys) - set(lookup)
    if missing:
        raise ValueError(f"No eligible controls in same dataset/cell line/batch: {sorted(missing)}")
    means = np.stack([np.asarray(data.X[pool_rows[key]].mean(axis=0)).ravel() for key in pools]).astype(np.float32)
    counts = np.asarray([len(pool_rows[key]) for key in pools], dtype=np.int64)
    return pools, means, counts, np.asarray([lookup[k] for k in keys], dtype=np.int64)


def epoch_batches(n, size, shuffle):
    """Merge a singleton last training batch so BatchNorm sees every cell."""
    import torch
    order = torch.randperm(n).tolist() if shuffle else list(range(n))
    batches = [order[i:i+size] for i in range(0, n, size)]
    if shuffle and len(batches) > 1 and len(batches[-1]) == 1:
        batches[-2].extend(batches.pop())
    return batches


def iter_batches(data, rows, mean_controls, pool_index, pert2id, size, device, shuffle=False):
    import numpy as np
    import torch
    for offsets in epoch_batches(len(rows), size, shuffle):
        selected = rows[np.asarray(offsets)]
        control = torch.from_numpy(mean_controls[pool_index[selected]]).to(device)
        truth = torch.from_numpy(data.X[selected].toarray()).to(device)
        ids = []
        for condition in data.obs.condition.iloc[selected].astype(str):
            # Match official GENE+ctrl singles, GENE1+GENE2 doubles and ctrl=-1.
            genes = condition.split("+")
            values = [pert2id[g] for g in genes]
            if condition != "ctrl" and len(genes) == 1:
                values.append(-1)
            ids.append(values)
        yield selected, control, truth, ids


def validation(model, data, rows, means, pool_index, pert2id, config, device):
    import numpy as np
    import torch
    model.eval()
    groups = {}
    squared_error, cells = 0.0, 0
    with torch.no_grad():
        for selected, control, truth, ids in iter_batches(
                data, rows, means, pool_index, pert2id, config["test_batch_size"], device):
            pred = model(control, ids, None)[0]
            if not torch.isfinite(pred).all():
                raise ValueError("Nonfinite validation predictions")
            squared_error += float(torch.square(pred - truth).mean()) * len(selected)
            cells += len(selected)
            p = pred.cpu().numpy().astype(np.float64)
            t = truth.cpu().numpy().astype(np.float64)
            for j, row in enumerate(selected):
                obs = data.obs.iloc[row]
                key = (str(obs.dataset), str(obs.cell_line), str(obs.condition))
                if key not in groups:
                    groups[key] = [np.zeros(data.n_vars), np.zeros(data.n_vars), 0]
                groups[key][0] += p[j] - means[pool_index[row]]
                groups[key][1] += t[j] - means[pool_index[row]]
                groups[key][2] += 1
    scores = []
    for p, t, n in groups.values():
        p, t = p/n, t/n
        p, t = p - p.mean(), t - t.mean()
        denominator = np.linalg.norm(p) * np.linalg.norm(t)
        if denominator > 0:
            scores.append(float(np.clip(np.dot(p, t) / denominator, -1, 1)))
    return {"expression_mse": squared_error / cells,
            "pcc_delta": float(np.mean(scores)) if scores else None,
            "n_valid_conditions": len(scores), "n_conditions": len(groups)}


def save_checkpoint(path, state):
    import torch
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(state, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def cleanup_temporary(folder, key):
    # Explicit filenames only; no recursive cleanup or shared-prior deletion.
    for suffix in ("resume.pt", "training.json"):
        (folder / f"{key}.{suffix}").unlink(missing_ok=True)
    for name in (f".{key}.pred.npy", f".{key}.truth.npy"):
        (folder / name).unlink(missing_ok=True)


def run_dataset(key, task, args, config, physical_gpu):
    prediction_only = task == ADAMSON_BATCH
    import numpy as np
    from evaluate.evaluation import evaluate_npz
    prior = resolve_prior(args, config)
    provenance, signature = provenance_for(key, task, args, config, prior)
    folder = args.output_dir / task
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"{key}.npz"
    checkpoint = folder / f"{key}.resume.pt"
    log_path = folder / f"{key}.training.json"
    reference = args.division_root / task / f"{key}.h5ad"
    fold = key if task == "unseen_cell" else None
    if output.exists():
        with np.load(output, allow_pickle=False) as saved:
            if str(saved["signature"].item()) != signature:
                raise ValueError("Existing NPZ has different inputs/config/code; use another --output-dir")
        evaluate_npz(output, reference_h5ad=reference, fold=fold, write_report=not prediction_only)
        cleanup_temporary(folder, key)
        print(f"[Complete/skip] {key}: existing NPZ verified", flush=True)
        return
    import torch
    from run_baseline.TxPert.backend import build_model
    if physical_gpu != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("Requested GPU unavailable; --gpu cpu is available for small smoke tests")
    device = torch.device("cpu" if physical_gpu == "cpu" else "cuda:0")
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config["seed"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    data = load_data(key, task, args)
    pools, means, counts, pool_index = control_references(data, allow_test_controls=prediction_only)
    rows = {split: np.flatnonzero((data.obs.split.eq(split) &
            (True if split == "train" else ~data.obs.is_control)).to_numpy())
            for split in ("train", "val", "test")}
    if len(rows["train"]) < 2 or any(not len(rows[s]) for s in ("val", "test")):
        raise ValueError("At least 2 training cells and nonempty validation/test splits required")
    model, pert2id, graph_info = build_model(data, task, args, config, prior, device)
    # Exact public PertPredictor.configure_optimizers defaults; no LR scheduler.
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                  lr=config["lr"], weight_decay=config["weight_decay"])
    start, history, best_score, best_epoch, best_model, bad_epochs = 1, [], None, None, None, 0
    stopped = False
    if not prediction_only and checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if state["signature"] != signature:
            raise ValueError("Resume data/config/code changed; use another --output-dir")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start, history = state["epoch"] + 1, state["history"]
        best_score, best_epoch, best_model = state["best_score"], state["best_epoch"], state["best_model"]
        bad_epochs, stopped = state["bad_epochs"], state["stopped"]
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        del state
        print(f"[Resume] {key}: epoch {start}", flush=True)
    for epoch in range(start, config["epochs"] + 1):
        if stopped:
            break
        model.train()
        total, n = 0.0, 0
        for selected, control, truth, ids in iter_batches(data, rows["train"], means,
                pool_index, pert2id, config["batch_size"], device, shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            pred, mu, log_var = model(control, ids, None)
            loss, _ = model.loss(pred, mu, log_var, truth)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss; last complete epoch retained")
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(selected)
            n += len(selected)
        val = validation(model, data, rows["val"], means, pool_index, pert2id, config, device)
        score = val["pcc_delta"]
        improved = score is not None and (best_score is None or score > best_score)
        if improved:
            best_score, best_epoch, bad_epochs = score, epoch, 0
            if config["model_selection"] == "best_validation_pcc":
                best_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
        patience = config["early_stopping_patience"]
        stopped = patience is not None and bad_epochs >= patience
        history.append({"epoch": epoch, "train_loss": total/n, "validation": val})
        if not prediction_only:
            state = {"signature": signature, "epoch": epoch, "model": model.state_dict(),
                     "optimizer": optimizer.state_dict(), "history": history,
                     "best_model": best_model, "best_score": best_score, "best_epoch": best_epoch,
                     "bad_epochs": bad_epochs, "stopped": stopped,
                     "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                     "torch_rng": torch.get_rng_state(),
                     "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else []}
            save_checkpoint(checkpoint, state)
            del state
            atomic_json(log_path, {"provenance": provenance, "history": history, "graph": graph_info})
        print(f"[{key}] epoch {epoch}/{config['epochs']}: loss={total/n:.6f}; val={val}", flush=True)
    if config["model_selection"] == "best_validation_pcc":
        if best_model is None:
            raise ValueError("All validation PCCs undefined; checkpoint retained. Inspect validation data.")
        model.load_state_dict(best_model)
        selected_epoch = best_epoch
    else:
        selected_epoch = history[-1]["epoch"]
    provenance = deepcopy(provenance)
    provenance.update(graph=graph_info, history=history, selected_epoch=selected_epoch,
                      epochs_completed=history[-1]["epoch"], early_stopped=stopped)
    pred_path, truth_path = folder / f".{key}.pred.npy", folder / f".{key}.truth.npy"
    shape = (len(rows["test"]), data.n_vars)
    pred = np.lib.format.open_memmap(pred_path, mode="w+", dtype=np.float32, shape=shape)
    truth = np.lib.format.open_memmap(truth_path, mode="w+", dtype=np.float32, shape=shape)
    try:
        model.eval()
        cursor = 0
        with torch.no_grad():
            for selected, control, target, ids in iter_batches(data, rows["test"], means,
                    pool_index, pert2id, config["test_batch_size"], device):
                values = model(control, ids, None)[0].cpu().numpy()
                if not np.isfinite(values).all():
                    raise ValueError("Nonfinite test prediction; checkpoint retained")
                n = len(selected)
                pred[cursor:cursor+n], truth[cursor:cursor+n] = values, target.cpu().numpy()
                cursor += n
        if cursor != shape[0]:
            raise ValueError("Test row count mismatch")
        obs = data.obs.iloc[rows["test"]]
        used = sorted(set(pool_index[rows["test"]]))
        arrays = {"pred": pred, "truth": truth, "gene_names": data.var_names.to_numpy(dtype=str),
                  "expression_scale": np.asarray("log1p_normalized"), "representation": np.asarray("cell"),
                  "cell_ids": obs.index.to_numpy(dtype=str), "signature": np.asarray(signature),
                  "train_conditions": np.asarray(sorted(set(data.obs.loc[data.obs.split.eq("train"), "condition"].astype(str)) - {"ctrl"}), dtype=str),
                  "provenance_json": np.asarray(json.dumps(provenance, sort_keys=True)),
                  "control_mean": means[used], "n_control_cells": counts[used]}
        for col in ("condition", "batch", "dataset", "cell_line"):
            arrays[col] = obs[col].to_numpy(dtype=str)
        for j, col in enumerate(("control_dataset", "control_cell_line", "control_batch")):
            arrays[col] = np.asarray([pools[i][j] for i in used], dtype=str)
        if task == "double_pert":
            arrays["test_subgroup"] = obs.test_subgroup.to_numpy(dtype=str)
        if fold is not None:
            arrays["fold"] = np.asarray(fold)
        atomic_npz(output, arrays)
        del arrays
    finally:
        pred._mmap.close()
        truth._mmap.close()
        pred_path.unlink(missing_ok=True)
        truth_path.unlink(missing_ok=True)
    evaluate_npz(output, reference_h5ad=reference, fold=fold, write_report=not prediction_only)
    cleanup_temporary(folder, key)
    print(f"[Complete] {key}: {output}", flush=True)


def main(task):
    parser = argparse.ArgumentParser(description=f"TxPert {task}: fixed splits, official GAT and priors")
    parser.add_argument("--gpu", help="Physical GPU index or cpu; default run_baseline/runtime.json")
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--division-root", type=Path, default=ROOT / "divide/result")
    parser.add_argument("--output-dir", type=Path, default=HERE / "result")
    parser.add_argument("--graph-root", type=Path, default=UPSTREAM / "data/graphs")
    parser.add_argument("--go", type=Path, default=ROOT / "baseline_priori/go/gene2go_all.pkl")
    parser.add_argument("--gene-annotation", type=Path,
                        default=ROOT / "baseline_priori/gene_annotations/hgnc_complete_set.txt")
    choices = CELL_KEYS if task == "unseen_cell" else SINGLE_KEYS if task == "unseen_pert" else ("norman",)
    if task == ADAMSON_BATCH:
        choices = ADAMSON_FOLDS
    parser.add_argument("--datasets", nargs="+", choices=choices, default=list(choices),
                        help="Defaults to all datasets/folds, run sequentially")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    validate_config(config)
    gpu = configure_gpu(args.gpu)
    sys.path.insert(0, str(UPSTREAM))
    failed = []
    for key in args.datasets:
        try:
            run_dataset(key, task, args, config, gpu)
        except Exception:
            failed.append(key)
            traceback.print_exc()
        finally:
            gc.collect()
            if "torch" in sys.modules:
                sys.modules["torch"].cuda.empty_cache()
    if failed:
        raise SystemExit(f"Failed datasets/folds (rerun the same command to resume): {', '.join(failed)}")
