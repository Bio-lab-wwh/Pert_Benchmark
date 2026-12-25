"""Official genetic biolord protocol: GO features, single-condition means, addition.

Fixed benchmark splits/pair manifests; epoch recovery; cellular NPZ and automatic
unified evaluation. The native genetic model uses unknown_attributes=False.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import pickle
import random
import sys
import traceback

from run_baseline.common import ROOT, configure_gpu
from run_baseline.adamson_batch import FOLDS as ADAMSON_FOLDS, TASK as ADAMSON_BATCH, prediction_pairs
from run_baseline.artifacts import atomic_json, atomic_npz, sha256
from run_baseline.biolord import backend

HERE = Path(__file__).resolve().parent
SINGLE_KEYS = ("adamson", "nan_gwas", "nan_rqc", "xu", "yao_kd", "yao_ko")


def configuration(path, key):
    payload = json.loads(path.read_text(encoding="utf-8"))
    profile = "norman" if key == "norman" else "single"
    return {**payload["common"], **payload[profile], "profile": profile}


def go_features(data, path, config):
    """GEARS directed top-(k+1) GO edges -> incoming neighbor-weight vectors."""
    import numpy as np
    import pandas as pd
    with path.open("rb") as stream:
        go = pickle.load(stream)
    ids = data.uns.get("prior_target_identifiers", {})
    aliases = dict(zip(ids.get("gene_name", []), ids.get("GO", [])))
    genes = sorted(str(g) for g in data.var_names if aliases.get(str(g), str(g)) in go)
    terms = {g: set(go[aliases.get(g, g)]) for g in genes}
    targets = sorted({g for c in data.obs.condition.astype(str) if c != "ctrl" for g in c.split("+")})
    if not set(targets) <= set(genes):
        raise ValueError(f"Missing GO targets: {sorted(set(targets) - set(genes))}")
    names = sorted(targets + ["ctrl"])
    incoming = np.zeros((len(names), len(genes)), dtype=np.float32)
    records = []
    for row, target in enumerate(names):
        if target == "ctrl":
            continue
        scores = []
        for source in genes:
            union = len(terms[source] | terms[target])
            score = len(terms[source] & terms[target]) / union if union else 0.
            if score > config["go_jaccard_threshold"]:
                scores.append((source, score))
        # nlargest keeps first occurrence at ties: sources are sorted as in the
        # custom GEARS perturbation universe used by the other benchmark adapters.
        frame = pd.DataFrame(scores, columns=["source", "importance"]).nlargest(config["go_k"] + 1, "importance")
        mapping = {g: i for i, g in enumerate(genes)}
        for source, weight in frame.itertuples(index=False, name=None):
            incoming[row, mapping[source]] = weight
            records.append((source, target, float(weight)))
    keep = incoming.sum(axis=0) > config["go_column_sum_threshold"]
    if not keep.any():
        raise ValueError("No GO feature columns survive the official threshold; inspect the prior/panel")
    features = incoming[:, keep]
    metadata = {"names": names, "feature_genes": [g for g, flag in zip(genes, keep) if flag],
                "n_go_nodes": len(genes), "n_edges": len(records),
                "column_sum_threshold": config["go_column_sum_threshold"]}
    print(f"[GO features] {len(genes)} background nodes; {features.shape[1]} retained columns; {len(targets)} targets", flush=True)
    return names, features, metadata


def condition_means(data, split):
    """Each pseudo-bulk row uses observations from its OWN partition only."""
    import numpy as np
    keep = data.obs.split.eq(split).to_numpy()
    conditions = data.obs.condition.astype(str)
    result = {}
    for condition in sorted(set(conditions[keep])):
        rows = np.flatnonzero(keep & conditions.eq(condition).to_numpy())
        result[condition] = np.asarray(data.X[rows].mean(axis=0)).ravel().astype(np.float32)
    return result


def should_step_scheduler(epoch, step_size):
    # Exact zero-based condition from biolordTrainingPlan.on_train_epoch_end.
    current_epoch = epoch - 1
    return current_epoch > 1 and current_epoch % step_size == 0


def update_early_stopping(metric, best, wait, config):
    if metric > best + config["early_stopping_min_delta"]:
        return metric, 0, False
    wait += 1
    return best, wait, wait >= config["early_stopping_patience"]


def epoch_batches(order, size, training):
    import numpy as np
    chunks = [order[start:start+size] for start in range(0, len(order), size)]
    # Ordered FCLayers retain their own default BatchNorm even when the decoder's
    # use_batch_norm=False; a training singleton must join the previous batch.
    if training and len(chunks) > 1 and len(chunks[-1]) == 1:
        chunks[-2] = np.concatenate([chunks[-2], chunks[-1]])
        chunks.pop()
    return chunks


def epoch_pass(module, expression, features, indices, config, device, optimizers=None):
    import numpy as np
    import torch
    training = optimizers is not None
    module.train(training)
    order = np.asarray(indices)
    if training:
        order = order[torch.randperm(len(order)).numpy()]
    totals = []
    for chosen in epoch_batches(order, config["batch_size"], training):
        x = torch.from_numpy(expression[chosen]).to(device)
        go = torch.from_numpy(features[chosen]).to(device)
        sample_ids = torch.as_tensor(chosen, device=device, dtype=torch.long)
        with torch.enable_grad() if training else torch.no_grad():
            if training:
                for opt in optimizers:
                    opt.zero_grad()
            generated, losses = backend.forward(module, x, sample_ids, go, config["ordered_attributes_key"])
            loss = losses["reconstruction_loss"] + module.unknown_attribute_penalty * losses["unknown_attribute_penalty_loss"]
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite biolord loss; previous checkpoint retained")
            if training:
                loss.backward()
                for opt in optimizers:
                    opt.step()
                totals.append({"loss": float(loss.detach())})
            else:
                mean_r2, var_r2 = module.r2_metric({"X": x}, generated)
                metric = float(np.nanmean([mean_r2, var_r2]))
                if not np.isfinite(metric):
                    raise ValueError("Undefined validation biolord_metric; inspect pseudo-bulk expression variance")
                totals.append({"loss": float(loss.detach()), "mean_r2": float(mean_r2),
                               "variance_r2": float(var_r2), "biolord_metric": metric})
    return {key: float(np.mean([item[key] for item in totals])) for key in totals[0]}


def gene_predictions(module, features, names, ctrl_mean, config, device):
    import numpy as np
    import torch
    module.eval()
    result = {}
    control_index = names.index("ctrl")
    with torch.no_grad():
        for start in range(0, len(names), config["batch_size"]):
            chosen = names[start:start+config["batch_size"]]
            x = torch.from_numpy(np.repeat(ctrl_mean[None, :], len(chosen), axis=0)).to(device)
            go = torch.from_numpy(features[start:start+len(chosen)]).to(device)
            indices = torch.full((len(chosen),), control_index, dtype=torch.long, device=device)
            generated, _ = backend.forward(module, x, indices, go, config["ordered_attributes_key"])
            predictions = generated["means"].cpu().numpy()
            if not np.isfinite(predictions).all():
                raise ValueError("Nonfinite predictions; checkpoint retained")
            for name, values in zip(chosen, predictions):
                result[name] = values
    return result


def compose_prediction(condition, learned, train_means):
    """Official Norman rule: empirical seen singles; learned unseen; A+B-ctrl."""
    if condition in train_means:
        return train_means[condition]
    genes = str(condition).split("+")
    if len(genes) == 1:
        return learned[genes[0]]
    if len(genes) != 2:
        raise ValueError("Only single/double perturbations supported")
    return (train_means.get(genes[0], learned[genes[0]])
            + train_means.get(genes[1], learned[genes[1]]) - train_means["ctrl"])


def export_predictions(data, pairs, predictions, output, provenance, config, task, prediction_epoch):
    import numpy as np
    rows = np.flatnonzero(data.obs.split.eq("test").to_numpy() & ~data.obs.is_control.to_numpy(dtype=bool))
    obs = data.obs.iloc[rows]
    pred_path, truth_path = output.with_name(f".{output.stem}.pred.npy"), output.with_name(f".{output.stem}.truth.npy")
    shape = (len(rows), data.n_vars)
    pred = np.lib.format.open_memmap(pred_path, mode="w+", dtype=np.float32, shape=shape)
    truth = np.lib.format.open_memmap(truth_path, mode="w+", dtype=np.float32, shape=shape)
    for start in range(0, len(rows), config["export_batch_size"]):
        end = min(len(rows), start+config["export_batch_size"])
        pred[start:end] = np.stack([predictions[str(c)] for c in obs.condition.iloc[start:end]])
        truth[start:end] = data.X[rows[start:end]].toarray()
    arrays = {"pred": pred, "truth": truth, "gene_names": data.var_names.to_numpy(dtype=str),
              "cell_ids": obs.index.to_numpy(dtype=str), "expression_scale": np.asarray("log1p_normalized"),
              "representation": np.asarray("cell"), "prediction_epoch": np.asarray(prediction_epoch),
              "train_conditions": np.asarray(sorted(set(data.obs.loc[data.obs.split.eq("train"), "condition"]) - {"ctrl"}), dtype=str),
              "provenance_json": np.asarray(json.dumps(provenance, sort_keys=True)),
              "control_cell_ids": pairs.set_index("target_cell_id").loc[obs.index, "control_cell_id"].to_numpy(dtype=str)}
    for key in ("condition", "batch", "dataset", "cell_line"):
        arrays[key] = obs[key].to_numpy(dtype=str)
    if task == "double_pert":
        arrays["test_subgroup"] = obs.test_subgroup.to_numpy(dtype=str)
    atomic_npz(output, arrays)
    del arrays, pred, truth
    pred_path.unlink(missing_ok=True)
    truth_path.unlink(missing_ok=True)


def cleanup(output, checkpoint):
    checkpoint.unlink(missing_ok=True)
    for path in checkpoint.parent.glob(f".{checkpoint.name}.*.tmp"):
        path.unlink(missing_ok=True)
    for name in (f".{output.stem}.pred.npy", f".{output.stem}.truth.npy"):
        output.with_name(name).unlink(missing_ok=True)


def run_dataset(key, task, args, config, physical_gpu):
    prediction_only = task == ADAMSON_BATCH
    import anndata as ad
    import numpy as np
    import torch
    from scipy import sparse
    from evaluate.evaluation import evaluate_npz
    folder = args.output_dir / task
    folder.mkdir(parents=True, exist_ok=True)
    source = args.division_root / task / f"{key}.h5ad"
    output, checkpoint = folder / f"{key}.npz", folder / f"{key}.resume.pt"
    log_path = folder / f"{key}.training.json"
    if output.exists():
        print(f"[Skip training] {output}; checking prediction output", flush=True)
        evaluate_npz(output, reference_h5ad=source, write_report=not prediction_only)
        cleanup(output, checkpoint)
        return
    if physical_gpu != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("Requested GPU unavailable; --gpu cpu explicitly selects CPU")
    device = torch.device("cpu" if physical_gpu == "cpu" else "cuda:0")
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config["seed"])
        torch.zeros(1, device=device)
        torch.cuda.synchronize()
    # Check dependency API before potentially expensive GO construction.
    backend.module_class()
    data = ad.read_h5ad(source)
    if data.uns.get("expression_state") != "log1p_normalized" or not data.obs_names.is_unique or not data.var_names.is_unique:
        raise ValueError("Expected normalized prepared H5AD with unique identifiers")
    data.X = sparse.csr_matrix(data.X, dtype=np.float32)
    data.layers.clear()
    pairs = prediction_pairs(data, args.pairs_dir / task / f"{key}.npz", task, key)
    wanted = set(data.obs_names[~data.obs.is_control.to_numpy(dtype=bool)])
    if len(pairs) != len(wanted) or set(pairs.target_cell_id) != wanted:
        raise ValueError("Shared manifest must cover every perturbed cell")
    provenance = {"model": "biolord", "dataset": key, "task": task, "config": config,
                  "torch_version": torch.__version__, "numpy_version": np.__version__,
                  "scvi_tools_version": importlib.metadata.version("scvi-tools"),
                  "input_sha256": sha256(source), "go_sha256": sha256(args.go),
                  "pair_signature": pairs.attrs["matching"]["pairs_signature"],
                  "code_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in [Path(__file__), HERE / "backend.py",
                      ROOT / "run_baseline/common.py", ROOT / "run_baseline/artifacts.py", ROOT / "run_baseline/match.py",
                      *sorted(backend.SOURCE.glob("*.py"))]}}
    signature = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False) if not prediction_only and checkpoint.exists() else None
    if saved is not None and saved["signature"] != signature:
        raise ValueError("Checkpoint data/config/code changed; use a different output directory")
    names, features, graph_info = go_features(data, args.go, config)
    mapping = {c: i for i, c in enumerate(names)}
    train_means, val_means = condition_means(data, "train"), condition_means(data, "val")
    if "ctrl" not in train_means:
        raise ValueError("No training controls")
    train_names = [c for c in train_means if "+" not in c]
    val_names = [c for c in val_means if "+" not in c and c != "ctrl"]
    if len(train_names) < 2:
        raise ValueError("Official genetic protocol needs training single perturbations plus ctrl")
    expression = np.zeros((len(names), data.n_vars), dtype=np.float32)
    for name in train_names:
        expression[mapping[name]] = train_means[name]
    for name in val_names:
        expression[mapping[name]] = val_means[name]
    train_indices = np.asarray([mapping[c] for c in train_names])
    val_indices = np.asarray([mapping[c] for c in val_names], dtype=int)
    print(f"[Pseudo-bulk] train singles+ctrl={len(train_names)}; val singles={len(val_names)}; training combinations excluded per official protocol", flush=True)
    if not len(val_names):
        print("[Validation] No single-gene validation conditions; no validation resplit; train to max_epochs without early stopping.", flush=True)
    module = backend.build(data.n_vars, len(names), features.shape[1], config, device)
    optimizers, schedulers = backend.optimizers_and_schedulers(module, config)
    history, start, completed, prediction_epoch = [], 1, False, 0
    best, best_epoch, wait = -float("inf"), None, 0
    if saved is not None:
        module.load_state_dict(saved["model"])
        for opt, state in zip(optimizers, saved["optimizers"]):
            opt.load_state_dict(state)
        for sched, state in zip(schedulers, saved["schedulers"]):
            sched.load_state_dict(state)
        history, start = saved["history"], saved["epoch"] + 1
        best, best_epoch, wait = saved["best"], saved["best_epoch"], saved["wait"]
        completed, prediction_epoch = saved["completed"], saved["epoch"]
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        del saved
        print(f"[Resume] {key}: next epoch={start}; training_complete={completed}", flush=True)
    if not completed:
        for epoch in range(start, config["max_epochs"] + 1):
            train = epoch_pass(module, expression, features, train_indices, config, device, optimizers)
            if should_step_scheduler(epoch, config["step_size_lr"]):
                for scheduler in schedulers:
                    scheduler.step()
            val, stop = None, False
            if len(val_names) and epoch % config["effective_check_val_every_n_epoch"] == 0:
                val = epoch_pass(module, expression, features, val_indices, config, device)
                previous = best
                best, wait, stop = update_early_stopping(val["biolord_metric"], best, wait, config)
                if best > previous:
                    best_epoch = epoch
                stop = stop and config["early_stopping"]
            completed, prediction_epoch = stop or epoch == config["max_epochs"], epoch
            history.append({"epoch": epoch, "train": train, "validation": val,
                            "optimizer_lrs": [opt.param_groups[0]["lr"] for opt in optimizers], "wait": wait})
            if not prediction_only:
                payload = {"signature": signature, "epoch": epoch, "completed": completed,
                           "model": module.state_dict(), "optimizers": [opt.state_dict() for opt in optimizers],
                           "schedulers": [sched.state_dict() for sched in schedulers], "history": history,
                           "best": best, "best_epoch": best_epoch, "wait": wait,
                           "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                           "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else []}
                temp = checkpoint.with_name(f".{checkpoint.name}.{os.getpid()}.tmp")
                try:
                    torch.save(payload, temp)
                    os.replace(temp, checkpoint)
                finally:
                    temp.unlink(missing_ok=True)
                del payload
                log = {"provenance": provenance, "graph": graph_info, "history": history,
                       "best_validation_epoch": best_epoch, "best_validation_metric": best if best_epoch is not None else None,
                       "prediction_epoch": prediction_epoch, "training_complete": completed,
                       "n_training_pseudobulks": len(train_names), "n_validation_pseudobulks": len(val_names)}
                atomic_json(log_path, log)
            print(f"[{key}] epoch={epoch}/{config['max_epochs']} train={train} val={val} wait={wait}", flush=True)
            if stop:
                break
    if not prediction_only:
        atomic_json(log_path, {"provenance": provenance, "graph": graph_info, "history": history,
                               "best_validation_epoch": best_epoch, "best_validation_metric": best if best_epoch is not None else None,
                               "prediction_epoch": prediction_epoch, "training_complete": True,
                               "n_training_pseudobulks": len(train_names), "n_validation_pseudobulks": len(val_names)})
    learned = gene_predictions(module, features, names, train_means["ctrl"], config, device)
    tests = set(data.obs.loc[data.obs.split.eq("test") & ~data.obs.is_control, "condition"].astype(str))
    predictions = {c: compose_prediction(c, learned, train_means) for c in tests}
    export_predictions(data, pairs, predictions, output, provenance, config, task, prediction_epoch)
    evaluate_npz(output, reference_h5ad=source, write_report=not prediction_only)
    cleanup(output, checkpoint)
    print(f"[Complete] {key}: {output}", flush=True)


def main(task):
    parser = argparse.ArgumentParser(description=f"biolord {task}: official GO/pseudo-bulk genetic protocol, epoch recovery")
    parser.add_argument("--gpu", help="Physical GPU index or cpu; default run_baseline/runtime.json")
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--division-root", type=Path, default=ROOT / "divide/result")
    parser.add_argument("--output-dir", type=Path, default=HERE / "result")
    parser.add_argument("--pairs-dir", type=Path, default=ROOT / "run_baseline/pairs")
    parser.add_argument("--go", type=Path, default=ROOT / "baseline_priori/go/gene2go_all.pkl")
    choices = ADAMSON_FOLDS if task == ADAMSON_BATCH else (SINGLE_KEYS if task == "unseen_pert" else ("norman",))
    parser.add_argument("--datasets", nargs="+", choices=choices, default=list(choices))
    args = parser.parse_args()
    gpu = configure_gpu(args.gpu)
    failed = []
    for key in args.datasets:
        config = configuration(args.config, key)
        if config["unknown_attributes"] or config["model_selection"] != "terminal_epoch" or config["gene_likelihood"] != "normal":
            raise ValueError("Preserve official genetic configuration: unknown_attributes=False, normal likelihood, terminal weights")
        if config["max_epochs"] < 1 or config["batch_size"] < 1 or config["num_workers"] != 0:
            raise ValueError("Positive epochs/batch size and num_workers=0 required")
        print(f"\n[Dataset] {key}, profile={config['profile']}, max_epochs={config['max_epochs']}", flush=True)
        try:
            run_dataset(key, task, args, config, gpu)
        except Exception:
            failed.append(key)
            traceback.print_exc()
        finally:
            gc.collect()
            if "torch" in sys.modules and sys.modules["torch"].cuda.is_available():
                sys.modules["torch"].cuda.empty_cache()
    if failed:
        raise SystemExit(f"Failed datasets (rerun the same command to resume): {', '.join(failed)}")
