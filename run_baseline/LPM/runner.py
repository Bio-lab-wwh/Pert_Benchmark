"""LPM with fixed GenePT target vectors and native PRC mean prediction."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import traceback

from run_baseline.common import ROOT, configure_gpu
from run_baseline.adamson_batch import FOLDS as ADAMSON_FOLDS, TASK as ADAMSON_BATCH, prediction_pairs
from run_baseline.artifacts import atomic_json, atomic_npz, sha256
from run_baseline.LPM import backend
from run_baseline.scouter import runner as scouter

HERE = Path(__file__).resolve().parent
SINGLE_KEYS = ("adamson", "nan_gwas", "nan_rqc", "xu", "yao_kd", "yao_ko")


def context_labels(obs):
    import numpy as np
    return np.asarray([json.dumps([str(d), str(c)], separators=(",", ":"))
                       for d, c in zip(obs.dataset, obs.cell_line)], dtype=str)


def aggregate_means(data, split):
    """Official default mean_aggregation: group within context/condition/split.

    Preserve the prepared expression scale and panel. Test target names are
    used only for fixed GenePT lookup, and test expression is kept for scoring.
    """
    import numpy as np
    import pandas as pd
    keep = data.obs.split.eq(split).to_numpy(copy=True)
    if split != "train":
        keep &= ~data.obs.is_control.to_numpy(dtype=bool)
    rows = np.flatnonzero(keep)
    frame = pd.DataFrame({"context": context_labels(data.obs)[rows],
                          "condition": data.obs.condition.astype(str).to_numpy()[rows], "row": rows})
    keys, means = [], []
    for key, group in frame.groupby(["context", "condition"], sort=True, observed=True):
        keys.append(tuple(map(str, key)))
        means.append(np.asarray(data.X[group.row.to_numpy()].mean(axis=0)).ravel().astype(np.float32))
    return keys, np.stack(means) if means else np.empty((0, data.n_vars), dtype=np.float32)


def perturbation_targets(keys):
    return {gene for _, condition in keys if condition != "ctrl" for gene in condition.split("+")}


def encode_keys(keys, vocab):
    import numpy as np
    context_codes = {symbol: i for i, symbol in enumerate(vocab["context_symbols"])}
    perturb_codes = {symbol: i for i, symbol in enumerate(vocab["perturb_symbols"])}
    missing_contexts = sorted({ctx for ctx, _ in keys} - context_codes.keys())
    if missing_contexts:
        raise ValueError(f"LPM requires previously observed contexts: {missing_contexts}")
    missing_targets = sorted(perturbation_targets(keys) - perturb_codes.keys())
    if missing_targets:
        raise ValueError(f"Missing GenePT vectors for perturbation targets: {missing_targets}")
    return (np.asarray([context_codes[ctx] for ctx, _ in keys], dtype=np.int64),
            [[perturb_codes[gene] for gene in condition.split("+")] for _, condition in keys])


def pack_prc(flat_indices, keys, vocab, context_codes, perturb_codes, values=None):
    """Readout-major long-table order, as native Polars unpivot()."""
    import numpy as np
    import torch
    indices = np.asarray(flat_indices, dtype=np.int64)
    n_conditions = len(keys)
    condition = indices % n_conditions
    readout = indices // n_conditions
    bags = [perturb_codes[int(i)] for i in condition]
    lengths = np.asarray([len(bag) for bag in bags], dtype=np.int64)
    offsets = np.concatenate([np.zeros(1, dtype=np.int64), lengths.cumsum()[:-1]])
    result = {"context": torch.from_numpy(context_codes[condition]),
              "readout": torch.from_numpy(readout),
              "perturbation_flat": torch.as_tensor([code for bag in bags for code in bag], dtype=torch.long),
              "perturbation_offset": torch.from_numpy(offsets)}
    if values is not None:
        result["value"] = torch.from_numpy(values[condition, readout])
    return result


def make_loader(keys, means, genes, vocab, config, training):
    import numpy as np
    import torch
    from torch.utils.data import Dataset, DataLoader, RandomSampler, SequentialSampler, BatchSampler
    positions = {str(g): i for i, g in enumerate(genes)}
    # Training/validation matrices have native sorted readout order.
    values = np.ascontiguousarray(means[:, [positions[g] for g in vocab["readout_symbols"]]])
    contexts, perts = encode_keys(keys, vocab)

    class PRC(Dataset):
        def __len__(self):
            return len(keys)*len(genes)

        def __getitem__(self, indices):
            return pack_prc(indices, keys, vocab, contexts, perts, values)

    dataset = PRC()
    generator = torch.Generator().manual_seed(config["seed"])
    sampler = RandomSampler(dataset, generator=generator) if training else SequentialSampler(dataset)
    batches = BatchSampler(sampler, config["batch_size" if training else "validation_batch_size"], drop_last=False)
    # Match native InMemoryPlibData: the sampler yields whole index batches to
    # __getitem__, and the outer DataLoader collates its sole element unchanged.
    loader = DataLoader(dataset, sampler=batches, batch_size=1, num_workers=config["num_workers"],
                        pin_memory=config["pin_memory"], collate_fn=lambda batch: batch[0])
    return loader, generator


def epoch_pass(model, loader, device, config, optimizer=None):
    import torch
    training = optimizer is not None
    model.train(training)
    squared, count = 0., 0
    for step, batch in enumerate(loader, 1):
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with torch.enable_grad() if training else torch.no_grad():
            if training:
                optimizer.zero_grad()
                loss = model.training_step(batch, step-1)
                # Native buffers are only for epoch RMSE. Accumulate the same
                # statistic without retaining a full long-table loss vector.
                model.training_step_outputs.clear()
            else:
                loss = model.loss(model(batch), batch["value"].unsqueeze(-1)).mean()
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite LPM loss; previous epoch checkpoint retained")
            if training:
                loss.backward()
                optimizer.step()
        n = len(batch["value"])
        squared += float(loss.detach())*n
        count += n
        if training and step % config["log_interval"] == 0:
            print(f"  train PRC batch={step}/{len(loader)} rmse={(squared/count)**.5:.6f}", flush=True)
    if not count:
        raise ValueError("Empty LPM PRC loader")
    return {"mse": squared/count, "rmse": (squared/count)**.5, "n_prc_rows": count}


def predict_conditions(model, keys, genes, vocab, config, device):
    import numpy as np
    import torch
    contexts, perts = encode_keys(keys, vocab)
    size = len(keys)*len(genes)
    # Long-table storage is gene-major; reshape back to condition x gene.
    predictions = np.empty((len(genes), len(keys)), dtype=np.float32)
    flattened = predictions.reshape(-1)
    model.eval()
    with torch.no_grad():
        for start in range(0, size, config["prediction_batch_size"]):
            end = min(size, start+config["prediction_batch_size"])
            batch = pack_prc(np.arange(start, end), keys, vocab, contexts, perts)
            batch = {k: v.to(device) for k, v in batch.items()}
            values = model(batch).flatten().cpu().numpy()
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite LPM predictions; checkpoint retained")
            flattened[start:end] = values
    sorted_positions = {g: i for i, g in enumerate(vocab["readout_symbols"])}
    order = [sorted_positions[str(g)] for g in genes]
    return {key: predictions[order, i] for i, key in enumerate(keys)}


def export_predictions(data, pairs, predictions, output, provenance):
    import numpy as np
    rows = np.flatnonzero(data.obs.split.eq("test").to_numpy() & ~data.obs.is_control.to_numpy(dtype=bool))
    obs = data.obs.iloc[rows]
    contexts = context_labels(obs)
    pred_path = output.with_name(f".{output.stem}.pred.npy")
    truth_path = output.with_name(f".{output.stem}.truth.npy")
    pred = np.lib.format.open_memmap(pred_path, mode="w+", dtype=np.float32, shape=(len(rows), data.n_vars))
    truth = np.lib.format.open_memmap(truth_path, mode="w+", dtype=np.float32, shape=pred.shape)
    for start in range(0, len(rows), 1024):
        end = min(len(rows), start+1024)
        pred[start:end] = np.stack([predictions[(ctx, str(c))] for ctx, c in
                                    zip(contexts[start:end], obs.condition.iloc[start:end])])
        truth[start:end] = data.X[rows[start:end]].toarray()
    arrays = {"pred": pred, "truth": truth, "gene_names": data.var_names.to_numpy(dtype=str),
              "expression_scale": np.asarray("log1p_normalized"), "representation": np.asarray("cell"),
              "cell_ids": obs.index.to_numpy(dtype=str), "prediction_epoch": np.asarray(provenance["config"]["epochs"]),
              "provenance_json": np.asarray(json.dumps(provenance, sort_keys=True)),
              "train_conditions": np.asarray(sorted(set(data.obs.loc[data.obs.split.eq("train"), "condition"].astype(str))-{ "ctrl"}), dtype=str),
              "control_cell_ids": pairs.set_index("target_cell_id").loc[obs.index, "control_cell_id"].to_numpy(dtype=str)}
    for column in ("condition", "batch", "dataset", "cell_line"):
        arrays[column] = obs[column].to_numpy(dtype=str)
    if provenance["task"] == "double_pert":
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


def run_dataset(key, task, args, config, physical_gpu, genept_sha256):
    prediction_only = task == ADAMSON_BATCH
    import anndata as ad
    import numpy as np
    import torch
    from scipy import sparse
    from evaluate.evaluation import evaluate_npz
    source = args.division_root/task/f"{key}.h5ad"
    folder = args.output_dir/task
    folder.mkdir(parents=True, exist_ok=True)
    output, checkpoint = folder/f"{key}.npz", folder/f"{key}.resume.pt"
    log_path = folder/f"{key}.training.json"
    if output.exists():
        provenance = backend.require_genept_prediction(output)
        if provenance.get("genept_sha256") != genept_sha256:
            raise ValueError(f"{output} uses a different GenePT file. Move it aside before rerunning.")
        print(f"[Skip training] {output}; checking prediction output", flush=True)
        evaluate_npz(output, reference_h5ad=source, write_report=not prediction_only)
        cleanup(output, checkpoint)
        return
    if physical_gpu != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("Requested GPU unavailable; use --gpu cpu explicitly for CPU testing")
    device = torch.device("cpu" if physical_gpu == "cpu" else "cuda:0")
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    torch.use_deterministic_algorithms(config["deterministic"])
    torch.backends.cudnn.benchmark = False
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config["seed"])
        torch.zeros(1, device=device)
        torch.cuda.synchronize()
    backend.core_class()
    data = ad.read_h5ad(source)
    if data.uns.get("expression_state") != "log1p_normalized" or not data.obs_names.is_unique or not data.var_names.is_unique:
        raise ValueError("Expected prepared normalized H5AD with unique cell/gene IDs")
    data.X = sparse.csr_matrix(data.X, dtype=np.float32)
    data.layers.clear()
    if not np.isfinite(data.X.data).all() or (data.X.data < 0).any():
        raise ValueError("Expected finite nonnegative log1p-normalized expression")
    pairs = prediction_pairs(data, args.pairs_dir/task/f"{key}.npz", task, key)
    wanted = set(data.obs_names[~data.obs.is_control.to_numpy(dtype=bool)])
    if len(pairs) != len(wanted) or set(pairs.target_cell_id) != wanted:
        raise ValueError("Shared manifest must cover every perturbed cell in all splits")
    train_keys, train_means = aggregate_means(data, "train")
    val_keys, val_means = aggregate_means(data, "val")
    test_obs = data.obs.loc[data.obs.split.eq("test") & ~data.obs.is_control]
    test_keys = sorted(set(zip(context_labels(test_obs), test_obs.condition.astype(str))))
    if not test_keys:
        raise ValueError("Empty non-control test partition")
    if not train_keys or not any(c == "ctrl" for _, c in train_keys):
        raise ValueError("LPM requires training data and training controls")
    genes = list(map(str, data.var_names))
    genept_vectors, perturb_symbols, genept_source_ids = scouter.load_embeddings(data, args.embeddings)
    vocab = {"context_symbols": sorted({ctx for ctx, _ in train_keys}), "perturb_symbols": perturb_symbols,
             "readout_symbols": sorted(genes)}
    encode_keys(test_keys, vocab)
    train_targets = perturbation_targets(train_keys)
    targets_by_split = {"train": train_targets, "val": perturbation_targets(val_keys),
                        "test": perturbation_targets(test_keys)}
    coverage = {split: {"n_targets": len(targets), "n_genept_covered": len(targets & genept_source_ids.keys()),
                        "training_unseen_targets": sorted(targets - train_targets)}
                for split, targets in targets_by_split.items()}
    print(f"[LPM] train condition means={len(train_keys)}; val={len(val_keys)}; PRC train rows={len(train_keys)*data.n_vars}; batch_size={config['batch_size']} scalar readouts", flush=True)
    print(f"[GenePT target coverage] {coverage}", flush=True)
    print("[Native prediction] Condition/context means; paired control expression is not an LPM input.", flush=True)
    provenance = {"model": "LPM", "task": task, "dataset": key, "config": config, "vocabulary": vocab,
                  "perturbation_input": backend.PERTURBATION_INPUT, "genept_sha256": genept_sha256,
                  "genept_dimension": genept_vectors.shape[1], "genept_source_ids": genept_source_ids,
                  "target_coverage": coverage, "torch_version": str(torch.__version__), "numpy_version": np.__version__,
                  "input_sha256": sha256(source), "pair_signature": pairs.attrs["matching"]["pairs_signature"],
                  "code_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in [Path(__file__), HERE/"backend.py",
                      ROOT/"run_baseline/common.py", ROOT/"run_baseline/artifacts.py", ROOT/"run_baseline/match.py",
                      Path(scouter.__file__).resolve(),
                      backend.MODEL_SOURCE, backend.BASE_SOURCE, backend.SOURCE/"perturb_lib/data/access.py",
                      backend.SOURCE/"perturb_lib/data/preprocesing.py", backend.SOURCE/"perturb_lib/data/plibdata.py",
                      backend.SOURCE/"perturb_lib/environment.py", ROOT/config["reference"]]}}
    signature = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False) if not prediction_only and checkpoint.exists() else None
    if saved is not None and saved["signature"] != signature:
        raise ValueError(f"Incompatible checkpoint {checkpoint}. Move it aside before training with the current setup.")
    model = backend.build(vocab, genept_vectors, config, device)
    optimizer, scheduler = backend.optimizers(model)
    loaders = {}
    loaders["train"], sampler_generator = make_loader(train_keys, train_means, genes, vocab, config, True)
    if val_keys:
        loaders["val"], _ = make_loader(val_keys, val_means, genes, vocab, config, False)
    history, start, completed = [], 1, False
    if saved is not None:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history, start, completed = saved["history"], saved["epoch"]+1, saved["completed"]
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])
        sampler_generator.set_state(saved["sampler_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        del saved
        print(f"[Resume] {key}: next epoch={start}; training_complete={completed}", flush=True)
    if not completed:
        for epoch in range(start, config["epochs"]+1):
            lr = optimizer.param_groups[0]["lr"]
            train = epoch_pass(model, loaders["train"], device, config, optimizer)
            val = epoch_pass(model, loaders["val"], device, config) if "val" in loaders else None
            scheduler.step()
            completed = epoch == config["epochs"]
            history.append({"epoch": epoch, "train": train, "validation": val, "lr": lr,
                            "next_lr": optimizer.param_groups[0]["lr"]})
            if not prediction_only:
                payload = {"signature": signature, "epoch": epoch, "completed": completed,
                           "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                           "history": history, "vocabulary": vocab, "python_rng": random.getstate(),
                           "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                           "sampler_rng": sampler_generator.get_state(),
                           "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else []}
                temporary = checkpoint.with_name(f".{checkpoint.name}.{os.getpid()}.tmp")
                try:
                    torch.save(payload, temporary)
                    os.replace(temporary, checkpoint)
                finally:
                    temporary.unlink(missing_ok=True)
                del payload
                atomic_json(log_path, {"provenance": provenance, "history": history, "training_complete": completed,
                                       "prediction_epoch": epoch, "optimizer_weight_decay": optimizer.param_groups[0]["weight_decay"]})
            print(f"[{key}] epoch={epoch}/{config['epochs']} train={train} val={val}", flush=True)
    if not prediction_only:
        atomic_json(log_path, {"provenance": provenance, "history": history, "training_complete": True,
                               "prediction_epoch": config["epochs"], "optimizer_weight_decay": optimizer.param_groups[0]["weight_decay"]})
    predictions = predict_conditions(model, test_keys, genes, vocab, config, device)
    export_predictions(data, pairs, predictions, output, provenance)
    evaluate_npz(output, reference_h5ad=source, write_report=not prediction_only)
    cleanup(output, checkpoint)
    print(f"[Complete] {key}: {output}", flush=True)


def main(task):
    parser = argparse.ArgumentParser(description=f"LPM {task}: native PRC MLP with fixed GenePT target vectors")
    parser.add_argument("--gpu", help="Physical GPU index or cpu; default run_baseline/runtime.json")
    parser.add_argument("--seed", type=int, help="Override the default first official seed 13; reference also uses 14..17")
    parser.add_argument("--config", type=Path, default=HERE/"config.json")
    parser.add_argument("--embeddings", type=Path, default=scouter.DEFAULT_EMBEDDINGS, help="GenePT gene-keyed pickle")
    parser.add_argument("--division-root", type=Path, default=ROOT/"divide/result")
    parser.add_argument("--output-dir", type=Path, default=HERE/"result")
    parser.add_argument("--pairs-dir", type=Path, default=ROOT/"run_baseline/pairs")
    choices = ADAMSON_FOLDS if task == ADAMSON_BATCH else (SINGLE_KEYS if task == "unseen_pert" else ("norman",))
    parser.add_argument("--datasets", nargs="+", choices=choices, default=list(choices))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.seed is not None:
        config["seed"] = args.seed
    if config["model_selection"] != "last_epoch" or config["early_stopping_patience"] != 0:
        raise ValueError("The official production profile disables early stopping and uses final weights")
    if config["num_workers"] != 0 or config["precision"] != "32-true":
        raise ValueError("This adapter requires num_workers=0 and native float32 training")
    if config["unknown_perturbation_policy"] != "require_genept" or config["context_columns"] != ["dataset", "cell_line"]:
        raise ValueError("Use the require_genept policy and dataset/cell-line context")
    if config["embedding_aggregation_mode"] != "mean" or config["optimizer_name"] != "AdamW":
        raise ValueError("Preserve the official production profile: mean EmbeddingBag and AdamW")
    if config["preprocessing"] != "mean_aggregation_within_context_condition_split":
        raise ValueError("Use the native mean-aggregation protocol on prepared normalized expression")
    if any(config[k] < 1 for k in ("epochs", "batch_size", "validation_batch_size", "prediction_batch_size", "log_interval")):
        raise ValueError("Epochs, PRC batch sizes and log interval must be positive")
    if config["deterministic"]:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if not args.embeddings.is_file():
        parser.error(f"GenePT embeddings not found: {args.embeddings}")
    genept_sha256 = sha256(args.embeddings)
    gpu = configure_gpu(args.gpu)
    failed = []
    for key in args.datasets:
        print(f"\n[Dataset] {key}; seed={config['seed']}; epochs={config['epochs']}", flush=True)
        try:
            run_dataset(key, task, args, config, gpu, genept_sha256)
        except Exception:
            failed.append(key)
            traceback.print_exc()
        finally:
            gc.collect()
            if "torch" in sys.modules and sys.modules["torch"].cuda.is_available():
                sys.modules["torch"].cuda.empty_cache()
    if failed:
        raise SystemExit(f"Failed datasets (rerun the same command to resume): {', '.join(failed)}")
