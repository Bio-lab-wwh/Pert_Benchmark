"""Official scGPT perturbation fine-tuning on fixed benchmark splits/pairs."""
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
from run_baseline.scGPT import backend

HERE = Path(__file__).resolve().parent
SINGLE_KEYS = ("adamson", "nan_gwas", "nan_rqc", "xu", "yao_kd", "yao_ko")


def vocabulary(path, config):
    """Preserve pretrained IDs; follow the tutorial's OOV -> <pad> rule."""
    vocab = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(vocab, dict) or any(type(i) is not int for i in vocab.values()):
        raise ValueError("vocab.json must map gene/token names to integer IDs")
    if sorted(vocab.values()) != list(range(len(vocab))):
        raise ValueError("Pretrained vocabulary IDs must be unique and contiguous")
    for token in config["special_tokens"]:
        if token not in vocab:
            vocab[token] = len(vocab)
    return vocab


def gene_vocabulary_ids(genes, vocab, pad_token):
    import numpy as np
    return np.asarray([vocab.get(str(g), vocab[pad_token]) for g in genes], dtype=np.int64)


def perturbation_indices(condition, gene_to_index):
    if condition == "ctrl":
        return []
    return [gene_to_index[g] for g in str(condition).split("+")]


def pearson_of_condition_means(truth_means, pred_means):
    """The exact selection statistic in compute_perturbation_metrics['pearson'].

    Macro average of all-gene Pearson per condition. Ignore all-zero truth rows;
    constant nonzero truth/prediction gives NaN, as in scipy.stats.pearsonr.
    No DE rankings/control means are involved in this particular metric.
    """
    import numpy as np
    scores = []
    for truth, pred in zip(truth_means, pred_means):
        if np.all(truth == 0):
            continue
        x, y = np.asarray(truth, dtype=np.float64), np.asarray(pred, dtype=np.float64)
        x, y = x - x.mean(), y - y.mean()
        norm = np.linalg.norm(x) * np.linalg.norm(y)
        scores.append(float(np.clip(np.dot(x, y) / norm, -1., 1.)) if norm else float("nan"))
    return float(np.mean(scores)) if scores else float("nan")


def selection_step(score, best, patience, config):
    improved = score > best
    if improved:
        return score, 0, True, False
    patience += 1
    return best, patience, False, patience >= config["early_stop"]


def make_loaders(data, pairs, config):
    import numpy as np
    import torch
    from torch.utils.data import DataLoader, Dataset
    controls = np.arange(data.n_obs)
    controls[pairs.target_index.to_numpy()] = pairs.control_index.to_numpy()
    conditions = data.obs.condition.astype(str).to_numpy()
    gene_to_index = {str(g): i for i, g in enumerate(data.var_names)}
    flags = {c: perturbation_indices(c, gene_to_index) for c in set(conditions)}

    class Cells(Dataset):
        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, i):
            row = int(self.rows[i])
            flag = torch.zeros(data.n_vars, dtype=torch.long)
            flag[flags[conditions[row]]] = 1
            return {"values": torch.from_numpy(data.X[controls[row]].toarray().ravel()),
                    "truth": torch.from_numpy(data.X[row].toarray().ravel()),
                    "flags": flag, "row": row}

    rows, loaders = {}, {}
    for split in ("train", "val", "test"):
        keep = data.obs.split.eq(split).to_numpy(copy=True)
        if split != "train":
            keep &= ~data.obs.is_control.to_numpy(dtype=bool)
        rows[split] = np.flatnonzero(keep)
        if not len(rows[split]):
            raise ValueError(f"Empty {split} split; scGPT requires validation for model selection")
        loaders[split] = DataLoader(Cells(rows[split]), batch_size=config[
            "batch_size" if split == "train" else "eval_batch_size"],
            shuffle=split == "train", num_workers=config["num_workers"], drop_last=False)
    return loaders, rows


def amp_context(device, enabled):
    import torch
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled and device.type == "cuda")


def train_epoch(model, loader, optimizer, scaler, vocab_ids, config, device):
    import torch
    _, loss_module = backend.modules()
    model.train()
    total, count = 0., 0
    for step, batch in enumerate(loader, 1):
        values, truth, flags = (batch[k].to(device) for k in ("values", "truth", "flags"))
        model.zero_grad()
        with amp_context(device, config["amp"]):
            output, selected = backend.forward(model, vocab_ids, values, flags, config, training=True)
            loss = loss_module.masked_mse_loss(output, truth[:, selected], torch.ones_like(output, dtype=torch.bool))
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite scGPT training loss; previous epoch checkpoint retained")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip_norm"],
                                       error_if_nonfinite=not scaler.is_enabled())
        scaler.step(optimizer)
        scaler.update()
        total += float(loss.detach()) * values.shape[0]
        count += values.shape[0]
        if step % config["log_interval"] == 0:
            print(f"  train batch={step}/{len(loader)} mse={total/count:.6f}", flush=True)
    return total / count


def validation(model, loader, data, vocab_ids, config, device):
    """Stream condition sums; monitor native all-gene Pearson, never test values."""
    import numpy as np
    import torch
    model.eval()
    sums, mse, count = {}, 0., 0
    with torch.no_grad():
        for batch in loader:
            values, truth, flags = (batch[k].to(device) for k in ("values", "truth", "flags"))
            with amp_context(device, config["amp"]):
                output, _ = backend.forward(model, vocab_ids, values, flags, config, training=False)
            pred = output.float().cpu().numpy()
            actual = truth.cpu().numpy()
            if not np.isfinite(pred).all():
                raise ValueError("Nonfinite validation predictions; previous epoch checkpoint retained")
            labels = data.obs.condition.iloc[batch["row"].numpy()].astype(str).to_numpy()
            for condition in sorted(set(labels)):
                mask = labels == condition
                if condition not in sums:
                    sums[condition] = [np.zeros(data.n_vars), np.zeros(data.n_vars), 0]
                sums[condition][0] += actual[mask].sum(0, dtype=np.float64)
                sums[condition][1] += pred[mask].sum(0, dtype=np.float64)
                sums[condition][2] += int(mask.sum())
            mse += float(np.square(pred.astype(np.float64) - actual).sum())
            count += actual.size
    ordered = [sums[c] for c in sorted(sums)]
    score = pearson_of_condition_means([t/n for t, p, n in ordered], [p/n for t, p, n in ordered])
    return {"pearson": score if np.isfinite(score) else None, "expression_mse": mse/count,
            "n_conditions": len(ordered)}


def export_predictions(model, loader, rows, data, pairs, vocab_ids, config, device, output, provenance, best_epoch):
    import numpy as np
    import torch
    pred_path = output.with_name(f".{output.stem}.pred.npy")
    truth_path = output.with_name(f".{output.stem}.truth.npy")
    pred = np.lib.format.open_memmap(pred_path, mode="w+", dtype=np.float32, shape=(len(rows), data.n_vars))
    truth = np.lib.format.open_memmap(truth_path, mode="w+", dtype=np.float32, shape=pred.shape)
    model.eval()
    cursor = 0
    with torch.no_grad():
        for batch in loader:
            values, flags = (batch[k].to(device) for k in ("values", "flags"))
            with amp_context(device, config["amp"]):
                values_pred, _ = backend.forward(model, vocab_ids, values, flags, config, training=False)
            size = len(values)
            if not np.array_equal(batch["row"].numpy(), rows[cursor:cursor+size]):
                raise ValueError("Test loader order changed")
            block = values_pred.float().cpu().numpy()
            if not np.isfinite(block).all():
                raise ValueError("Nonfinite prediction; temporary weights retained")
            pred[cursor:cursor+size] = block
            truth[cursor:cursor+size] = batch["truth"].numpy()
            cursor += size
    if cursor != len(rows):
        raise ValueError("Incomplete test export")
    obs = data.obs.iloc[rows]
    arrays = {"pred": pred, "truth": truth, "gene_names": data.var_names.to_numpy(dtype=str),
              "expression_scale": np.asarray("log1p_normalized"), "representation": np.asarray("cell"),
              "cell_ids": obs.index.to_numpy(dtype=str), "prediction_epoch": np.asarray(best_epoch),
              "provenance_json": np.asarray(json.dumps(provenance, sort_keys=True)),
              "train_conditions": np.asarray(sorted(set(data.obs.loc[data.obs.split.eq("train"), "condition"].astype(str)) - {"ctrl"}), dtype=str),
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
    output = folder / f"{key}.npz"
    checkpoint = folder / f"{key}.resume.pt"
    log_path = folder / f"{key}.training.json"
    if output.exists():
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
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config["seed"])
        torch.zeros(1, device=device)
        torch.cuda.synchronize()
    for name in ("args.json", "vocab.json", "best_model.pt"):
        if not (args.pretrained / name).is_file():
            raise FileNotFoundError(f"Missing pretrained asset: {args.pretrained / name}")
    architecture = json.loads((args.pretrained / "args.json").read_text(encoding="utf-8"))
    architecture = {k: architecture[k] for k in ("embsize", "nheads", "d_hid", "nlayers", "n_layers_cls")}
    vocab = vocabulary(args.pretrained / "vocab.json", config)
    backend.modules()  # Validate the actual source/dependencies before loading H5AD.
    data = ad.read_h5ad(source)
    if data.uns.get("expression_state") != "log1p_normalized" or not data.obs_names.is_unique or not data.var_names.is_unique:
        raise ValueError("Expected prepared log1p_normalized H5AD with unique gene/cell IDs")
    data.X = sparse.csr_matrix(data.X, dtype=np.float32)
    data.layers.clear()
    if not np.isfinite(data.X.data).all() or (data.X.data < 0).any():
        raise ValueError("Expected finite nonnegative normalized expression")
    pairs = prediction_pairs(data, args.pairs_dir / task / f"{key}.npz", task, key)
    wanted = set(data.obs_names[~data.obs.is_control.to_numpy(dtype=bool)])
    if len(pairs) != len(wanted) or set(pairs.target_cell_id) != wanted:
        raise ValueError("Shared manifest must cover every perturbed cell across all splits")
    genes = list(map(str, data.var_names))
    targets = sorted({g for c in data.obs.condition.astype(str) if c != "ctrl" for g in c.split("+")})
    missing_targets = sorted(set(targets) - set(genes))
    if missing_targets:
        raise ValueError(f"Perturbation targets absent from expression panel: {missing_targets}")
    coverage = {"n_panel_genes": len(genes), "n_in_vocab": sum(g in vocab for g in genes),
                "oov_genes": [g for g in genes if g not in vocab], "oov_targets": [g for g in targets if g not in vocab],
                "oov_policy": "tutorial_pad_token_keep_gene_and_expression"}
    print(f"[Vocabulary] {coverage['n_in_vocab']}/{len(genes)} panel genes matched; OOV targets={coverage['oov_targets']}", flush=True)
    vocab_ids = torch.from_numpy(gene_vocabulary_ids(genes, vocab, config["pad_token"])).to(device)
    provenance = {"model": "scGPT", "task": task, "dataset": key, "config": config, "architecture": architecture,
                  "torch_version": str(torch.__version__), "numpy_version": np.__version__, "vocabulary": coverage,
                  "input_sha256": sha256(source), "pair_signature": pairs.attrs["matching"]["pairs_signature"],
                  "pretrained_sha256": {name: sha256(args.pretrained/name) for name in ("args.json", "vocab.json", "best_model.pt")},
                  "code_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in [Path(__file__), HERE/"backend.py",
                      ROOT/"run_baseline/common.py", ROOT/"run_baseline/artifacts.py", ROOT/"run_baseline/match.py",
                      backend.SOURCE/"utils/util.py", backend.SOURCE/"loss.py",
                      backend.SOURCE.parent/"tutorials/Tutorial_Perturbation.ipynb", *sorted((backend.SOURCE/"model").glob("*.py"))]}}
    signature = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False) if not prediction_only and checkpoint.exists() else None
    if saved is not None and saved["signature"] != signature:
        raise ValueError("Checkpoint data/config/code/pretraining changed; use a different output directory")
    model = backend.build(vocab, architecture, config, device)
    pretrained_info = saved["pretrained_info"] if saved else backend.load_pretrained(model, args.pretrained/"best_model.pt", config)
    print(f"[Pretrained] {pretrained_info}", flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, config["schedule_interval"], gamma=config["schedule_gamma"])
    scaler = torch.amp.GradScaler("cuda", enabled=config["amp"] and device.type == "cuda")
    loaders, rows = make_loaders(data, pairs, config)
    history, start, completed = [], 1, False
    best, patience, best_state, best_epoch = config["initial_best_pearson"], 0, None, None
    if saved is not None:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        history, start, completed = saved["history"], saved["epoch"]+1, saved["completed"]
        best, patience, best_state, best_epoch = saved["best"], saved["patience"], saved["best_model"], saved["best_epoch"]
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        del saved
        print(f"[Resume] {key}: next_epoch={start}; training_complete={completed}; best_epoch={best_epoch}", flush=True)
    if not completed:
        for epoch in range(start, config["epochs"]+1):
            lr = optimizer.param_groups[0]["lr"]
            train_mse = train_epoch(model, loaders["train"], optimizer, scaler, vocab_ids, config, device)
            metrics = validation(model, loaders["val"], data, vocab_ids, config, device)
            score = metrics["pearson"] if metrics["pearson"] is not None else float("nan")
            best, patience, improved, stop = selection_step(score, best, patience, config)
            if improved:
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            # The notebook breaks BEFORE scheduler.step() at early stopping.
            if not stop:
                scheduler.step()
            completed = stop or epoch == config["epochs"]
            history.append({"epoch": epoch, "train_mse": train_mse, "validation": metrics,
                            "lr": lr, "next_lr": optimizer.param_groups[0]["lr"], "patience": patience})
            if not prediction_only:
                payload = {"signature": signature, "epoch": epoch, "completed": completed, "history": history,
                           "model": model.state_dict(), "best_model": best_state, "best": best,
                           "best_epoch": best_epoch, "patience": patience, "pretrained_info": pretrained_info,
                           "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                           "python_rng": random.getstate(), "numpy_rng": np.random.get_state(), "torch_rng": torch.get_rng_state(),
                           "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else []}
                temporary = checkpoint.with_name(f".{checkpoint.name}.{os.getpid()}.tmp")
                try:
                    torch.save(payload, temporary)
                    os.replace(temporary, checkpoint)
                finally:
                    temporary.unlink(missing_ok=True)
                del payload
                atomic_json(log_path, {"provenance": provenance, "pretrained_info": pretrained_info, "history": history,
                                       "best_validation_pearson": best, "prediction_epoch": best_epoch, "training_complete": completed})
            print(f"[{key}] epoch={epoch}/{config['epochs']} train_mse={train_mse:.6f} val={metrics} best_epoch={best_epoch} patience={patience}", flush=True)
            if stop:
                break
    if not prediction_only:
        atomic_json(log_path, {"provenance": provenance, "pretrained_info": pretrained_info, "history": history,
                               "best_validation_pearson": best, "prediction_epoch": best_epoch, "training_complete": True})
    if best_state is None:
        raise ValueError(f"No validation Pearson exceeded the initial best={config['initial_best_pearson']}")
    model.load_state_dict(best_state)
    del best_state
    export_predictions(model, loaders["test"], rows["test"], data, pairs, vocab_ids, config, device, output, provenance, best_epoch)
    evaluate_npz(output, reference_h5ad=source, write_report=not prediction_only)
    cleanup(output, checkpoint)
    print(f"[Complete] {key}: {output}", flush=True)


def main(task):
    parser = argparse.ArgumentParser(description=f"scGPT {task}: pretrained generator, fixed pairs/splits, best validation Pearson")
    parser.add_argument("--gpu", help="Physical GPU index or cpu; default run_baseline/runtime.json")
    parser.add_argument("--config", type=Path, default=HERE/"config.json")
    parser.add_argument("--pretrained", type=Path, default=ROOT/"baseline_priori/scgpt")
    parser.add_argument("--division-root", type=Path, default=ROOT/"divide/result")
    parser.add_argument("--output-dir", type=Path, default=HERE/"result")
    parser.add_argument("--pairs-dir", type=Path, default=ROOT/"run_baseline/pairs")
    parser.add_argument("--attention-backend", choices=("torch_sdpa", "flash"), help="Override the attention implementation")
    parser.add_argument("--eval-batch-size", type=int, help="Override validation/test cell batch size; gene context stays complete")
    choices = ADAMSON_FOLDS if task == ADAMSON_BATCH else (SINGLE_KEYS if task == "unseen_pert" else ("norman",))
    parser.add_argument("--datasets", nargs="+", choices=choices, default=list(choices))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if args.attention_backend:
        config["attention_backend"] = args.attention_backend
    if args.eval_batch_size is not None:
        config["eval_batch_size"] = args.eval_batch_size
    if config["include_zero_gene"] != "all" or config["model_selection"] != "max_validation_pearson":
        raise ValueError("Preserve official all-gene input and validation-Pearson model selection")
    if any(config[k] for k in ("CLS", "CCE", "MVC", "ECS")) or config["num_workers"] != 0:
        raise ValueError("Tutorial auxiliary objectives are off; num_workers must be 0")
    if any(config[k] < 1 for k in ("epochs", "batch_size", "eval_batch_size", "max_seq_len", "log_interval", "early_stop")):
        raise ValueError("Epochs/batch sizes/sequence length/patience/log interval must be positive")
    gpu = configure_gpu(args.gpu)
    failed = []
    for key in args.datasets:
        print(f"\n[Dataset] {key}; epochs={config['epochs']}; attention={config['attention_backend']}", flush=True)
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
