"""scouter adapter: original GenePT model/loss, fixed pairs and recoverable epochs.

Retains the actual upstream terminal-weight inference behavior (the upstream
best-model state_dict is a shallow reference), including its early stopping.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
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
from run_baseline.scouter.upstream import SOURCE, load_model, load_loss

HERE = Path(__file__).resolve().parent
SINGLE_KEYS = ("adamson", "nan_gwas", "nan_rqc", "xu", "yao_kd", "yao_ko")
DEFAULT_EMBEDDINGS = ROOT / "baseline_priori/GenePT_emebdding_v2/GenePT_gene_embedding_ada_text.pickle"


def load_embeddings(data, path):
    """Tutorial convention: slim target embeddings + an all-zero ctrl vector."""
    import numpy as np
    targets = sorted({g for c in data.obs.condition.astype(str) if c != "ctrl" for g in c.split("+")})
    identifiers = data.uns.get("prior_target_identifiers", {})
    aliases = dict(zip(map(str, identifiers.get("gene_name", [])), map(str, identifiers.get("GenePT", []))))
    with path.open("rb") as stream:
        source = pickle.load(stream)
    if not isinstance(source, dict):
        raise ValueError("GenePT pickle must be a gene-keyed dictionary")
    names = sorted(targets + ["ctrl"])
    vectors, source_ids = {}, {}
    dimension = None
    for gene in targets:
        identifier = aliases.get(gene, gene)
        if identifier not in source:
            raise ValueError(f"Missing GenePT target {gene!r} (source identifier {identifier!r}); no cells are silently dropped")
        vector = np.asarray(source[identifier], dtype=np.float32)
        if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
            raise ValueError(f"Invalid GenePT vector for {gene}")
        dimension = vector.size if dimension is None else dimension
        if vector.size != dimension:
            raise ValueError("GenePT embedding dimensions differ across targets")
        vectors[gene], source_ids[gene] = vector, identifier
    if dimension is None:
        raise ValueError("No perturbation targets")
    vectors["ctrl"] = np.zeros(dimension, dtype=np.float32)
    matrix = np.stack([vectors[g] for g in names])
    del source
    gc.collect()
    print(f"[GenePT] {len(targets)} targets + zero ctrl; dimension={dimension}", flush=True)
    return matrix, names, source_ids


def perturbation_indices(condition, mapping):
    """Two summed embeddings per cell: GENE+ctrl or GENE1+GENE2."""
    genes = str(condition).split("+")
    if condition == "ctrl" or len(genes) not in (1, 2):
        raise ValueError(f"Expected single/double perturbation, got {condition!r}")
    if len(genes) == 1:
        genes.append("ctrl")
    return [mapping[g] for g in genes]


def loss_filters(data):
    """Original nonzero-condition-mean mask, limited to train/val conditions.

    Validation uses its own condition's nonzero mask, as upstream gears_loss
    requires. No validation values affect training masks; no test values enter.
    DE rankings are unnecessary because model selection uses validation loss.
    """
    import numpy as np
    conditions = data.obs.condition.astype(str)
    filters = {}
    for split in ("train", "val"):
        eligible = data.obs.split.eq(split).to_numpy() & ~data.obs.is_control.to_numpy(dtype=bool)
        for condition in sorted(set(conditions[eligible])):
            if condition in filters:
                raise ValueError("Expected condition-disjoint train and validation splits")
            rows = np.flatnonzero(eligible & conditions.eq(condition).to_numpy())
            indices = np.flatnonzero(np.asarray(data.X[rows].mean(axis=0)).ravel() != 0)
            if not len(indices):
                raise ValueError(f"No nonzero loss genes for {split}/{condition}")
            filters[condition] = indices
    return filters


def make_loaders(data, pairs, names, config):
    import numpy as np
    import torch
    from torch.utils.data import Dataset, DataLoader
    mapping = {g: i for i, g in enumerate(names)}
    conditions = data.obs.condition.astype(str).to_numpy()
    control_rows = np.arange(data.n_obs)
    control_rows[pairs.target_index.to_numpy()] = pairs.control_index.to_numpy()
    codes = {c: perturbation_indices(c, mapping) for c in set(conditions) if c != "ctrl"}

    class Cells(Dataset):
        def __init__(self, rows): self.rows = rows
        def __len__(self): return len(self.rows)
        def __getitem__(self, item):
            row = int(self.rows[item])
            condition = conditions[row]
            return (torch.from_numpy(data.X[control_rows[row]].toarray().ravel().astype(np.float32)),
                    torch.from_numpy(data.X[row].toarray().ravel().astype(np.float32)),
                    torch.tensor(codes[condition], dtype=torch.long), condition)

    loaders, rows = {}, {}
    for split in ("train", "val", "test"):
        keep = data.obs.split.eq(split).to_numpy() & ~data.obs.is_control.to_numpy(dtype=bool)
        rows[split] = np.flatnonzero(keep)
        if not len(rows[split]):
            raise ValueError(f"Empty perturbation {split} split")
        order = rows[split].copy()
        if split != "test":
            # BalancedDataset's default target-row permutation, while replacing
            # its ctrl cycling/shuffle by authoritative shared matched pairs.
            np.random.RandomState(config["dataset_seed"]).shuffle(order)
        loaders[split] = DataLoader(Cells(order), batch_size=config["batch_size"],
                                   shuffle=split == "train", drop_last=split == "train", num_workers=0)
    if not len(loaders["train"]):
        raise ValueError("Fewer training perturbation cells than batch_size; upstream drop_last=True")
    return loaders, rows


def epoch_loss(model, loader, filters, config, device, optimizer=None):
    """Original batch-wise condition-balanced loss and arithmetic batch average."""
    import torch
    loss_fn = load_loss()
    training = optimizer is not None
    model.train(training)
    total = 0.0
    with torch.enable_grad() if training else torch.no_grad():
        for step, (ctrl, truth, indices, conditions) in enumerate(loader, 1):
            ctrl, truth, indices = ctrl.to(device), truth.to(device), indices.to(device)
            if training:
                optimizer.zero_grad()
            pred = model(indices, ctrl)
            loss = loss_fn(pred, truth, ctrl, list(conditions), nonzero_idx_dict=filters,
                           gamma=config["loss_gamma"], lambda_=config["loss_lambda"])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite scouter loss; previous checkpoint retained")
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config["clip_grad_norm"])
                optimizer.step()
            total += float(loss.detach())
            if step % 50 == 0:
                print(f"[{'Train' if training else 'Val'}] step={step}/{len(loader)} loss={float(loss.detach()):.6f}", flush=True)
    return total / len(loader)


def early_stop_update(val_loss, best_loss, best_epoch, no_improve, epoch, config):
    if best_loss - val_loss > config["min_improvement"]:
        best_loss, best_epoch, no_improve = val_loss, epoch, 0
    else:
        no_improve += 1
    return best_loss, best_epoch, no_improve, no_improve == config["patience"]


def export_predictions(model, loader, data, rows, pairs, path, provenance, task, device,
                       prediction_epoch, best_validation_epoch):
    import numpy as np
    import torch
    pred_path = path.with_name(f".{path.stem}.pred.npy")
    truth_path = path.with_name(f".{path.stem}.truth.npy")
    shape = (len(rows), data.n_vars)
    pred = np.lib.format.open_memmap(pred_path, mode="w+", dtype=np.float32, shape=shape)
    truth = np.lib.format.open_memmap(truth_path, mode="w+", dtype=np.float32, shape=shape)
    cursor = 0
    model.eval()
    with torch.no_grad():
        for ctrl, observed, indices, _ in loader:
            values = model(indices.to(device), ctrl.to(device)).cpu().numpy()
            observed = observed.numpy()
            if not np.isfinite(values).all() or not np.isfinite(observed).all():
                raise ValueError("Nonfinite test output; checkpoint retained")
            n = len(values)
            pred[cursor:cursor+n], truth[cursor:cursor+n] = values, observed
            cursor += n
    if cursor != shape[0]:
        raise ValueError("Unexpected prediction row count")
    obs = data.obs.iloc[rows]
    arrays = {"pred": pred, "truth": truth, "gene_names": data.var_names.to_numpy(dtype=str),
              "cell_ids": obs.index.to_numpy(dtype=str), "expression_scale": np.asarray("log1p_normalized"),
              "representation": np.asarray("cell"), "prediction_epoch": np.asarray(prediction_epoch),
              "best_validation_epoch": np.asarray(best_validation_epoch),
              "train_conditions": np.asarray(sorted(set(data.obs.loc[data.obs.split.eq("train"), "condition"]) - {"ctrl"}), dtype=str),
              "provenance_json": np.asarray(json.dumps(provenance, sort_keys=True)),
              "control_cell_ids": pairs.set_index("target_cell_id").loc[obs.index, "control_cell_id"].to_numpy(dtype=str)}
    for name in ("condition", "batch", "dataset", "cell_line"):
        arrays[name] = obs[name].to_numpy(dtype=str)
    if task == "double_pert":
        arrays["test_subgroup"] = obs.test_subgroup.to_numpy(dtype=str)
    atomic_npz(path, arrays)
    del arrays, pred, truth
    pred_path.unlink(missing_ok=True)
    truth_path.unlink(missing_ok=True)


def cleanup_completed(output, checkpoint):
    checkpoint.unlink(missing_ok=True)
    for name in (f".{output.stem}.pred.npy", f".{output.stem}.truth.npy"):
        output.with_name(name).unlink(missing_ok=True)
    for temporary in checkpoint.parent.glob(f".{checkpoint.name}.*.tmp"):
        temporary.unlink(missing_ok=True)


def run_dataset(key, task, args, config, physical_gpu):
    prediction_only = task == ADAMSON_BATCH
    import anndata as ad
    import numpy as np
    import torch
    from scipy import sparse
    from evaluate.evaluation import evaluate_npz
    source = args.division_root / task / f"{key}.h5ad"
    folder = args.output_dir / task
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"{key}.npz"
    checkpoint = folder / f"{key}.resume.pt"
    log_path = folder / f"{key}.training.json"
    if output.exists():
        print(f"[Skip training] {output}; checking prediction output", flush=True)
        evaluate_npz(output, reference_h5ad=source, write_report=not prediction_only)
        cleanup_completed(output, checkpoint)
        return
    if physical_gpu != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("Requested GPU unavailable; use --gpu cpu explicitly for CPU")
    device = torch.device("cpu" if physical_gpu == "cpu" else "cuda:0")
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config["seed"])
        torch.zeros(1, device=device)
        torch.cuda.synchronize()
    data = ad.read_h5ad(source)
    if data.uns.get("expression_state") != "log1p_normalized":
        raise ValueError("Expected prepared log1p_normalized expression; no normalization applied")
    data.X = sparse.csr_matrix(data.X, dtype=np.float32)
    data.layers.clear()
    if not data.var_names.is_unique or not data.obs_names.is_unique:
        raise ValueError("Gene/cell identifiers must be unique")
    pairs = prediction_pairs(data, args.pairs_dir / task / f"{key}.npz", task, key)
    wanted = set(data.obs_names[~data.obs.is_control.to_numpy(dtype=bool)])
    if len(pairs) != len(wanted) or set(pairs.target_cell_id) != wanted:
        raise ValueError("Shared pair manifest must cover all perturbation rows")
    provenance = {"model": "scouter", "dataset": key, "task": task, "config": config,
                  "torch_version": torch.__version__, "numpy_version": np.__version__,
                  "input_sha256": sha256(source), "genept_sha256": sha256(args.embeddings),
                  "pair_signature": pairs.attrs["matching"]["pairs_signature"],
                  "code_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in [
                      Path(__file__), HERE / "upstream.py", ROOT / "run_baseline/common.py",
                      ROOT / "run_baseline/artifacts.py", ROOT / "run_baseline/match.py", *sorted(SOURCE.glob("*.py"))]}}
    signature = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False) if not prediction_only and checkpoint.exists() else None
    if saved is not None and saved["signature"] != signature:
        raise ValueError("Checkpoint data/config/code changed; use a different output directory")
    matrix, names, embedding_ids = load_embeddings(data, args.embeddings)
    model = load_model().ScouterModel(data.n_vars, torch.from_numpy(matrix),
              n_encoder=tuple(config["n_encoder"]), n_out_encoder=config["n_out_encoder"],
              n_decoder=tuple(config["n_decoder"]), use_batch_norm=config["use_batch_norm"],
              use_layer_norm=config["use_layer_norm"], dropout_rate=config["dropout_rate"]).to(device)
    filters = loss_filters(data) if saved is None else saved["filters"]
    loaders, rows = make_loaders(data, pairs, names, config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=config["sched_gamma"])
    history, start = [], 1
    best_loss, best_epoch, no_improve = float("inf"), None, 0
    training_complete, prediction_epoch = False, 0
    if saved is not None:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history, start = saved["history"], saved["epoch"] + 1
        best_loss, best_epoch, no_improve = saved["best_loss"], saved["best_epoch"], saved["no_improve"]
        training_complete, prediction_epoch = saved["training_complete"], saved["epoch"]
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        del saved
        print(f"[Resume] {key}: next epoch={start}, training_complete={training_complete}", flush=True)
    if not training_complete:
        for epoch in range(start, config["n_epochs"] + 1):
            lr = optimizer.param_groups[0]["lr"]
            train_loss = epoch_loss(model, loaders["train"], filters, config, device, optimizer)
            val_loss = epoch_loss(model, loaders["val"], filters, config, device)
            scheduler.step()
            best_loss, best_epoch, no_improve, stop = early_stop_update(
                val_loss, best_loss, best_epoch, no_improve, epoch, config)
            training_complete = stop or epoch == config["n_epochs"]
            prediction_epoch = epoch
            history.append({"epoch": epoch, "lr": lr, "train_loss": train_loss, "val_loss": val_loss,
                            "epochs_no_improve": no_improve})
            if not prediction_only:
                payload = {"signature": signature, "epoch": epoch, "model": model.state_dict(),
                           "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                           "filters": filters, "history": history, "best_loss": best_loss,
                           "best_epoch": best_epoch, "no_improve": no_improve, "training_complete": training_complete,
                           "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                           "torch_rng": torch.get_rng_state(),
                           "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else []}
                temporary = checkpoint.with_name(f".{checkpoint.name}.{os.getpid()}.tmp")
                try:
                    torch.save(payload, temporary)
                    os.replace(temporary, checkpoint)
                finally:
                    temporary.unlink(missing_ok=True)
                del payload
                atomic_json(log_path, {"provenance": provenance, "embedding_source_ids": embedding_ids,
                                       "history": history, "best_validation_epoch": best_epoch,
                                       "best_validation_loss": best_loss, "prediction_epoch": prediction_epoch,
                                       "training_complete": training_complete, "early_stopped": stop})
            print(f"[{key}] epoch={epoch}/{config['n_epochs']} train={train_loss:.6f} val={val_loss:.6f} no_improve={no_improve}", flush=True)
            if stop:
                print(f"[Early stopping] {key}: epoch {epoch}", flush=True)
                break
    # Deliberately do not replace terminal weights with a cloned historical
    # best: upstream state_dict() references keep tracking the current model.
    # Reconstruct the readable log if interrupted after checkpoint publication.
    if not prediction_only:
        atomic_json(log_path, {"provenance": provenance, "embedding_source_ids": embedding_ids,
                               "history": history, "best_validation_epoch": best_epoch,
                               "best_validation_loss": best_loss, "prediction_epoch": prediction_epoch,
                               "training_complete": training_complete,
                               "early_stopped": no_improve == config["patience"]})
    export_predictions(model, loaders["test"], data, rows["test"], pairs, output, provenance,
                       task, device, prediction_epoch, best_epoch)
    evaluate_npz(output, reference_h5ad=source, write_report=not prediction_only)
    cleanup_completed(output, checkpoint)
    print(f"[Complete] {key}: {output}", flush=True)


def main(task):
    parser = argparse.ArgumentParser(description=f"scouter {task}: GenePT, shared pairs, resumable early stopping")
    parser.add_argument("--gpu", help="Physical GPU index or cpu; default from run_baseline/runtime.json")
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--division-root", type=Path, default=ROOT / "divide/result")
    parser.add_argument("--output-dir", type=Path, default=HERE / "result")
    parser.add_argument("--pairs-dir", type=Path, default=ROOT / "run_baseline/pairs")
    parser.add_argument("--embeddings", type=Path, default=DEFAULT_EMBEDDINGS, help="GenePT gene-keyed pickle")
    choices = ADAMSON_FOLDS if task == ADAMSON_BATCH else (SINGLE_KEYS if task == "unseen_pert" else ("norman",))
    parser.add_argument("--datasets", nargs="+", choices=choices, default=list(choices))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if not config["validate_every_epoch"] or config["model_selection"] != "upstream_terminal_epoch":
        raise ValueError("Preserve upstream validation/early stopping and actual terminal-weight prediction")
    if config["batch_size"] < 2 or config["num_workers"] != 0:
        raise ValueError("Use batch_size>=2 and num_workers=0")
    if config["n_epochs"] < 1 or config["patience"] < 1:
        raise ValueError("n_epochs/patience must be positive")
    if config["nonzero_idx_key"] != "gene_idx_non_zeros":
        raise ValueError("This adapter implements upstream nonzero-gene loss masks")
    gpu = configure_gpu(args.gpu)
    failed = []
    for key in args.datasets:
        print(f"\n[Dataset] {key} ({task})", flush=True)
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
