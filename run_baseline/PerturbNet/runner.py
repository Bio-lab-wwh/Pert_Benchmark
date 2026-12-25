"""Two-stage PerturbNet reproduction with epoch checkpoints and unified evaluation.

Original pretrained GenotypeVAE, original cINN/NLL, and vendored scVI 0.7.1 VAE.
No TensorFlow, current scvi-tools package, or extra final model files are needed.
"""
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
from run_baseline.PerturbNet import backend

HERE = Path(__file__).resolve().parent
SINGLE_KEYS = ("adamson", "nan_gwas", "nan_rqc", "xu", "yao_kd", "yao_ko")


def annotation_union(conditions, gene_names, annotations, aliases=None):
    """Binary OR of target GO annotation rows (not sum of latent vectors)."""
    import numpy as np
    from scipy import sparse
    aliases = aliases or {}
    mapping = {str(g): i for i, g in enumerate(gene_names)}
    rows = []
    for condition in conditions:
        vector = sparse.csr_matrix((1, annotations.shape[1]), dtype=np.float32)
        if condition != "ctrl":
            for gene in str(condition).split("+"):
                identifier = aliases.get(gene, gene)
                if identifier not in mapping:
                    raise ValueError(f"Missing genotypeVAE annotation for {gene} ({identifier})")
                vector = vector.maximum(annotations[mapping[identifier]])
        rows.append(vector)
    return sparse.vstack(rows, format="csr", dtype=np.float32)


def load_annotations(data, prior):
    import numpy as np
    from scipy import sparse
    names = np.load(prior / "gene.npy", allow_pickle=False).astype(str)
    annotations = sparse.load_npz(prior / "sparse_gene_anno_matrix.npz").tocsr().astype(np.float32)
    if len(set(names)) != len(names) or annotations.shape != (len(names), 15988):
        raise ValueError("genotypeVAE annotation shape/order mismatch (expected 15988 GO terms)")
    if not np.isfinite(annotations.data).all() or not np.isin(annotations.data, [0, 1]).all():
        raise ValueError("genotypeVAE annotations must be finite binary values")
    conditions = sorted(set(data.obs.condition.astype(str)))
    ids = data.uns.get("prior_target_identifiers", {})
    aliases = dict(zip(map(str, ids.get("gene_name", [])), map(str, ids.get("genotypeVAE", []))))
    return conditions, annotation_union(conditions, names, annotations, aliases)


def count_matrix(data):
    """Append unmeasured-panel mass so generated full-library normalization matches X."""
    import numpy as np
    from scipy import sparse
    if "counts" not in data.layers or "normalization_total_counts" not in data.obs:
        raise ValueError("Prepared counts layer and full-panel normalization_total_counts are required")
    counts = sparse.csr_matrix(data.layers["counts"], dtype=np.float32)
    if not np.isfinite(counts.data).all() or np.any(counts.data < 0) or not np.allclose(counts.data, np.rint(counts.data), atol=1e-5):
        raise ValueError("Expected raw integer counts")
    totals = data.obs.normalization_total_counts.to_numpy(dtype=float)
    remainder = totals - np.asarray(counts.sum(axis=1)).ravel()
    if not np.isfinite(totals).all() or np.any(totals <= 0) or np.any(remainder < -1e-3):
        raise ValueError("Invalid full-library denominators")
    remainder = np.maximum(np.rint(remainder), 0).astype(np.float32)
    return sparse.hstack([counts, sparse.csr_matrix(remainder[:, None])], format="csr")


def normalize_generated(counts, n_genes, target_sum):
    import numpy as np
    if not np.isfinite(counts).all() or np.any(counts < 0):
        raise ValueError("Invalid generated counts")
    total = counts.sum(axis=1, keepdims=True)
    scale = np.divide(target_sum, total, out=np.zeros_like(total, dtype=float), where=total > 0)
    return np.log1p(counts[:, :n_genes] * scale).astype(np.float32)


def batches(rows, size, merge_singleton=False):
    """Keep all flow observations; merge a final singleton for BatchNorm safety."""
    result = [rows[i:i+size] for i in range(0, len(rows), size)]
    if merge_singleton and result and len(result[-1]) == 1:
        if len(result) == 1:
            raise ValueError("At least two observations required for flow BatchNorm")
        import numpy as np
        result[-2] = np.concatenate([result[-2], result[-1]])
        result.pop()
    return result


def rng_state():
    import numpy as np
    import torch
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state, device):
    import numpy as np
    import torch
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path, payload):
    import torch
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def scvi_epoch(cell, counts, rows, prior_mean, prior_var, config, device, epoch, optimizer=None):
    import numpy as np
    import torch
    training = optimizer is not None
    cell.train(training)
    order = rows[torch.randperm(len(rows)).numpy()] if training else rows
    total, n_seen = 0., 0
    with torch.enable_grad() if training else torch.no_grad():
        for chunk in batches(order, config["scvi_batch_size"]):
            if training and len(chunk) < 3:  # original scVI Trainer skips tails <3
                continue
            x = torch.from_numpy(counts[chunk].toarray()).to(device)
            local_mean = torch.full((len(chunk), 1), prior_mean, device=device)
            local_var = torch.full((len(chunk), 1), prior_var, device=device)
            reconst, kl, global_kl = cell(x, local_mean, local_var,
                                        torch.zeros((len(chunk), 1), dtype=torch.long, device=device))
            kl_weight = min(1., (epoch - 1) / config["scvi_kl_warmup_epochs"]) if training else 1.
            loss = torch.mean(reconst + kl_weight * kl) + global_kl / len(rows)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite scVI loss; preceding checkpoint retained")
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total += float(loss.detach()) * len(chunk)
            n_seen += len(chunk)
    if not n_seen:
        raise ValueError("No scVI training batches of at least 3 cells")
    return total / n_seen


def genotype_latent(genotype, binary):
    # Same encoding/sampling as forward(), omitting its unused reconstruction.
    mean, logvar = genotype.encode(binary)
    return genotype.sampling(mean, logvar)


def flow_epoch(flow, cell, genotype, nll, counts, condition_rows, annotations, rows, config, device, optimizer=None):
    import torch
    training = optimizer is not None
    flow.train(training)
    cell.eval()
    genotype.eval()
    total, n_seen = 0., 0
    for chunk in batches(rows, config["flow_batch_size"], merge_singleton=training):
        with torch.no_grad():
            x = torch.from_numpy(counts[chunk].toarray()).to(device)
            z = cell.sample_from_posterior_z(x, give_mean=False)
            binary = torch.from_numpy(annotations[condition_rows[chunk]].toarray()).to(device)
            condition = genotype_latent(genotype, binary)
        with torch.enable_grad() if training else torch.no_grad():
            noise, logdet = flow(z[:, :, None, None], condition)
            loss, _ = nll(noise, logdet, split="train" if training else "test")
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite cINN loss; preceding checkpoint retained")
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        total += float(loss.detach()) * len(chunk)
        n_seen += len(chunk)
    return total / n_seen


def export_predictions(flow, cell, genotype, counts, condition_rows, annotations, data, pairs, rows,
                       output, provenance, config, device, task):
    import numpy as np
    import torch
    _, _, _, _, ZINB = backend.classes()
    paired = pairs.set_index("target_cell_id")
    ctrl_rows = paired.loc[data.obs_names[rows], "control_index"].to_numpy(dtype=int)
    pred_path = output.with_name(f".{output.stem}.pred.npy")
    truth_path = output.with_name(f".{output.stem}.truth.npy")
    pred = np.lib.format.open_memmap(pred_path, mode="w+", dtype=np.float32, shape=(len(rows), data.n_vars))
    truth = np.lib.format.open_memmap(truth_path, mode="w+", dtype=np.float32, shape=pred.shape)
    target_sum = float(data.uns["normalization"]["target_sum"])
    torch.manual_seed(config["prediction_seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config["prediction_seed"])
    flow.eval()
    cell.eval()
    genotype.eval()
    cursor = 0
    zero_generated = 0
    with torch.no_grad():
        for positions in batches(np.arange(len(rows)), config["prediction_batch_size"]):
            binary = torch.from_numpy(annotations[condition_rows[rows[positions]]].toarray()).to(device)
            condition = genotype_latent(genotype, binary)
            z = flow.sample(condition).squeeze(-1).squeeze(-1)
            ctrl = torch.from_numpy(counts[ctrl_rows[positions]].toarray()).to(device)
            library = cell.sample_from_posterior_l(ctrl, give_mean=False)
            _, _, rate, dropout = cell.decoder("gene", z, library,
                          torch.zeros((len(positions), 1), dtype=torch.long, device=device), None)
            sampled = ZINB(mu=rate, theta=cell.px_r.exp(), zi_logits=dropout).sample().cpu().numpy()
            zero_generated += int((sampled.sum(axis=1) == 0).sum())
            values = normalize_generated(sampled, data.n_vars, target_sum)
            n = len(positions)
            pred[cursor:cursor+n] = values
            truth[cursor:cursor+n] = data.X[rows[positions]].toarray()
            cursor += n
    if cursor != len(rows):
        raise ValueError("Unexpected prediction row count")
    obs = data.obs.iloc[rows]
    arrays = {"pred": pred, "truth": truth, "gene_names": data.var_names.to_numpy(dtype=str),
              "cell_ids": obs.index.to_numpy(dtype=str), "expression_scale": np.asarray("log1p_normalized"),
              "representation": np.asarray("cell"), "provenance_json": np.asarray(json.dumps(provenance, sort_keys=True)),
              "control_cell_ids": paired.loc[obs.index, "control_cell_id"].to_numpy(dtype=str),
              "train_conditions": np.asarray(sorted(set(data.obs.loc[data.obs.split.eq("train"), "condition"]) - {"ctrl"}), dtype=str),
              "n_zero_generated_cells": np.asarray(zero_generated)}
    for name in ("condition", "batch", "dataset", "cell_line"):
        arrays[name] = obs[name].to_numpy(dtype=str)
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
    if data.uns.get("expression_state") != "log1p_normalized" or not data.var_names.is_unique or not data.obs_names.is_unique:
        raise ValueError("Expected prepared normalized H5AD with unique cell/gene identifiers")
    data.X = sparse.csr_matrix(data.X, dtype=np.float32)
    counts = count_matrix(data)
    data.layers.clear()
    pairs = prediction_pairs(data, args.pairs_dir / task / f"{key}.npz", task, key)
    wanted = set(data.obs_names[~data.obs.is_control.to_numpy(dtype=bool)])
    if len(pairs) != len(wanted) or set(pairs.target_cell_id) != wanted:
        raise ValueError("Shared pair manifest must cover every perturbed cell")
    code_files = [Path(__file__), HERE / "backend.py", ROOT / "run_baseline/common.py", ROOT / "run_baseline/artifacts.py",
                  ROOT / "run_baseline/match.py", *sorted((HERE / "scvi071").rglob("*.py")),
                  backend.SOURCE / "perturbnet/genotypevae/genotypeVAE.py", *sorted((backend.SOURCE / "perturbnet/net2net/modules").rglob("*.py"))]
    provenance = {"model": "PerturbNet", "task": task, "dataset": key, "config": config,
                  "torch_version": torch.__version__, "numpy_version": np.__version__,
                  "input_sha256": sha256(source), "pair_signature": pairs.attrs["matching"]["pairs_signature"],
                  "prior_sha256": {p.name: sha256(p) for p in [args.prior / "gene.npy", args.prior / "sparse_gene_anno_matrix.npz", args.prior / "model_params.pt"]},
                  "code_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in code_files}}
    signature = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False) if not prediction_only and checkpoint.exists() else None
    if saved is not None and saved["signature"] != signature:
        raise ValueError("Checkpoint data/config/code changed; use a different output directory")
    conditions, annotations = load_annotations(data, args.prior)
    cond_map = {c: i for i, c in enumerate(conditions)}
    condition_rows = np.asarray([cond_map[c] for c in data.obs.condition.astype(str)])
    rows = {split: np.flatnonzero(data.obs.split.eq(split).to_numpy()) for split in ("train", "val", "test")}
    if any(not len(value) for value in rows.values()):
        raise ValueError("Empty train/val/test split")
    test_rows = rows["test"][~data.obs.is_control.iloc[rows["test"]].to_numpy(dtype=bool)]
    log_totals = np.log(np.asarray(counts[rows["train"]].sum(axis=1)).ravel())
    prior_mean, prior_var = float(log_totals.mean()), float(log_totals.var())
    if not np.isfinite(prior_var) or prior_var <= 0:
        raise ValueError("Training library-size prior has zero/nonfinite variance")
    genotype, cell, nll = backend.build(counts.shape[1], config, device, args.prior)
    optimizer = torch.optim.Adam(cell.parameters(), lr=config["scvi_lr"], eps=config["scvi_eps"], weight_decay=config["scvi_weight_decay"])
    stage, last_epoch, history = "scvi", 0, []
    flow = None
    if saved is not None:
        cell.load_state_dict(saved["cell"])
        stage, last_epoch, history = saved["stage"], saved["epoch"], saved["history"]
        if stage == "scvi":
            optimizer.load_state_dict(saved["optimizer"])
        else:
            flow = backend.build_flow(config, device)
            flow.load_state_dict(saved["flow"])
            optimizer = torch.optim.Adam(flow.parameters(), lr=config["flow_lr"], betas=tuple(config["flow_betas"]), amsgrad=config["flow_amsgrad"])
            optimizer.load_state_dict(saved["optimizer"])
        restore_rng(saved["rng"], device)
        del saved
        print(f"[Resume] {key}: stage={stage}, completed epoch={last_epoch}", flush=True)

    def checkpoint_epoch(current_stage, epoch):
        if prediction_only:
            return
        payload = {"signature": signature, "stage": current_stage, "epoch": epoch,
                   "cell": cell.state_dict(), "flow": flow.state_dict() if flow is not None else None,
                   "optimizer": optimizer.state_dict(), "history": history, "rng": rng_state()}
        save_checkpoint(checkpoint, payload)
        atomic_json(log_path, {"provenance": provenance, "stage": current_stage, "completed_epoch": epoch, "history": history})

    if stage == "scvi":
        if last_epoch == 0:
            for split in ("train", "val"):
                value = scvi_epoch(cell, counts, rows[split], prior_mean, prior_var, config, device, 0)
                history.append({"stage": "scvi_initial", "split": split, "elbo_loss": value})
        for epoch in range(last_epoch + 1, config["scvi_epochs"] + 1):
            value = scvi_epoch(cell, counts, rows["train"], prior_mean, prior_var, config, device, epoch, optimizer)
            record = {"stage": "scvi", "epoch": epoch, "train_loss": value}
            if epoch % config["scvi_validation_frequency"] == 0 or epoch == config["scvi_epochs"]:
                record["train_elbo"] = scvi_epoch(cell, counts, rows["train"], prior_mean, prior_var, config, device, epoch)
                record["validation_elbo"] = scvi_epoch(cell, counts, rows["val"], prior_mean, prior_var, config, device, epoch)
            history.append(record)
            checkpoint_epoch("scvi", epoch)
            print(f"[{key}] scVI {epoch}/{config['scvi_epochs']} loss={value:.6f}", flush=True)
        cell.eval().requires_grad_(False)
        # The original tutorial explicitly reseeds before constructing cINN.
        torch.manual_seed(config["seed"])
        np.random.seed(config["seed"])
        flow = backend.build_flow(config, device)
        optimizer = torch.optim.Adam(flow.parameters(), lr=config["flow_lr"], betas=tuple(config["flow_betas"]), amsgrad=config["flow_amsgrad"])
        stage, last_epoch = "flow", 0
        checkpoint_epoch("flow", 0)
    cell.eval().requires_grad_(False)
    order = {split: np.random.RandomState(config["seed"]).permutation(rows[split]) for split in ("train", "val")}
    for epoch in range(last_epoch + 1, config["flow_epochs"] + 1):
        train_loss = flow_epoch(flow, cell, genotype, nll, counts, condition_rows, annotations, order["train"], config, device, optimizer)
        val_loss = flow_epoch(flow, cell, genotype, nll, counts, condition_rows, annotations, order["val"], config, device)
        history.append({"stage": "flow", "epoch": epoch, "train_loss": train_loss, "validation_loss": val_loss})
        checkpoint_epoch("flow", epoch)
        print(f"[{key}] cINN {epoch}/{config['flow_epochs']} train={train_loss:.6f} val={val_loss:.6f}", flush=True)
    # Repair readable history after a crash between checkpoint and JSON publication.
    if not prediction_only:
        atomic_json(log_path, {"provenance": provenance, "stage": "complete", "history": history})
    export_predictions(flow, cell, genotype, counts, condition_rows, annotations, data, pairs,
                       test_rows, output, provenance, config, device, task)
    evaluate_npz(output, reference_h5ad=source, write_report=not prediction_only)
    cleanup(output, checkpoint)
    print(f"[Complete] {key}: {output}", flush=True)


def main(task):
    parser = argparse.ArgumentParser(description=f"PerturbNet {task}: original scVI + cINN, two-stage recovery")
    parser.add_argument("--gpu", help="Physical GPU index or cpu; default run_baseline/runtime.json")
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--division-root", type=Path, default=ROOT / "divide/result")
    parser.add_argument("--output-dir", type=Path, default=HERE / "result")
    parser.add_argument("--pairs-dir", type=Path, default=ROOT / "run_baseline/pairs")
    parser.add_argument("--prior", type=Path, default=ROOT / "baseline_priori/genotypeVAE")
    choices = ADAMSON_FOLDS if task == ADAMSON_BATCH else (SINGLE_KEYS if task == "unseen_pert" else ("norman",))
    parser.add_argument("--datasets", nargs="+", choices=choices, default=list(choices))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if config["model_selection"] != "last_epoch_each_stage" or not config["genotype_frozen"]:
        raise ValueError("Preserve last-epoch prediction and frozen pretrained genotypeVAE")
    if not config["include_other_counts"] or config["prediction_mode"] != "conditional_sample_with_paired_control_library":
        raise ValueError("Expected full-library mass preservation and shared-control library sampling")
    if config["num_workers"] != 0 or config["scvi_batch_size"] < 3 or config["flow_batch_size"] < 2:
        raise ValueError("Use num_workers=0, scVI batch>=3 and flow batch>=2")
    if min(config["scvi_epochs"], config["flow_epochs"], config["scvi_validation_frequency"], config["scvi_kl_warmup_epochs"], config["prediction_batch_size"]) < 1:
        raise ValueError("Epoch/frequency/batch counts must be positive")
    if config["scvi_n_latent"] != config["flow_conditioning_dim"] or config["flow_conditioning_dim"] != 10:
        raise ValueError("Released genotypeVAE and default cell/condition latent dimensions are 10")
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
