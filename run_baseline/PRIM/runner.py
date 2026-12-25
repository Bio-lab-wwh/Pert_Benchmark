"""PRIM adapter for fixed benchmark splits, shared control pairs and NPZ output.

Imports the repository's Model/loss_fct unchanged. Implements the original
Adam/StepLR/clipping and minimum-validation-DE-MSE selection with epoch recovery.
All imports that can initialize CUDA occur after configure_gpu in main().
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
from run_baseline.PRIM.upstream import load_model, load_utils, load_data_utils

HERE = Path(__file__).resolve().parent
UPSTREAM = ROOT / "baseline_model/PRIM-main"
SINGLE_KEYS = ("adamson", "nan_gwas", "nan_rqc", "xu", "yao_kd", "yao_ko")


def upstream_condition(condition):
    """PRIM utilities expect single perturbations as GENE+ctrl."""
    return condition if condition == "ctrl" or "+" in condition else condition + "+ctrl"


def go_edge_table(terms, k, threshold=0.1):
    """Match make_GO then groupby(target).nlargest(k+1), including self loops."""
    import pandas as pd
    records = []
    names = sorted(terms)
    for source in names:
        for target in names:
            union = len(terms[source] | terms[target])
            weight = len(terms[source] & terms[target]) / union if union else 0.0
            if weight > threshold:
                records.append((source, target, weight))
    table = pd.DataFrame(records, columns=["source", "target", "importance"])
    selected = [group.nlargest(k + 1, "importance") for _, group in table.groupby("target", sort=True)]
    return pd.concat(selected, ignore_index=True) if selected else table


def coexpression_edges(correlation, genes, k, threshold):
    """Preserve upstream row-wise top-(k+1), source/target and strict threshold."""
    import numpy as np
    import pandas as pd
    indices = np.argsort(correlation)[:, -(k + 1):]
    values = np.sort(correlation)[:, -(k + 1):]
    records = [(genes[int(indices[i, j])], genes[i], float(values[i, j]))
               for i in range(len(genes)) for j in range(indices.shape[1])
               if values[i, j] > threshold]
    return pd.DataFrame(records, columns=["source", "target", "importance"])


def coexpression_table(data, config):
    """Sparse sufficient statistics avoid upstream's dense cells-by-genes copy.

    Original graph uses training conditions whose PRIM label contains 'ctrl':
    controls AND single perturbations, excluding combinations. Keep that rule.
    """
    import numpy as np
    labels = data.obs.condition.astype(str).map(upstream_condition)
    selected = data.obs.split.eq("train") & labels.str.contains("ctrl", regex=False)
    rows = np.flatnonzero(selected.to_numpy())
    if len(rows) < 2:
        raise ValueError("At least two eligible training cells needed for coexpression")
    n_genes = data.n_vars
    sums = np.zeros(n_genes, dtype=np.float64)
    products = np.zeros((n_genes, n_genes), dtype=np.float64)
    chunk = config["statistics_chunk_rows"]
    for start in range(0, len(rows), chunk):
        x = data.X[rows[start:start+chunk]].astype(np.float64)
        sums += np.asarray(x.sum(axis=0)).ravel()
        products += (x.T @ x).toarray()
    products -= np.outer(sums, sums) / len(rows)
    variance = np.maximum(np.diag(products), 0)
    denominator = np.sqrt(np.outer(variance, variance))
    corr = np.zeros_like(products)
    np.divide(products, denominator, out=corr, where=denominator > 0)
    corr = np.abs(np.clip(corr, -1, 1))
    print(f"[Coexpression] {len(rows)} training control/single-perturbation cells", flush=True)
    return coexpression_edges(corr, list(data.var_names),
                              config["num_similar_genes_co_express_graph"], config["coexpress_threshold"])


def build_model(data, go_path, config, device):
    Model = load_model().Model
    GeneSimNetwork = load_utils().GeneSimNetwork
    with go_path.open("rb") as stream:
        go = pickle.load(stream)
    ids = data.uns.get("prior_target_identifiers", {})
    aliases = dict(zip(ids.get("gene_name", []), ids.get("GO", [])))
    genes = list(map(str, data.var_names))
    terms = {g: set(go[aliases.get(g, g)]) for g in genes if aliases.get(g, g) in go}
    perts = sorted(terms)
    targets = {g for c in data.obs.condition.astype(str) if c != "ctrl" for g in c.split("+")}
    if not targets <= set(perts):
        raise ValueError(f"Targets missing GO annotations: {sorted(targets - set(perts))}")
    go_table = go_edge_table(terms, config["num_similar_genes_go_graph"], config["go_jaccard_threshold"])
    co_table = coexpression_table(data, config)
    if go_table.empty or co_table.empty:
        raise ValueError("Empty GO/coexpression graph; inspect the input expression/annotations")
    go_net = GeneSimNetwork(go_table, perts, {g: i for i, g in enumerate(perts)})
    co_net = GeneSimNetwork(co_table, genes, {g: i for i, g in enumerate(genes)})
    kwargs = {k: config[k] for k in ("hidden_size", "num_go_gnn_layers", "num_gene_gnn_layers",
              "decoder_hidden_size", "direction_lambda", "no_perturb")}
    kwargs.update(num_genes=len(genes), num_perts=len(perts), device=device,
                  G_go=go_net.edge_index, G_go_weight=go_net.edge_weight,
                  G_coexpress=co_net.edge_index, G_coexpress_weight=co_net.edge_weight)
    print(f"[Graphs] GO nodes={len(perts)}, GO edges={len(go_table)}, coexpression edges={len(co_table)}", flush=True)
    return Model(kwargs).to(device), perts


def training_statistics(data, config):
    """Compute training nonzero filters and real train/val Top-20 DE rankings.

    Use upstream get_DE_genes/Scanpy (absolute t-test ranking against controls).
    Test expression is never supplied. These diagnostic rankings are distinct
    from the benchmark's batch-matched MWU test-DE caches.
    """
    import anndata as ad
    import numpy as np
    get_DE_genes = load_data_utils().get_DE_genes
    conditions = data.obs.condition.astype(str)
    train = data.obs.split.eq("train").to_numpy()
    ctrl_rows = np.flatnonzero(train & data.obs.is_control.to_numpy(dtype=bool))
    if not len(ctrl_rows):
        raise ValueError("No training controls")
    control = np.asarray(data.X[ctrl_rows].mean(axis=0)).ravel().astype(np.float32)
    filters = {}
    for condition in sorted(set(conditions[train]) - {"ctrl"}):
        positions = np.flatnonzero(train & conditions.eq(condition).to_numpy())
        indices = np.flatnonzero(np.asarray(data.X[positions].mean(axis=0)).ravel() != 0)
        if not len(indices):
            raise ValueError(f"No expressed genes in training condition {condition}")
        filters[upstream_condition(condition)] = indices
    keep = data.obs.split.isin(["train", "val"]).to_numpy()
    # Do not duplicate count layers or unrelated uns when preparing rankings.
    stats = ad.AnnData(data.X[keep].copy(), obs=data.obs.loc[keep].copy(), var=data.var.copy())
    stats.obs["condition"] = stats.obs.condition.astype(str).map(upstream_condition)
    stats.obs["cell_type"] = stats.obs.cell_line.astype(str)
    stats.var["gene_name"] = stats.var_names.astype(str)
    print("[DE ranking] upstream absolute t-test on training/validation conditions only", flush=True)
    stats = get_DE_genes(stats, skip_calc_de=False)
    ranks = stats.uns["rank_genes_groups_cov_all"]
    de_indices = {}
    for label, name in stats.obs[["condition", "condition_name"]].drop_duplicates().itertuples(index=False, name=None):
        if label == "ctrl":
            continue
        # Upstream uses np.where(isin(...)): panel order, not ranked order.
        de_indices[str(label)] = np.flatnonzero(data.var_names.isin(ranks[str(name)][:config["num_de_genes"]]))
    return control, filters, de_indices


def make_loaders(data, pairs, perts, de_indices, config):
    import numpy as np
    import torch
    from torch.utils.data import Dataset
    from torch_geometric.data import Data
    from torch_geometric.loader import DataLoader
    mapping = {g: i for i, g in enumerate(perts)}
    control_rows = np.arange(data.n_obs)
    control_rows[pairs.target_index.to_numpy()] = pairs.control_index.to_numpy()

    class Cells(Dataset):
        def __init__(self, rows):
            self.rows = rows

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            row = int(self.rows[index])
            condition = str(data.obs.condition.iloc[row])
            label = upstream_condition(condition)
            pert_idx = [-1] if condition == "ctrl" else [mapping[g] for g in condition.split("+")]
            x = data.X[control_rows[row]].toarray().astype(np.float32)
            y = data.X[row].toarray().astype(np.float32)
            return Data(x=torch.from_numpy(x.T), y=torch.from_numpy(y),
                        pert_idx=pert_idx, pert=label, num_nodes=data.n_vars)

    loaders, rows = {}, {}
    for split in ("train", "val", "test"):
        mask = data.obs.split.eq(split).to_numpy(copy=True)
        if split != "train":
            mask &= ~data.obs.is_control.to_numpy(dtype=bool)
        rows[split] = np.flatnonzero(mask)
        if not len(rows[split]):
            raise ValueError(f"Empty {split} split")
        # Upstream actually passes batch_size to ALL three loaders, despite
        # accepting a test_batch_size argument. Reproduce that implementation.
        loaders[split] = DataLoader(Cells(rows[split]), batch_size=config["batch_size"],
                                   shuffle=split != "test", drop_last=split == "train",
                                   num_workers=0)
    if not len(loaders["train"]):
        raise ValueError("Training has fewer than batch_size rows with upstream drop_last=True")
    return loaders, rows


def train_one_epoch(model, loader, optimizer, ctrl, filters, config, device, epoch):
    import torch
    loss_fct = load_utils().loss_fct
    model.train()
    total = 0.0
    for step, batch in enumerate(loader):
        batch = batch.to(device)
        optimizer.zero_grad()
        loss = loss_fct(model(batch), batch.y, batch.pert, ctrl=ctrl,
                        dict_filter=filters, direction_lambda=config["direction_lambda"])
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite PRIM loss; previous epoch checkpoint retained")
        loss.backward()
        torch.nn.utils.clip_grad_value_(model.parameters(), config["clip_grad_value"])
        optimizer.step()
        total += float(loss.detach())
        if step % 50 == 0:
            print(f"[Train] epoch={epoch} step={step+1}/{len(loader)} loss={float(loss.detach()):.6f}", flush=True)
    return total / len(loader)


def centroid_metrics(model, loader, de_indices, device):
    """Same per-condition mean-expression MSE as upstream compute_metrics.

    Stream sums rather than storing every train/val prediction. Controls enter
    overall MSE but are excluded from DE-MSE, matching compute_metrics.
    """
    import numpy as np
    import torch
    model.eval()
    sums = {}
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred = model(batch).cpu().numpy()
            truth = batch.y.cpu().numpy()
            labels = np.asarray(batch.pert)
            for condition in set(labels):
                select = labels == condition
                if condition not in sums:
                    sums[condition] = [np.zeros(pred.shape[1]), np.zeros(pred.shape[1]), 0]
                item = sums[condition]
                item[0] += pred[select].astype(np.float64).sum(axis=0)
                item[1] += truth[select].astype(np.float64).sum(axis=0)
                item[2] += int(select.sum())
    overall, de = [], []
    for condition, (pred, truth, count) in sums.items():
        error = (pred / count - truth / count) ** 2
        overall.append(float(error.mean()))
        if condition != "ctrl":
            de.append(float(error[de_indices[condition]].mean()))
    if not de or not np.isfinite(de).all():
        raise ValueError("No finite Top-20 DE validation/training metric")
    return {"mse": float(np.mean(overall)), "mse_de": float(np.mean(de))}


def export_predictions(model, loader, data, rows, pairs, path, provenance, task, device, best_epoch):
    import numpy as np
    import torch
    pred_path = path.with_name(f".{path.stem}.pred.npy")
    truth_path = path.with_name(f".{path.stem}.truth.npy")
    shape = (len(rows), data.n_vars)
    pred = np.lib.format.open_memmap(pred_path, mode="w+", dtype=np.float32, shape=shape)
    truth = np.lib.format.open_memmap(truth_path, mode="w+", dtype=np.float32, shape=shape)
    model.eval()
    cursor = 0
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            values = model(batch).cpu().numpy()
            observed = batch.y.cpu().numpy()
            if not np.isfinite(values).all() or not np.isfinite(observed).all():
                raise ValueError("Nonfinite test predictions/truth; checkpoint retained")
            n = len(values)
            pred[cursor:cursor+n], truth[cursor:cursor+n] = values, observed
            cursor += n
    if cursor != shape[0]:
        raise ValueError("Test prediction row count changed")
    obs = data.obs.iloc[rows]
    arrays = {"pred": pred, "truth": truth, "gene_names": data.var_names.to_numpy(dtype=str),
              "cell_ids": obs.index.to_numpy(dtype=str), "expression_scale": np.asarray("log1p_normalized"),
              "representation": np.asarray("cell"), "best_epoch": np.asarray(best_epoch),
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
    """Remove only this runner's temporary files after successful evaluation."""
    checkpoint.unlink(missing_ok=True)
    for name in (f".{output.stem}.pred.npy", f".{output.stem}.truth.npy"):
        output.with_name(name).unlink(missing_ok=True)
    # SIGKILL can leave an unfinished atomic checkpoint from an earlier PID.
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
    # Import before seeding; GPR.py uses torch.manual_seed(0), reproduced below.
    load_model()
    if physical_gpu != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("Requested GPU unavailable; --gpu cpu explicitly selects CPU")
    device = torch.device("cpu" if physical_gpu == "cpu" else "cuda:0")
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config["seed"])
        # Fail before expensive GO/statistics preparation on incompatible GPUs.
        torch.zeros(1, device=device)
        torch.cuda.synchronize()
    data = ad.read_h5ad(source)
    if data.uns.get("expression_state") != "log1p_normalized":
        raise ValueError("Expected prepared log1p_normalized expression; no normalization performed")
    data.X = sparse.csr_matrix(data.X, dtype=np.float32)
    # Training/prediction only consume normalized X; release unused counts.
    data.layers.clear()
    if not data.var_names.is_unique or not data.obs_names.is_unique:
        raise ValueError("Gene and cell identifiers must be unique")
    pairs = prediction_pairs(data, args.pairs_dir / task / f"{key}.npz", task, key)
    wanted = set(data.obs_names[~data.obs.is_control.to_numpy(dtype=bool)])
    if len(pairs) != len(wanted) or set(pairs.target_cell_id) != wanted:
        raise ValueError("Shared manifest must cover all perturbation rows, across train/val/test")
    provenance = {"model": "PRIM", "dataset": key, "task": task, "config": config,
                  "torch_version": torch.__version__, "numpy_version": np.__version__,
                  "input_sha256": sha256(source), "go_sha256": sha256(args.go),
                  "pair_signature": pairs.attrs["matching"]["pairs_signature"],
                  "code_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in [
                      Path(__file__), ROOT / "run_baseline/common.py", ROOT / "run_baseline/artifacts.py",
                      ROOT / "run_baseline/match.py", HERE / "upstream.py", *sorted(UPSTREAM.glob("*.py"))]}}
    signature = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    # Reject incompatible checkpoints before rebuilding graphs/statistics.
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False) if not prediction_only and checkpoint.exists() else None
    if saved is not None and saved["signature"] != signature:
        raise ValueError("Checkpoint data/config/code changed; use a different output directory")
    model, perts = build_model(data, args.go, config, device)
    if saved is None:
        ctrl_array, filters, de_indices = training_statistics(data, config)
    else:
        ctrl_array, filters, de_indices = saved["ctrl"], saved["filters"], saved["de_indices"]
    ctrl = torch.as_tensor(ctrl_array, device=device)
    loaders, rows = make_loaders(data, pairs, perts, de_indices, config)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=config["scheduler_step_size"], gamma=config["scheduler_gamma"])
    history, start, best_value, best_epoch, best_state = [], 1, float("inf"), None, None
    if saved is not None:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history, start = saved["history"], saved["epoch"] + 1
        best_value, best_epoch, best_state = saved["best_value"], saved["best_epoch"], saved["best_model"]
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        del saved
        print(f"[Resume] {key}: epoch {start}, best epoch {best_epoch}", flush=True)
    for epoch in range(start, config["epochs"] + 1):
        lr = optimizer.param_groups[0]["lr"]
        loss = train_one_epoch(model, loaders["train"], optimizer, ctrl, filters, config, device, epoch)
        scheduler.step()
        train_metrics = centroid_metrics(model, loaders["train"], de_indices, device)
        val_metrics = centroid_metrics(model, loaders["val"], de_indices, device)
        if val_metrics["mse_de"] < best_value:
            best_value, best_epoch = val_metrics["mse_de"], epoch
            best_state = {k: value.detach().cpu().clone() for k, value in model.state_dict().items()}
        history.append({"epoch": epoch, "lr": lr, "loss": loss, "train": train_metrics, "validation": val_metrics})
        if not prediction_only:
            payload = {"signature": signature, "epoch": epoch, "model": model.state_dict(),
                       "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                       "best_model": best_state, "best_value": best_value, "best_epoch": best_epoch,
                       "ctrl": ctrl_array, "filters": filters, "de_indices": de_indices, "history": history,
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
            atomic_json(log_path, {"provenance": provenance, "history": history, "best_epoch": best_epoch,
                                   "best_validation_mse_de": best_value})
        print(f"[{key}] epoch={epoch}/{config['epochs']} train={train_metrics} val={val_metrics} best={best_epoch}", flush=True)
    if best_state is None:
        raise ValueError("No valid best model; checkpoint retained")
    model.load_state_dict(best_state)
    export_predictions(model, loaders["test"], data, rows["test"], pairs, output,
                       provenance, task, device, best_epoch)
    evaluate_npz(output, reference_h5ad=source, write_report=not prediction_only)
    cleanup_completed(output, checkpoint)
    print(f"[Complete] {key}: {output}", flush=True)


def main(task):
    parser = argparse.ArgumentParser(description=f"PRIM {task}: shared pairs, best-DE validation, resumable epochs")
    parser.add_argument("--gpu", help="Physical GPU index or cpu; default from run_baseline/runtime.json")
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--division-root", type=Path, default=ROOT / "divide/result")
    parser.add_argument("--output-dir", type=Path, default=HERE / "result")
    parser.add_argument("--pairs-dir", type=Path, default=ROOT / "run_baseline/pairs")
    parser.add_argument("--go", type=Path, default=ROOT / "baseline_priori/go/gene2go_all.pkl")
    choices = ADAMSON_FOLDS if task == ADAMSON_BATCH else (SINGLE_KEYS if task == "unseen_pert" else ("norman",))
    parser.add_argument("--datasets", nargs="+", choices=choices, default=list(choices))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    if not config["validate_every_epoch"] or config["model_selection"] != "minimum_validation_mse_de":
        raise ValueError("Preserve upstream per-epoch validation and minimum DE-MSE selection")
    if config["no_perturb"] or config["default_pert_graph"]:
        raise ValueError("PRIM reproduction follows main.py: no_perturb=False, default_pert_graph=False")
    if config["num_workers"] != 0 or config["batch_size"] < 2:
        raise ValueError("Use num_workers=0 and batch_size>=2 (upstream BatchNorm)")
    if config["epochs"] < 1 or config["statistics_chunk_rows"] < 1:
        raise ValueError("epochs and statistics_chunk_rows must be positive")
    if config["go_node_universe"] != "panel_genes_with_go_annotations":
        raise ValueError("Unsupported GO node universe")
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
