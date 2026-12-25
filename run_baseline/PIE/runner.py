"""PIE seven-source benchmark: fixed splits, official fit policy, compact NPZ export."""
from __future__ import annotations

from copy import deepcopy
import gc
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import traceback
import argparse

import numpy as np

from run_baseline.common import ROOT, configure_gpu
from run_baseline.artifacts import atomic_json, atomic_npz, sha256
from run_baseline.PIE.data import SINGLE_KEYS, CELL_KEYS, prepare_job, remove_staging_parts
from run_baseline.PIE.fingerprints import FingerprintCache, PERFORMANCE_KEYS, legacy_signature

HERE = Path(__file__).resolve().parent
UPSTREAM = ROOT / "baseline_model/pie-main"
DEFAULT_SOURCES = ("esm2", "ncbi_text", "string_space", "depmap_gene_effect", "context_text", "perturbation_text")


def deep_update(target, changes):
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            deep_update(target[key], value)
        else:
            target[key] = deepcopy(value)
    return target


def validate_config(config):
    for name, value in (("prepare_workers", 2), ("prepare_checkpoint_rows", 64),
                        ("prepare_control_cache_mb", 128), ("reuse_file_hashes", True),
                        ("detach_on_disconnect", True)):
        config.setdefault(name, value)
    for name in ("prepare_workers", "prepare_checkpoint_rows", "prepare_control_cache_mb"):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    for name in ("reuse_file_hashes", "detach_on_disconnect"):
        if type(config[name]) is not bool:
            raise ValueError(f"{name} must be boolean")
    config.setdefault("missing_gene_text", "zero")
    if config["missing_gene_text"] not in {"error", "zero"}:
        raise ValueError("missing_gene_text must be 'error' or 'zero'")
    if config["sources"] != list(DEFAULT_SOURCES):
        raise ValueError("This benchmark uses six official input sources including ncbi_text, plus gene_text")
    for key in ("de_gene_chunk", "max_rank_elements"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not isinstance(config["context_aliases"], dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in config["context_aliases"].items()):
        raise ValueError("context_aliases must be a string-to-string map")
    overrides = config["official_overrides"]
    allowed = {"data", "model", "optimizer", "scheduler", "trainer", "logger", "seed"}
    if set(overrides) - allowed:
        raise ValueError("Unsupported official configuration section")
    if set(overrides.get("data", {})) - {"batch_size", "num_workers", "fdr_threshold", "delta_p", "evidence"}:
        raise ValueError("Data paths, sources and splits are controlled by the benchmark adapter")


def source_fingerprints(args):
    result = {}
    for name in (*DEFAULT_SOURCES, "gene_text"):
        folder = args.source_root / name
        if not (folder / "meta.json").is_file():
            hint = "; run baseline_priori/ncbi.py in the IDE first" if name == "ncbi_text" else ""
            raise FileNotFoundError(f"Missing completed PIE source: {folder}{hint}")
        metadata = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        if metadata["name"] != name:
            raise ValueError(f"Wrong source metadata in {folder}")
        names = ["meta.json", "embeddings.npy"]
        if metadata["layout"] == "token":
            names.append("offsets.npy")
        if (folder / "aliases.yaml").is_file():
            names.append("aliases.yaml")
        if (folder / "download_report.json").is_file():
            report = json.loads((folder / "download_report.json").read_text(encoding="utf-8"))
            if report.get("status") != "complete":
                raise ValueError(f"Incomplete source download: {folder}")
            names.append("download_report.json")
        digest = args.fingerprint_cache.digest if hasattr(args, "fingerprint_cache") else sha256
        result[name] = {filename: digest(folder / filename) for filename in names}
    return result


def provenance_for(key, task, args, config):
    keys = CELL_KEYS if task == "unseen_cell" else (key,)
    files = [args.division_root / task / f"{ds}.h5ad" for ds in keys]
    if task == "unseen_cell":
        files.append(args.division_root / task / f"fold_{key}.json")
    code = [*sorted(p for p in HERE.glob("*.py") if not p.name.startswith("test_")),
            ROOT / "run_baseline/artifacts.py", ROOT / "run_baseline/common.py",
            ROOT / "divide/_common.py", *sorted((UPSTREAM / "src/pie").rglob("*.py")),
            *sorted((UPSTREAM / "src/pie/configs").rglob("*.yaml"))]
    sources = args.source_fingerprints if hasattr(args, "source_fingerprints") else source_fingerprints(args)
    digest = args.fingerprint_cache.digest if hasattr(args, "fingerprint_cache") else sha256
    provenance = {"task": task, "dataset_or_fold": key,
                  "config": {k: v for k, v in config.items() if k not in PERFORMANCE_KEYS},
                  "inputs": {p.name: digest(p) for p in files}, "sources": sources,
                  "annotation_sha256": sha256(args.gene_annotation),
                  "code_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in code},
                  "variant": "PIE_seven_sources",
                  "adaptations": {
                      "ncbi_text": "official token vectors; local subset covers prepared panels and perturbation members; unavailable official keys stay masked",
                      "combinations": "concatenate constituent prior tokens; original single-target loss rule returns -1 for combinations",
                      "context": "cell_line/batch/split IDs; context_text uses real cell identity; no substitute cell line for a missing context",
                      "supervision": "MWU and whole-panel BH separately on training and validation cells versus batch-matched training controls",
                      "evidence": "official training-only evidence, own-row exclusion; split-qualified contexts keep source validation labels disjoint",
                      "gene_text": {"missing_policy": config["missing_gene_text"],
                                    "alignment": "unambiguous HGNC aliases; full evaluation panel retained",
                                    "fallback": "zero missing text queries; official control/training-evidence decoder unchanged"},
                      "prediction": "one batch mean per test condition/batch; maximum(control_mean + native_delta_p, 0)",
                      "distribution": "no cell distribution synthesized; cellular Wasserstein undefined",
                      "resume": "official Lightning state plus RNG; interrupted mid-epoch dataloader stream can replay batches"}}
    signature = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    return provenance, signature


def remove_work(work, folder, key):
    """Only this adapter's exact per-job directory can be recursively removed."""
    expected = folder.resolve() / f".{key}.work"
    if work.resolve() != expected or work.is_symlink():
        raise ValueError("Refusing cleanup outside the owned PIE work directory")
    if work.exists():
        shutil.rmtree(work)


def make_train_config(key, task, work, args, config, prepared, physical_gpu):
    import yaml
    from omegaconf import OmegaConf
    from pie.config import TrainConfig
    base = yaml.safe_load((UPSTREAM / "src/pie/configs/train.yaml").read_text(encoding="utf-8"))
    recipe = yaml.safe_load((UPSTREAM / "src/pie/configs/experiment/replogle_wdataset.yaml").read_text(encoding="utf-8"))
    base.pop("defaults")
    deep_update(base, recipe)
    deep_update(base, config["official_overrides"])
    base.update(experiment_name=f"benchmark/{task}/{key}", run_dir=str((work / "run").resolve()),
                overwrite=False, resume=(work / "run/last.ckpt").is_file())
    base["data"].update(preprocessed_dirs=prepared["dirs"], dataset_weights=prepared["dataset_weights"],
                         split_dir=str(work.resolve()),
                         source_dirs={name: str((args.source_root / name).resolve()) for name in config["sources"]},
                         gene_text_dir=str((args.source_root / "gene_text").resolve()), aliases_path=None)
    if physical_gpu == "cpu":
        base["trainer"].update(accelerator="cpu", precision="32-true")
    trainer = base["trainer"]
    if trainer["devices"] != 1 or trainer["num_nodes"] != 1:
        raise ValueError("Sequential benchmark runner uses one visible GPU; set devices=num_nodes=1")
    if base["data"]["num_workers"] != 0:
        raise ValueError("Use num_workers=0 for the benchmark lookup and bounded cache lifetime")
    if base["logger"]["enabled"]:
        raise ValueError("This space-limited runner disables external experiment logging")
    if not 1 <= trainer["val_every_n_steps"] <= trainer["max_steps"]:
        raise ValueError("At least one validation must occur within max_steps")
    if trainer["max_steps"] % trainer["val_every_n_steps"]:
        raise ValueError("max_steps must align with validation so a final best checkpoint is available")
    if trainer["accumulate_grad_batches"] < 1 or base["data"]["batch_size"] < 1:
        raise ValueError("batch_size and accumulate_grad_batches must be positive")
    resolved = OmegaConf.to_container(OmegaConf.create(base), resolve=True)
    return TrainConfig.model_validate(resolved)


def expression_predictions(plan, outputs):
    lookup = {tuple(map(str, row)): i for i, row in enumerate(zip(
        plan["control_dataset"], plan["control_cell_line"], plan["control_batch"]))}
    means = np.stack([plan["control_mean"][lookup[tuple(map(str, row))]] for row in zip(
        plan["dataset"], plan["cell_line"], plan["batch"])])
    return np.maximum(means + outputs["delta_p_pred"], 0.0).astype(np.float32)


def run_dataset(key, task, args, config, physical_gpu):
    from evaluate.evaluation import evaluate_npz
    provenance, signature = provenance_for(key, task, args, config)
    folder = args.output_dir / task
    folder.mkdir(parents=True, exist_ok=True)
    work = folder / f".{key}.work"
    output = folder / f"{key}.npz"
    reference = args.division_root / task / f"{key}.h5ad"
    fold = key if task == "unseen_cell" else None
    if output.exists():
        with np.load(output, allow_pickle=False) as saved:
            if str(saved["signature"].item()) not in (signature, legacy_signature(provenance, HERE, ROOT)):
                raise ValueError("Existing NPZ has different input/config/code; use a new --output-dir")
        evaluate_npz(output, reference_h5ad=reference, fold=fold)
        remove_work(work, folder, key)
        print(f"[Complete/skip] {key}: existing result verified", flush=True)
        return
    manifest = work / "job.json"
    if manifest.is_file():
        previous_signature = json.loads(manifest.read_text(encoding="utf-8"))["signature"]
        if previous_signature != signature and previous_signature == legacy_signature(provenance, HERE, ROOT):
            print(f"[Migrate] {key}: verified previous code revision AND identical inputs/config; retaining completed preparation", flush=True)
            atomic_json(manifest, {"signature": signature})
        elif previous_signature != signature:
            # Preparation itself can cost hours even before a checkpoint exists.
            # Keep unknown revisions intact instead of silently destroying them.
            raise ValueError(
                f"Recovery workspace input/config/code identity changed: {work}. "
                "All preparation/checkpoints retained. Only the verified previous "
                "revision is migrated automatically; otherwise use a new --output-dir."
            )
    elif work.exists():
        raise ValueError(f"Unrecognized recovery directory: {work}")
    else:
        work.mkdir()
        atomic_json(manifest, {"signature": signature})
    # All caches live under this job and can be removed after successful evaluation.
    os.environ["PIE_CACHE_DIR"] = str((work / "cache").resolve())
    os.environ["PIE_DATA_ROOT"] = str(work.resolve())
    os.environ["PIE_RUNS_ROOT"] = str((work / "run").resolve())
    import torch
    if physical_gpu != "cpu":
        if not torch.cuda.is_available():
            raise RuntimeError("GPU unavailable; --gpu cpu is supported for small integration tests")
        precision = config["official_overrides"].get("trainer", {}).get("precision", "bf16-mixed")
        if precision == "bf16-mixed" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("Official bf16 precision unavailable; explicitly configure trainer.precision=32-true")
    prepared_path = work / "prepared.json"
    if prepared_path.is_file():
        prepared = json.loads(prepared_path.read_text(encoding="utf-8"))
        print(f"[Prepare/reuse] {key}: complete fold preparation found", flush=True)
        if fold:
            remove_staging_parts(work, CELL_KEYS)
    else:
        prepared = prepare_job(work, key, task, args, config)
    cfg = make_train_config(key, task, work, args, config, prepared, physical_gpu)
    from run_baseline.PIE.backend import train_and_predict
    plan, native, detail = train_and_predict(
        cfg, work, args.gene_annotation, config["context_aliases"], config["missing_gene_text"])
    detail["preparation_settings"] = {k: config[k] for k in PERFORMANCE_KEYS}
    provenance["run"] = detail
    arrays = {name: plan[name] for name in ("truth", "n_cells", "condition", "batch", "dataset", "cell_line",
              "gene_names", "control_mean", "n_control_cells", "control_dataset", "control_cell_line", "control_batch", "train_conditions")}
    arrays.update(pred=expression_predictions(plan, native), expression_scale=np.asarray("log1p_normalized"),
                  representation=np.asarray("batch_mean"), signature=np.asarray(signature),
                  provenance_json=np.asarray(json.dumps(provenance, sort_keys=True, allow_nan=False)),
                  p_de=native["p_de"], lfc_pred=native["lfc_pred"], delta_p_pred=native["delta_p_pred"])
    missing_text = set(detail["gene_text_coverage"]["missing_genes"])
    arrays["gene_text_present"] = np.asarray([str(g) not in missing_text for g in plan["gene_names"]], dtype=bool)
    arrays["gene_text_missing_genes"] = np.asarray(detail["gene_text_coverage"]["missing_genes"], dtype=str)
    if task == "double_pert":
        arrays["test_subgroup"] = plan["test_subgroup"]
    if fold:
        arrays["fold"] = np.asarray(fold)
    if not np.isfinite(arrays["pred"]).all():
        raise ValueError("Nonfinite reconstructed expression; recovery files retained")
    atomic_npz(output, arrays)
    evaluate_npz(output, reference_h5ad=reference, fold=fold)
    del arrays, plan, native
    gc.collect()
    remove_work(work, folder, key)
    print(f"[Complete] {key}: NPZ + evaluation saved; weights/preprocessed/evidence caches removed", flush=True)


def main(task):
    parser = argparse.ArgumentParser(description=f"PIE {task}: seven priors, official validation-AUPRC selection")
    parser.add_argument("--gpu", help="Physical GPU index or cpu; defaults to run_baseline/runtime.json")
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--division-root", type=Path, default=ROOT / "divide/result")
    parser.add_argument("--source-root", type=Path, default=ROOT / "baseline_priori/PIE_sources")
    parser.add_argument("--output-dir", type=Path, default=HERE / "result")
    parser.add_argument("--gene-annotation", type=Path, default=ROOT / "baseline_priori/gene_annotations/hgnc_complete_set.txt")
    choices = CELL_KEYS if task == "unseen_cell" else SINGLE_KEYS if task == "unseen_pert" else ("norman",)
    parser.add_argument("--datasets", nargs="+", choices=choices, default=list(choices))
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    validate_config(config)
    gpu = configure_gpu(args.gpu)
    # Must precede any CUDA initialization, matching official configure_determinism.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    sys.path.insert(0, str(UPSTREAM / "src"))
    args.fingerprint_cache = FingerprintCache(args.output_dir / ".fingerprints.json", config["reuse_file_hashes"])
    print("[PIE] fingerprinting local sources/inputs; unchanged files reuse cached SHA256; no downloads", flush=True)
    args.source_fingerprints = source_fingerprints(args)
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
