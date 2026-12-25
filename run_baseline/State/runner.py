"""Four-fold State ST-HVG with official cell-load/Lightning and bounded artifacts.

The checked-in official YAMLs are overlaid with the ST-HVG-Replogle release
settings in config.json. No SE or ST checkpoint is downloaded. Fixed benchmark
source-cell validation and the full ordered fold panel are retained.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import gc
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import sys
import traceback
import zipfile

import numpy as np

from run_baseline.common import ROOT, configure_gpu
from run_baseline.artifacts import sha256
from run_baseline.State.backend import UPSTREAM
from run_baseline.State.data import CELL_KEYS, load_fold
from run_baseline.State.cache import FingerprintCache, prepare_workspace, cleanup_preparation, preparation_signature

HERE = Path(__file__).resolve().parent


def deep_update(target, changes):
    for key, value in changes.items():
        if key not in target:
            raise ValueError(f"Unknown official configuration key: {key}")
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            deep_update(target[key], value)
        else:
            target[key] = deepcopy(value)
    return target


def resolve_config(options):
    from omegaconf import OmegaConf
    base = {section: OmegaConf.to_container(OmegaConf.load(UPSTREAM / "src/state/configs" / path), resolve=False)
            for section, path in (("model", "model/state.yaml"), ("training", "training/default.yaml"),
                                  ("data", "data/perturbation.yaml"))}
    base["model"]["kwargs"]["gene_decoder_bool"] = False
    base["data"]["kwargs"].update(pert_col="gene", cell_type_key="cell_type", batch_col="gem_group", control_pert="ctrl")
    changes = options["official_overrides"]
    if set(changes) - {"model", "training", "data"}:
        raise ValueError("official_overrides supports model, training and data only")
    deep_update(base, changes)
    result = OmegaConf.to_container(OmegaConf.create(base), resolve=True)
    result["adapter"] = {"precision": options["precision"], "input_chunk_rows": options.get("input_chunk_rows", 2048)}
    validate_config(result)
    return result


def validate_config(config):
    train, model, data = config["training"], config["model"]["kwargs"], config["data"]["kwargs"]
    for name in ("max_steps", "batch_size", "val_freq", "gradient_accumulation_steps"):
        if type(train[name]) is not int or train[name] < 1:
            raise ValueError(f"training.{name} must be a positive integer")
    if train["devices"] != 1 or train["strategy"] != "auto":
        raise ValueError("This sequential adapter supports devices=1 and strategy=auto")
    if train["val_freq"] % train["gradient_accumulation_steps"]:
        raise ValueError("val_freq counts micro-batches and must align with gradient accumulation")
    period = train["val_freq"] // train["gradient_accumulation_steps"]
    if train["max_steps"] % period:
        raise ValueError("max_steps must end on a validation boundary for official best-val selection")
    if not math.isfinite(train["lr"]) or train["lr"] <= 0:
        raise ValueError("training.lr must be finite and positive")
    if not math.isfinite(train["gradient_clip_val"]) or train["gradient_clip_val"] < 0:
        raise ValueError("gradient_clip_val must be finite and nonnegative")
    if type(model["cell_set_len"]) is not int or model["cell_set_len"] < 1:
        raise ValueError("cell_set_len must be positive")
    backbone = model["transformer_backbone_kwargs"]
    if backbone["hidden_size"] != model["hidden_dim"] or backbone["max_position_embeddings"] != model["cell_set_len"]:
        raise ValueError("Backbone dimensions and cell_set_len must match the model")
    if config["model"].get("checkpoint") or model.get("init_from") or model.get("llm_name"):
        raise ValueError("No pretrained ST/SE/LLM checkpoints are used by this benchmark")
    if model.get("finetune_vci_decoder", False) or model.get("lora", {}).get("enable", False):
        raise ValueError("SE decoder fine-tuning/LoRA is outside this from-scratch ST adapter")
    if model.get("confidence_token", False) or model.get("use_batch_token", False):
        raise ValueError("This adapter exports ordinary ST outputs without auxiliary tokens")
    if model.get("log1p_from_raw_counts", False):
        raise ValueError("Prepared inputs are already normalized; double normalization is forbidden")
    if data["embed_key"] != "X_hvg" or data["output_space"] != "gene":
        raise ValueError("Official reproduction uses native ST-HVG: embed_key=X_hvg, output_space=gene")
    if model["gene_decoder_bool"]:
        raise ValueError("Disable the additional gene decoder for native ST-HVG outputs")
    if data["embed_key"] == "X_hvg" and data["output_space"] != "gene":
        raise ValueError("ST-HVG uses output_space=gene on the complete prepared fold panel")
    if data["pert_rep"] != "onehot" or data["basal_rep"] != "sample" or data["n_basal_samples"] != 1:
        raise ValueError("The benchmark supports one-hot perturbations and one sampled basal cell")
    if data["basal_mapping_strategy"] not in {"random", "batch"}:
        raise ValueError("Unsupported basal mapping strategy")
    if not data["should_yield_control_cells"]:
        raise ValueError("Official default trains with control identity sets; keep should_yield_control_cells=true")
    if data["downsample"] is not None or data["downsample_cells"] is not None or data["use_consecutive_loading"]:
        raise ValueError("Benchmark coverage cannot be downsampled or redefined")
    if data["val_subsample_fraction"] != 1.0:
        raise ValueError("Use the complete prepared validation split")
    if data.get("perturbation_features_file") or data.get("toml_config_path"):
        raise ValueError("Perturbations/splits come from benchmark H5AD; external features/TOML not used")
    if type(data["num_workers"]) is not int or data["num_workers"] < 0:
        raise ValueError("num_workers must be a nonnegative integer")
    if config["adapter"]["precision"] not in {"32-true", "bf16-mixed"}:
        raise ValueError("Supported precision: 32-true (official default) or explicit bf16-mixed")
    if type(config["adapter"]["input_chunk_rows"]) is not int or config["adapter"]["input_chunk_rows"] < 1:
        raise ValueError("input_chunk_rows must be positive")


def provenance_for(target, args, config):
    folder = args.division_root / "unseen_cell"
    inputs = (args.input_fingerprints if hasattr(args, "input_fingerprints") else
              {f"{key}.h5ad": sha256(folder / f"{key}.h5ad") for key in CELL_KEYS})
    code = [*sorted(p for p in HERE.glob("*.py") if not p.name.startswith("test_")),
            ROOT / "run_baseline/common.py", ROOT / "run_baseline/artifacts.py", ROOT / "run_baseline/match.py",
            *sorted((UPSTREAM / "src/state/tx/models").glob("*.py")),
            *[UPSTREAM / "src/state/configs" / path for path in
              ("model/state.yaml", "training/default.yaml", "data/perturbation.yaml")]]
    variant = "State_ST_HVG_from_scratch" if config["data"]["kwargs"]["embed_key"] == "X_hvg" else "State_ST_from_scratch_expression"
    package = importlib.util.find_spec("cell_load")
    if package is None or package.origin is None:
        raise ImportError("The configured offline State environment must contain official cell-load")
    package_root = Path(package.origin).parent
    result = {"task": "unseen_cell", "target_dataset": target, "variant": variant,
              "config": config, "inputs": dict(inputs),
              "runtime_versions": {name: importlib.metadata.version(name) for name in
                  ("torch", "lightning", "transformers", "geomloss", "cell-load", "numpy", "pandas", "scipy", "anndata")},
              "fold_manifest_sha256": sha256(folder / f"fold_{target}.json"),
              "code_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in code},
              "protocol": {"pretraining": "none; neither SE nor ST weights",
                           "numerics": "unmodified upstream forward/training_step/validation_step/configure_optimizers",
                           "optimizer": "official implementation: Adam(lr), no weight decay argument or scheduler",
                           "fit_loop": "Lightning Trainer and upstream checkpoint callback; official gradient clipping/accumulation, no early stopping",
                           "data": "existing fold and full ordered panel; selected prepared X is the X_hvg feature tensor; no new split/normalization",
                           "sets": "official PerturbationBatchSampler; random mode groups file/cell_type/perturbation without extra batch grouping",
                           "basal": "official cell-load RandomMappingStrategy; same-file/type training control pool, may cross batch",
                           "sampling": "official sampler, mapping, onehot maps and collate; benchmark supplies fixed cell indices",
                           "validation": "fixed source validation perturbation cells plus official control identity sentences",
                           "decoder": "native ST-HVG output; gene_decoder_bool=false, decoder_cfg=null",
                           "inference": "official test sampler and predict_step(padded=False); one output per real target perturbed cell",
                           "recovery": "Lightning optimizer/loop plus RNG; standard loader prefetch may replay samples"}}
    result["cell_load_code_sha256"] = {str(p.relative_to(package_root)): sha256(p) for p in sorted(package_root.rglob("*.py"))}
    signature = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    return result, signature














def cleanup(folder, target):
    for name in (f"{target}.resume.pt", f"{target}.best.pt", f".{target}.pred.npy", f".{target}.truth.npy"):
        (folder / name).unlink(missing_ok=True)
    clear_abandoned_temporaries(folder, target)
    cleanup_preparation(folder, target)


def clear_abandoned_temporaries(folder, target):
    # Interrupted atomic writes have an exact adapter-owned filename grammar.
    # Never remove arbitrary files, shared priors, input data, or another fold.
    pattern = re.compile(r"^\." + re.escape(target) + r"\.(?:(?:resume|best)\.pt\.\d+\.tmp|\d+\.tmp\.npz)$")
    for path in folder.iterdir():
        if path.is_file() and pattern.fullmatch(path.name):
            path.unlink()


def stream_npz(path, metadata, shape, predictions, truth):
    """Write standard pickle-free NPZ without dense scratch matrices on disk."""
    temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
            for name, chunks in (("pred", predictions), ("truth", truth)):
                count = 0
                with archive.open(name+".npy", "w", force_zip64=True) as output:
                    np.lib.format.write_array_header_1_0(output, {
                        "descr": np.lib.format.dtype_to_descr(np.dtype(np.float32)),
                        "fortran_order": False, "shape": shape})
                    for chunk in chunks:
                        chunk = np.ascontiguousarray(chunk, dtype=np.float32)
                        if chunk.ndim != 2 or chunk.shape[1] != shape[1] or not np.isfinite(chunk).all():
                            raise ValueError(f"Invalid streamed {name} block")
                        count += len(chunk)
                        if count > shape[0]:
                            raise ValueError(f"Too many streamed {name} rows")
                        output.write(chunk.tobytes(order="C"))
                if count != shape[0]:
                    raise ValueError(f"Incomplete streamed {name} rows")
            for name, value in metadata.items():
                with archive.open(name+".npy", "w", force_zip64=True) as output:
                    np.lib.format.write_array(output, np.asarray(value), allow_pickle=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def export(model, dm, fold, target, config, folder, provenance, signature):
    import torch
    from run_baseline.State.official import index_to_fold_rows
    obs = fold.obs
    batches = dm.test_dataloader()
    rows = index_to_fold_rows(batches, fold)
    expected = np.flatnonzero(obs.split.eq("test").to_numpy() & ~obs.is_control.to_numpy(dtype=bool))
    if not np.array_equal(np.sort(rows), expected):
        raise ValueError("Official test sampler must cover each real target perturbed cell exactly once")
    device = next(model.parameters()).device
    mixed = config["adapter"]["precision"] == "bf16-mixed"
    control_ids = []
    test_controls = set(obs.index[obs.is_control & obs.split.eq("train")].astype(str))
    arrays = {}

    def predicted_chunks():
        model.eval()
        position = 0
        with torch.inference_mode():
            for batch_idx, batch in enumerate(batches):
                barcodes = list(map(str, batch["pert_cell_barcode"]))
                controls = list(map(str, batch["ctrl_cell_barcode"]))
                current = rows[position:position+len(barcodes)]
                if barcodes != obs.index[current].astype(str).tolist():
                    raise ValueError("Official prediction cell ordering changed between sampler and loader")
                if not set(controls) <= test_controls:
                    raise ValueError("Official mapping sampled a non-training/non-control basal cell")
                for row, basal in zip(current, controls):
                    source = obs.loc[basal]
                    if str(source.dataset) != str(obs.iloc[row].dataset) or str(source.cell_line) != str(obs.iloc[row].cell_line):
                        raise ValueError("Official mapping crossed a source file or cell type")
                control_ids.extend(controls)
                moved = {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=mixed):
                    result = model.predict_step(moved, batch_idx=batch_idx, padded=False)
                values = result["preds"].float().cpu().numpy()
                if values.shape != (len(current), len(fold.genes)) or not np.isfinite(values).all():
                    raise ValueError("Invalid official State prediction; recovery files retained")
                position += len(current)
                yield values
        if position != len(rows):
            raise ValueError("Incomplete official prediction loader")
        # stream_npz writes metadata after exhausting the prediction/truth streams.
        arrays["control_cell_ids"] = np.asarray(control_ids, dtype=str)
        arrays["provenance_json"] = np.asarray(json.dumps(provenance, sort_keys=True, allow_nan=False))

    def truth_chunks():
        for start in range(0, len(rows), 2048):
            yield fold.reader.read(rows[start:start+2048])

    pools = sorted({tuple(map(str, values)) for values in obs.iloc[rows][["dataset", "cell_line", "batch"]].itertuples(index=False, name=None)})
    arrays.update(gene_names=np.asarray(fold.genes, dtype=str), expression_scale=np.asarray("log1p_normalized"),
                  representation=np.asarray("cell"), cell_ids=obs.index[rows].to_numpy(dtype=str),
                  fold=np.asarray(target), signature=np.asarray(signature),
                  train_conditions=np.asarray(sorted(set(obs.loc[obs.split.eq("train"), "condition"])-{"ctrl"}), dtype=str),
                  control_mean=np.stack([fold.control_reference[pool] for pool in pools]),
                  n_control_cells=np.asarray([len(fold.pools[pool]) for pool in pools], dtype=np.int64))
    for col in ("condition", "dataset", "cell_line", "batch"):
        arrays[col] = obs.iloc[rows][col].to_numpy(dtype=str)
    for j, col in enumerate(("control_dataset", "control_cell_line", "control_batch")):
        arrays[col] = np.asarray([pool[j] for pool in pools], dtype=str)
    arrays["perturbation_vocabulary"] = np.asarray(list(dm.pert_onehot_map), dtype=str)
    arrays["batch_vocabulary"] = np.asarray(list(dm.batch_onehot_map), dtype=str)
    stream_npz(folder / f"{target}.npz", arrays, (len(rows), len(fold.genes)), predicted_chunks(), truth_chunks())


def run_fold(target, args, config, physical_gpu):
    from evaluate.evaluation import evaluate_npz
    folder = args.output_dir / "unseen_cell"
    folder.mkdir(parents=True, exist_ok=True)
    provenance, signature = provenance_for(target, args, config)
    source = args.division_root / "unseen_cell" / f"{target}.h5ad"
    output = folder / f"{target}.npz"
    if output.is_file():
        with np.load(output, allow_pickle=False) as saved:
            if str(saved["signature"].item()) != signature:
                raise ValueError("Existing NPZ input/config/code changed; use another --output-dir")
        evaluate_npz(output, reference_h5ad=source, fold=target)
        cleanup(folder, target)
        print(f"[Complete/skip] {target}: existing NPZ verified", flush=True)
        return
    clear_abandoned_temporaries(folder, target)
    import torch
    from run_baseline.State.backend import build_model
    from run_baseline.State.inputs import prepare_inputs
    from run_baseline.State.official import BenchmarkDataModule, audit_training_sampler
    from run_baseline.State.training import fit
    from lightning.pytorch import seed_everything
    if physical_gpu != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("Requested GPU unavailable; --gpu cpu supports small integration tests")
    device = torch.device("cpu" if physical_gpu == "cpu" else "cuda:0")
    if config["adapter"]["precision"] == "bf16-mixed" and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("Explicit bf16-mixed requires a supported CUDA GPU")
    seed = config["training"]["train_seed"]
    seed_everything(seed)
    torch.set_float32_matmul_precision("medium")
    work = prepare_workspace(folder, target, preparation_signature(provenance))
    fold = load_fold(args.division_root / "unseen_cell", target, cache=work)
    dm = None
    try:
        paths = prepare_inputs(fold, work, config["adapter"]["input_chunk_rows"])
        dm = BenchmarkDataModule(paths, fold, config, work)
        dm.setup(stage="fit")
        # The official CLI constructs/inspects a training loader before model
        # creation, so preserve that sampler/RNG initialization ordering.
        preview = dm.train_dataloader()
        audit_training_sampler(preview, fold, config)
        print(f"[State official] {len(preview)} train batches; installed cell-load owns sampling/mapping/collate", flush=True)
        del preview
        dimensions = dm.get_var_dims()
        model = build_model(fold, config, dimensions)
        if model.gene_decoder is not None:
            raise ValueError("Unexpected additional decoder in native ST-HVG model")
        provenance["run"] = fit(model, dm, config, work, signature, physical_gpu)
        model.to(device).eval()
        export(model, dm, fold, target, config, folder, provenance, signature)
        evaluate_npz(output, reference_h5ad=source, fold=target)
        dm.close_inputs()
        cleanup(folder, target)
        print(f"[Complete] {target}: NPZ + metrics saved; temporary weights removed", flush=True)
    finally:
        if dm is not None:
            dm.close_inputs()
        fold.reader.close()


def main():
    parser = argparse.ArgumentParser(description="State ST-HVG: all four prepared cross-cell folds, release settings, no SE")
    parser.add_argument("--gpu", help="Physical GPU index or cpu; defaults to run_baseline/runtime.json")
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--division-root", type=Path, default=ROOT / "divide/result")
    parser.add_argument("--output-dir", type=Path, default=HERE / "result")
    parser.add_argument("--datasets", nargs="+", choices=CELL_KEYS, default=list(CELL_KEYS), help="Target folds; default all four")
    args = parser.parse_args()
    gpu = configure_gpu(args.gpu)
    options = json.loads(args.config.read_text(encoding="utf-8"))
    config = resolve_config(options)
    folder = args.division_root / "unseen_cell"
    fingerprints = FingerprintCache(args.output_dir / ".fingerprints.json", options.get("reuse_file_hashes", True))
    print("[State] fingerprinting the four prepared inputs; unchanged files reuse SHA256; no downloads", flush=True)
    args.input_fingerprints = {f"{key}.h5ad": fingerprints.digest(folder / f"{key}.h5ad") for key in CELL_KEYS}
    failed = []
    for target in args.datasets:
        try:
            run_fold(target, args, config, gpu)
        except Exception:
            failed.append(target)
            traceback.print_exc()
        finally:
            gc.collect()
            if "torch" in sys.modules:
                sys.modules["torch"].cuda.empty_cache()
    if failed:
        raise SystemExit(f"Failed folds (rerun the same command to resume): {', '.join(failed)}")
