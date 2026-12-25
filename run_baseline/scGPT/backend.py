"""Load the vendored scGPT generator without torchtext/scvi package side effects.

The architecture and loss are the original source. The default uses its native
PyTorch attention branch, with lossless FlashMHA QKV parameter-name conversion.
"""
import ast
from functools import lru_cache
import importlib.util
import logging
from pathlib import Path
import sys
from types import ModuleType
from typing import Union

SOURCE = Path(__file__).resolve().parents[2] / "baseline_model/scGPT-main/scgpt"
PREFIXES = ("encoder", "value_encoder", "transformer_encoder")


def canonical_weight_name(name, attention_backend):
    if attention_backend == "torch_sdpa":
        return name.replace(".self_attn.Wqkv.weight", ".self_attn.in_proj_weight").replace(
            ".self_attn.Wqkv.bias", ".self_attn.in_proj_bias")
    if attention_backend == "flash":
        return name.replace(".self_attn.in_proj_weight", ".self_attn.Wqkv.weight").replace(
            ".self_attn.in_proj_bias", ".self_attn.Wqkv.bias")
    raise ValueError(f"Unknown attention backend: {attention_backend}")


def select_pretrained(weights, target_state, attention_backend, prefixes=PREFIXES):
    """Require COMPLETE shape-correct loading of all three official prefixes."""
    expected = {k for k in target_state if k.startswith(tuple(prefixes))}
    selected = {}
    for name, value in weights.items():
        if not name.startswith(tuple(prefixes)):
            continue
        key = canonical_weight_name(name, attention_backend)
        if key in selected:
            raise ValueError(f"Duplicate pretrained parameter after QKV conversion: {key}")
        if key not in expected or value.shape != target_state[key].shape:
            raise ValueError(f"Pretrained parameter mismatch: {name} -> {key}; inspect args.json/vocab.json")
        selected[key] = value
    missing = sorted(expected - set(selected))
    if missing or not expected:
        raise ValueError(f"Incomplete pretrained encoder loading; missing={missing[:20]}")
    return selected


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


@lru_cache(maxsize=1)
def modules():
    import numpy as np
    import torch
    name = "_pert_benchmark_scgpt"
    root = ModuleType(name)
    root.__path__ = [str(SOURCE)]
    root.logger = logging.getLogger("scGPT.benchmark")
    sys.modules[name] = root
    model_package = ModuleType(name + ".model")
    model_package.__path__ = [str(SOURCE / "model")]
    sys.modules[model_package.__name__] = model_package
    # Execute the exact standalone upstream mapper, avoiding unrelated plotting,
    # tokenizer, scvi, wandb and torchtext imports in scgpt.__init__/utils.
    utils = ModuleType(name + ".utils")
    utils.__dict__.update(np=np, torch=torch, Union=Union)
    util_path = SOURCE / "utils/util.py"
    tree = ast.parse(util_path.read_text(encoding="utf-8"), filename=str(util_path))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "map_raw_id_to_vocab_id")
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(util_path), "exec"), utils.__dict__)
    sys.modules[utils.__name__] = utils
    generation = _load(name + ".model.generation_model", SOURCE / "model/generation_model.py")
    loss = _load(name + ".loss", SOURCE / "loss.py")
    return generation, loss


def build(vocab, architecture, config, device):
    import torch
    generation, _ = modules()
    use_flash = config["attention_backend"] == "flash"
    if use_flash and device.type != "cuda":
        raise ValueError("The legacy flash backend requires CUDA")
    model = generation.TransformerGenerator(
        len(vocab), architecture["embsize"], architecture["nheads"], architecture["d_hid"],
        architecture["nlayers"], nlayers_cls=architecture["n_layers_cls"], n_cls=1,
        vocab=vocab, dropout=config["dropout"], pad_token=config["pad_token"],
        pad_value=config["pad_value"], pert_pad_id=config["pert_pad_id"],
        use_fast_transformer=use_flash,
    )
    if use_flash and not model.use_fast_transformer:
        raise RuntimeError("Legacy flash-attn was requested but is unavailable; use --attention-backend torch_sdpa")
    if not use_flash:
        if not hasattr(torch.backends, "mha"):
            raise RuntimeError("torch_sdpa requires modern GPU-compatible PyTorch (>=2.3)")
        # Avoid eval-only fused MHA materializing the full attention matrix.
        # Native TransformerEncoderLayer then uses MultiheadAttention/SDPA.
        torch.backends.mha.set_fastpath_enabled(False)
    return model.to(device)


def load_pretrained(model, weight_path, config):
    import torch
    weights = torch.load(weight_path, map_location="cpu", weights_only=True)
    selected = select_pretrained(weights, model.state_dict(), config["attention_backend"], config["load_param_prefixs"])
    incompatible = model.load_state_dict(selected, strict=False)
    unexpected = list(incompatible.unexpected_keys)
    if unexpected:
        raise ValueError(f"Unexpected pretrained weights: {unexpected}")
    return {"loaded_tensors": len(selected), "loaded_parameters": sum(v.numel() for v in selected.values()),
            "prefixes": config["load_param_prefixs"], "attention_backend": config["attention_backend"],
            "all_selected_prefixes_loaded": True}


def forward(model, vocab_ids, values, flags, config, training):
    """Tutorial train/inference algebra; random truncation ONLY during training."""
    import torch
    n_genes = values.shape[1]
    selected = torch.arange(n_genes, device=values.device)
    if training and n_genes > config["max_seq_len"]:
        selected = torch.randperm(n_genes, device=values.device)[:config["max_seq_len"]]
    tokens = vocab_ids[selected].repeat(values.shape[0], 1)
    # All genes are real panel entries, including zero/OOV genes: the tutorial's
    # mask is all False. None is algebraically identical and permits fused SDPA.
    mask = torch.zeros_like(values[:, selected], dtype=torch.bool) if model.use_fast_transformer else None
    result = model(tokens, values[:, selected], flags[:, selected], src_key_padding_mask=mask,
                   CLS=False, CCE=False, MVC=False, ECS=False, do_sample=not training)
    return result["mlm_output"], selected
