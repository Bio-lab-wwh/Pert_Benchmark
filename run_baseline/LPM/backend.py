"""Run the upstream LPM predictor with a fixed GenePT perturbation input."""
import ast
from functools import lru_cache
import json
from pathlib import Path
from types import ModuleType

SOURCE = Path(__file__).resolve().parents[2]/"baseline_model/perturblib-main"
MODEL_SOURCE = SOURCE/"perturb_lib/models/collection/lpm.py"
BASE_SOURCE = SOURCE/"perturb_lib/models/base.py"
PERTURBATION_INPUT = "genept_fixed_linear"


def require_genept_prediction(path):
    """Check the variant from metadata without loading the expression arrays."""
    import numpy as np

    with np.load(path, allow_pickle=False) as artifact:
        provenance = json.loads(artifact["provenance_json"].item()) if "provenance_json" in artifact else {}
    if provenance.get("perturbation_input") != PERTURBATION_INPUT:
        raise ValueError(f"{path} is a legacy LPM prediction. Move it aside and rerun LPM with GenePT.")
    return provenance


def selected_ast():
    model_tree = ast.parse(MODEL_SOURCE.read_text(encoding="utf-8"), filename=str(MODEL_SOURCE))
    native = next(n for n in model_tree.body if isinstance(n, ast.ClassDef) and n.name == "LPM")
    names = {"_init_weights", "build_predictor", "embed_tensor_dict", "forward", "training_step", "configure_optimizers"}
    methods = [n for n in native.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {m.name for m in methods} != names:
        raise ValueError("Upstream LPM core API changed")
    base_tree = ast.parse(BASE_SOURCE.read_text(encoding="utf-8"), filename=str(BASE_SOURCE))
    embed = next(n for n in base_tree.body if isinstance(n, ast.FunctionDef) and n.name == "embed_tensor_dict")
    # Postponed annotations avoid importing the unrelated Polars/Lightning types.
    head = ast.parse("from __future__ import annotations\nclass NativeCore(nn.Module):\n    pass\n")
    core = head.body[1]
    core.body = methods
    return ast.fix_missing_locations(ast.Module(body=[head.body[0], embed, core], type_ignores=[]))


@lru_cache(maxsize=1)
def core_class():
    import torch
    module = ModuleType("_pert_benchmark_lpm_core")
    module.__dict__.update(torch=torch, nn=torch.nn)
    exec(compile(selected_ast(), str(MODEL_SOURCE), "exec"), module.__dict__)
    return module.NativeCore


def build(vocab, genept_vectors, config, device):
    import torch
    nn = torch.nn

    class GenePTEmbeddingBag(nn.Module):
        def __init__(self, vectors):
            super().__init__()
            self.register_buffer("vectors", torch.from_numpy(vectors), persistent=False)
            self.projection = nn.Linear(vectors.shape[1], config["embedding_dim"], bias=False)

        def forward(self, codes, offsets):
            # Project each target once per batch, then mean-pool the components.
            projected = self.projection(self.vectors)
            return nn.functional.embedding_bag(codes, projected, offsets, mode=config["embedding_aggregation_mode"])

    model = core_class()()
    for name in ("embedding_dim", "num_layers", "hidden_dim", "dropout", "learning_rate", "learning_rate_decay", "optimizer_name"):
        setattr(model, name, config[name])
    model.predictor = model.build_predictor()
    model.context_embedding_layer = nn.Embedding(len(vocab["context_symbols"]), config["embedding_dim"])
    model.perturb_embedding_layer = GenePTEmbeddingBag(genept_vectors)
    model.readout_embedding_layer = nn.Embedding(len(vocab["readout_symbols"]), config["embedding_dim"])
    model.loss = nn.MSELoss(reduction="none")
    model.training_step_outputs = []
    return model.to(device)


def optimizers(model):
    # Keep the native optimizer defaults, notably AdamW weight_decay=0.01.
    optimizers, schedulers = model.configure_optimizers()
    return optimizers[0], schedulers[0]
