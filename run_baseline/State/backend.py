"""Load the checked-in official ST network without importing the unused SE stack."""
from __future__ import annotations

from copy import deepcopy
import importlib
import importlib.machinery
from pathlib import Path
import sys
import types

from run_baseline.common import ROOT

UPSTREAM = ROOT / "baseline_model/state-main"


def st_class():
    """Only change import eagerness; the ST/base/utils source files stay intact.

    The upstream models/__init__.py imports every model, and decoders.py eagerly
    imports an SE helper with obsolete vci imports. Neither is needed for ST.
    Install a namespace for the original model directory and a fail-closed lazy
    SE-decoder boundary. No network, forward, loss or optimizer is replaced.
    """
    sys.path.insert(0, str(UPSTREAM / "src"))
    importlib.import_module("state.tx")
    name = "state.tx.models"
    if name not in sys.modules:
        package = types.ModuleType(name)
        package.__path__ = [str(UPSTREAM / "src/state/tx/models")]
        package.__package__ = name
        package.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
        sys.modules[name] = package
    decoder_name = name + ".decoders"
    if decoder_name not in sys.modules:
        proxy = types.ModuleType(decoder_name)

        class UnusedSEDecoder:
            def __init__(self, *args, **kwargs):
                raise RuntimeError("SE decoding is disabled in this from-scratch ST benchmark")

        proxy.FinetuneVCICountsDecoder = UnusedSEDecoder
        sys.modules[decoder_name] = proxy
    return importlib.import_module(name + ".state_transition").StateTransitionPerturbationModel


def build_model(fold, config, var_dims):
    settings = deepcopy(config["model"]["kwargs"])
    settings.update(deepcopy(config["training"]))
    data = config["data"]["kwargs"]
    settings.update(embed_key=data["embed_key"], output_space=data["output_space"],
                    gene_names=fold.genes, control_pert="ctrl",
                    batch_size=config["training"]["batch_size"],
                    basal_mapping_strategy=data["basal_mapping_strategy"])
    if data["embed_key"] != "X_hvg" or data["output_space"] != "gene":
        raise ValueError("This reproduction uses native ST-HVG gene-space outputs")
    if list(var_dims["gene_names"]) != fold.genes:
        raise ValueError("Official data-module gene order differs from the benchmark")
    # Native X_hvg -> gene already predicts the expression panel. No duplicate
    # count targets or separate untrained latent-to-gene decoder are needed.
    settings.update(gene_decoder_bool=False, decoder_cfg=None)
    return st_class()(input_dim=var_dims["input_dim"], output_dim=var_dims["output_dim"],
                      gene_dim=var_dims["hvg_dim"], hvg_dim=var_dims["hvg_dim"],
                      pert_dim=var_dims["pert_dim"], batch_dim=var_dims["batch_dim"], **settings)
