"""Import the unmodified official BiolordModule without package installation."""
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys
from types import ModuleType

SOURCE = Path(__file__).resolve().parents[2] / "baseline_model/biolord-main/src/biolord"


@lru_cache(maxsize=1)
def module_class():
    # Avoid __init__.py's installed-package version lookup and training wrappers.
    # _module itself still uses the actual scvi.nn layers/distributions/base.
    name = "_pert_benchmark_biolord"
    package = ModuleType(name)
    package.__path__ = [str(SOURCE)]
    sys.modules[name] = package
    spec = importlib.util.spec_from_file_location(name + "._module", SOURCE / "_module.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(spec.name, None)
        raise
    return module.BiolordModule


def build(n_genes, n_samples, feature_dim, config, device):
    key = config["ordered_attributes_key"]
    kwargs = {k: config[k] for k in (
        "n_latent", "n_latent_attribute_ordered", "n_latent_attribute_categorical",
        "gene_likelihood", "reconstruction_penalty", "unknown_attribute_penalty",
        "use_batch_norm", "use_layer_norm", "unknown_attribute_noise_param", "unknown_attributes",
        "attribute_dropout_rate", "attribute_nn_width", "attribute_nn_depth", "attribute_nn_activation",
        "decoder_width", "decoder_depth", "decoder_activation", "decoder_dropout_rate", "eval_r2_ordered", "seed")}
    return module_class()(n_genes=n_genes, n_samples=n_samples, x_loc="X",
              ordered_attributes_map={key: feature_dim}, categorical_attributes_map={}, **kwargs).to(device)


def forward(module, genes, sample_indices, features, key):
    """Original inference algebra with batch-safe reshape for singleton batches.

    The upstream inference uses unrestricted squeeze(), which removes the batch
    dimension for one-row pseudo-bulk batches. No architecture/loss changes.
    """
    import torch
    unknown = module._get_latent_unknown_attributes(sample_indices)
    known = module._inference_attribute_embeddings(genes, {}, {key: features})
    batch = genes.shape[0]
    latent = torch.cat([unknown.reshape(batch, -1)] + [v.reshape(batch, -1) for v in known.values()], dim=-1)
    generated = module.generative(latent, torch.log(genes.sum(1)).unsqueeze(1))
    losses = module.loss({"X": genes}, {"latent_unknown_attributes": unknown}, generated)
    return generated, losses


def optimizers_and_schedulers(module, config):
    import torch
    groups = [(module.latent_codes.parameters(), config["latent_lr"], config["latent_wd"]),
              (module.decoder.parameters(), config["decoder_lr"], config["decoder_wd"])]
    groups += [(network.parameters(), config["attribute_nn_lr"], config["attribute_nn_wd"])
               for network in module.ordered_networks.values()]
    # Official genetic configuration has no categorical embeddings; omit its
    # empty optimizer only. Every trainable parameter keeps its original group.
    optimizers = [torch.optim.Adam(params, lr=lr, weight_decay=wd) for params, lr, wd in groups]
    schedulers = [torch.optim.lr_scheduler.CosineAnnealingLR(
                      opt, T_max=config["scheduler_max_epochs"], eta_min=config["scheduler_final_lr"])
                  if config["cosine_scheduler"] else torch.optim.lr_scheduler.StepLR(opt, step_size=config["step_size_lr"])
                  for opt in optimizers]
    return optimizers, schedulers
