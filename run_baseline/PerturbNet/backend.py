"""Selective original PerturbNet imports: no TensorFlow/scVI package imports."""
from functools import lru_cache
import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "baseline_model/PerturbNet-main"


@lru_cache(maxsize=1)
def classes():
    # The imported dependency chain contains only the PyTorch flow/genotype core.
    sys.path.insert(0, str(SOURCE))
    try:
        from perturbnet.genotypevae.genotypeVAE import GenotypeVAE
        from perturbnet.net2net.modules.flow.flatflow import ConditionalFlatCouplingFlow
        from perturbnet.net2net.modules.flow.loss import NLL
        from run_baseline.PerturbNet.scvi071.modules.vae import VAE
        from run_baseline.PerturbNet.scvi071.distributions import ZeroInflatedNegativeBinomial
    finally:
        sys.path.remove(str(SOURCE))
    return GenotypeVAE, ConditionalFlatCouplingFlow, NLL, VAE, ZeroInflatedNegativeBinomial


def build(data_dimension, config, device, prior):
    import torch
    GenotypeVAE, Flow, NLL, VAE, _ = classes()
    genotype = GenotypeVAE()
    state = torch.load(prior / "model_params.pt", map_location="cpu", weights_only=False)
    genotype.load_state_dict(state, strict=True)
    genotype.to(device).eval().requires_grad_(False)
    cell = VAE(n_input=data_dimension, n_batch=1, n_labels=1,
               n_hidden=config["scvi_n_hidden"], n_latent=config["scvi_n_latent"],
               n_layers=config["scvi_n_layers"], dropout_rate=config["scvi_dropout_rate"],
               dispersion="gene", gene_likelihood="zinb", latent_distribution="normal").to(device)
    return genotype, cell, NLL().to(device)


def build_flow(config, device):
    _, Flow, _, _, _ = classes()
    return Flow(in_channels=config["scvi_n_latent"], conditioning_dim=config["flow_conditioning_dim"],
                embedding_dim=config["flow_embedding_dim"], conditioning_depth=config["flow_conditioning_depth"],
                n_flows=config["flow_n_flows"], hidden_dim=config["flow_hidden_dim"],
                hidden_depth=config["flow_hidden_depth"], activation=config["flow_activation"],
                conditioner_use_bn=config["flow_conditioner_use_bn"],
                conditioning_option=config["flow_conditioning_option"],
                conditioning_hidden_dim=config["flow_conditioning_hidden_dim"]).to(device)
