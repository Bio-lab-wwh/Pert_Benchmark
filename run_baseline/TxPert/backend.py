"""Use the checked-in TxPert GAT model and graph processor without upstream I/O."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import pickle

from run_baseline.common import ROOT

UPSTREAM = ROOT / "baseline_model/TxPert-main"


def resolve_prior(args, config):
    """Prefer the official STRING graph, then official GO, then supplied GO."""
    candidates = {
        "string": args.graph_root / "string/v11.5.parquet",
        "official_go": args.graph_root / "go/go_top_50.csv",
        "provided_go": args.go,
    }
    names = list(candidates) if config["graph"] == "auto" else [config["graph"]]
    for name in names:
        if candidates[name].is_file():
            return name, candidates[name]
    raise FileNotFoundError(f"Missing requested TxPert graph: {[str(candidates[n]) for n in names]}")


def build_model(data, task, args, config, prior, device):
    import numpy as np
    import pandas as pd
    import torch
    import yaml
    from divide._common import GeneNormalizer
    from gspp.data.graphmodule import GSPGraph
    from gspp.models.txpert import TxPert

    recipe = "config-x-cell-gat.yaml" if task == "unseen_cell" else "config-gat.yaml"
    official = yaml.safe_load((UPSTREAM / "configs" / recipe).read_text(encoding="utf-8"))
    normalize = GeneNormalizer(args.gene_annotation).resolve
    # Preserve the official full graph node universe, including unmeasured genes.
    # Append benchmark targets missing from that vocabulary rather than dropping cells.
    vocabulary = pd.read_csv(UPSTREAM / "data/gears_gene_set.csv", index_col=0)["0"]
    names = list(dict.fromkeys(normalize(g) for g in vocabulary))
    targets = {g for c in data.obs.condition.astype(str) if c != "ctrl" for g in c.split("+")}
    names.extend(sorted(targets - set(names)))
    pert2id = {g: i for i, g in enumerate(names)}
    # Upstream stores ctrl as -1; it addresses a dedicated final embedding row.
    pert2id["ctrl"] = -1
    kind, path = prior
    if kind == "string":
        network = pd.read_parquet(path)
    elif kind == "official_go":
        network = pd.read_csv(path)
    else:
        with path.open("rb") as handle:
            annotations = pickle.load(handle)
        terms = {}
        for name, values in annotations.items():
            gene = normalize(name)
            if gene in pert2id and gene != "ctrl":
                terms.setdefault(gene, set()).update(values)
        records = []
        for a in sorted(terms):
            for b in sorted(terms):
                union = terms[a] | terms[b]
                score = len(terms[a] & terms[b]) / len(union) if union else 0.0
                if score > config["go_jaccard_threshold"]:
                    records.append((a, b, score))
        network = pd.DataFrame(records, columns=["source", "target", "importance"])
    source_col = "regulator" if "regulator" in network else "source"
    weight_col = "importance" if "importance" in network else "weight"
    network = network[[source_col, "target", weight_col]].rename(
        columns={source_col: "source", weight_col: "importance"}).copy()
    for col in ("source", "target"):
        network[col] = network[col].map(normalize)
    # Aliases can collapse several official endpoints onto one canonical symbol.
    network = network.groupby(["source", "target"], sort=False, as_index=False).importance.max()
    if not np.isfinite(network.importance.to_numpy(dtype=float)).all():
        raise ValueError("Graph contains nonfinite weights")
    connected = set(network.source) | set(network.target)
    isolated = sorted(targets - connected)
    graph = GSPGraph.__new__(GSPGraph)
    graph.pert2id = pert2id
    graph.gene2id = {g: i for i, g in enumerate(data.var_names)}
    edges = graph.process_graph(network, reduce2perts=True, norm_weights=False,
                                mode=f"top_{config['graph_top_k']}")
    if edges[0].shape[1] == 0:
        raise ValueError("No eligible prior edges remain; inspect graph identifiers")
    graph.graph_dict = {"graph1": edges}
    model_args = deepcopy(official["model"])
    model_args.pop("model_type")
    model_args.pop("slow_benchmark", None)
    model_args["cntr_model_args"] = model_args.pop("cntr_model")
    model_args["pert_model_args"] = model_args.pop("pert_model")
    model = TxPert(input_dim=data.n_vars, output_dim=data.n_vars,
                   adata_output_dim=data.n_vars, graph=graph, device=str(device), **model_args).to(device)
    # Upstream wraps edge indices in torch.Tensor, converting long to float.
    # PyG requires int64; fix this boundary without changing the model math.
    model.edge_index = model.edge_index.to(device=device, dtype=torch.long)
    graph_info = {"kind": kind, "nodes": len(pert2id), "edges": edges[0].shape[1],
                  "isolated_targets": isolated, "official_recipe": recipe,
                  "alias_policy": "HGNC_unambiguous_aliases_max_duplicate_edge_weight"}
    print(f"[Graph] {kind}: {graph_info}", flush=True)
    return model, pert2id, graph_info
