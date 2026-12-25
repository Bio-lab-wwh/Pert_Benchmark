"""Official PIE model/trainer with benchmark-only source lookup and data boundaries."""
from __future__ import annotations

import json

import numpy as np

from run_baseline.PIE.data import context_line


def unambiguous_keys(keys, normalize):
    candidates = {}
    for key in keys:
        candidates.setdefault(normalize(key), set()).add(key)
    result = {}
    for canonical, originals in candidates.items():
        if canonical in originals:
            result[canonical] = canonical
        elif len(originals) == 1:
            result[canonical] = next(iter(originals))
    return result


def build_gene_queries(source, genes, normalize, missing_policy):
    """Align text queries without dropping genes or borrowing another gene's text.

    Zero is an explicit benchmark fallback, not an official PIE missing-text rule.
    The upstream decoder still adds control-expression/training-evidence features
    to these queries. No validation/test expression is used to fill text rows.
    """
    if missing_policy not in {"error", "zero"}:
        raise ValueError("missing_gene_text must be 'error' or 'zero'")
    mapping = unambiguous_keys(source.key_to_row, normalize)
    keys = [mapping.get(normalize(gene)) for gene in genes]
    present = np.asarray([key is not None for key in keys], dtype=bool)
    missing = [str(gene) for gene, found in zip(genes, present) if not found]
    if missing and missing_policy == "error":
        raise ValueError(
            f"gene_text lacks {len(missing)} panel genes after HGNC aliases: {missing[:20]}. "
            "Set missing_gene_text='zero' in PIE/config.json to retain the full panel "
            "with an explicitly recorded missing-text fallback."
        )
    queries = np.zeros((len(genes), source.embeddings.shape[1]), dtype=np.float32)
    rows = np.asarray([source.key_to_row[key] for key in keys if key is not None], dtype=np.int64)
    if rows.size:
        queries[present] = source.embeddings[rows]
    if not np.isfinite(queries).all():
        raise ValueError("Nonfinite gene_text embeddings; refusing invalid queries")
    coverage = {"missing_policy": missing_policy, "n_present": int(present.sum()),
                "n_total": len(genes), "n_missing": len(missing), "missing_genes": missing,
                "fallback_applied": bool(missing),
                "query_fallback": "zero_text_with_official_control_and_training_evidence" if missing else "none"}
    return queries, coverage


class BenchmarkLookup:
    """Concatenate constituent tokens; preserve source identity and mask absent sources.

    This is a documented combination extension, not a published PIE recipe.
    No fictitious averaged or zero perturbation-source tokens are substituted.
    """

    def __init__(self, original, normalize, context_aliases):
        self.original = original
        self.dims = original.dims
        self.context_aliases = context_aliases
        self.keys = {name: unambiguous_keys(src.key_to_row, normalize)
                     for name, src in original._sources.items() if src.meta.index != "context"}
        self.context_keys = {name: unambiguous_keys(src.key_to_row, lambda x: x.casefold())
                             for name, src in original._sources.items() if src.meta.index == "context"}

    def tokens(self, name, *, context, perturbation):
        source = self.original._sources[name]
        line = context_line(context)
        if source.meta.index == "context":
            alias = self.context_aliases.get(line, line)
            key = self.context_keys[name].get(alias.casefold(), alias)
            return self.original.tokens(name, context=key, perturbation=perturbation)
        parts = []
        for gene in perturbation.split("+"):
            key = self.keys[name].get(gene, gene)
            value = self.original.tokens(name, context=line, perturbation=key)
            if value is not None:
                parts.append(value)
        return np.concatenate(parts, axis=0) if parts else None


def create_datamodule(cfg, run_dir, stats, annotation, context_aliases, missing_gene_text="error"):
    import torch
    from torch.utils.data import DataLoader
    from divide._common import GeneNormalizer
    from pie.data.datamodule import PieDataModule

    normalize = GeneNormalizer(annotation).resolve

    class BenchmarkDataModule(PieDataModule):
        def __init__(self):
            super().__init__(cfg.data, run_dir, stats, seed=cfg.seed)
            self._lookup = BenchmarkLookup(self._lookup, normalize, context_aliases)

        def gene_query_text(self):
            queries, coverage = build_gene_queries(
                self._gene_text, self.gene_axis, normalize, missing_gene_text)
            self.benchmark_gene_text_coverage = coverage
            print(f"[Gene text] {coverage['n_present']}/{coverage['n_total']} present; "
                  f"{coverage['n_missing']} missing; policy={missing_gene_text}", flush=True)
            if coverage["fallback_applied"]:
                print("[Gene text fallback] zero text queries; full panel retained. "
                      "This is a benchmark adaptation, not strict full-prior PIE reproduction. "
                      f"First missing genes: {coverage['missing_genes'][:20]}", flush=True)
            return torch.from_numpy(queries)

        def train_dataloader(self):
            loader = super().train_dataloader()
            if len(self.train_dataset) >= self.cfg.batch_size:
                return loader
            if not len(self.train_dataset):
                raise ValueError("No training response rows")
            # Official drop_last=True would discard the ENTIRE small dataset.
            print("[Small dataset] retaining the incomplete training batch", flush=True)
            return DataLoader(self.train_dataset, batch_size=self.cfg.batch_size,
                              sampler=loader.sampler, num_workers=0, drop_last=False,
                              collate_fn=self._collate_fn())

    dm = BenchmarkDataModule()
    coverage = {}
    for d in dm.dirs:
        perts = list(d.meta.pert_to_id)
        context = d.contexts[0]
        for gene in {g for pert in perts for g in pert.split("+")}:
            if not any(dm._lookup.tokens(name, context=context, perturbation=gene) is not None
                       for name, src in dm._lookup.original._sources.items() if src.meta.index != "context"):
                raise ValueError(f"Perturbation {gene} lacks ALL constituent knowledge sources; refusing tokenless targets")
        coverage[d.dataset] = {}
        for name, src in dm._lookup.original._sources.items():
            if src.meta.index == "context":
                total = sorted({context_line(c) for c in d.contexts})
                present = [line for line in total if dm._lookup.tokens(
                    name, context=json.dumps([line, "coverage", "train"]), perturbation=perts[0]) is not None]
            else:
                total = perts
                present = [pert for pert in total if dm._lookup.tokens(name, context=context, perturbation=pert) is not None]
            coverage[d.dataset][name] = {"n_present": len(present), "n_total": len(total),
                                        "missing_contexts": sorted(set(total)-set(present)) if src.meta.index == "context" else []}
    dm.benchmark_coverage = coverage
    print(f"[Source coverage] {coverage}", flush=True)
    return dm


def train_and_predict(cfg, work, annotation, context_aliases, missing_gene_text="error"):
    import random
    import torch
    import lightning as L
    from pie.config import resolved_train_config
    from pie.data.datamodule import DataStats
    from pie.model import readout
    from pie.predict import _batch_to
    from pie.train import PieLightningModule, build_trainer
    from pie.utils import configure_determinism
    from torch.utils.data import DataLoader
    from run_baseline.artifacts import atomic_json

    # PIE does not call this itself until run_train, which we replace only to
    # install the benchmark data module; optimizer, losses and trainer are reused.
    cfg = resolved_train_config(cfg)
    run_dir = work / "run"
    run_dir.mkdir(exist_ok=True)
    last = run_dir / "last.ckpt"
    saved = None
    if last.exists():
        saved = torch.load(last, map_location="cpu", weights_only=False)
        stats = DataStats.model_validate(saved["pie"]["data_stats"])
    else:
        stats_path = run_dir / "data_stats.json"
        if stats_path.is_file():
            # Official setup writes this only after the grid and evidence are
            # complete. The runner has already verified this job's identity.
            stats = DataStats.model_validate(json.loads(stats_path.read_text(encoding="utf-8"))["stats"])
            print("[PIE/stats] reusing completed grid/evidence statistics", flush=True)
        else:
            stats = None
    resume_rng = saved.get("benchmark_rng") if saved is not None else None
    completed_step = int(saved.get("global_step", 0)) if saved is not None else 0
    resuming = saved is not None
    del saved
    configure_determinism(cfg.seed)
    print("[PIE/setup] opening prepared labels and checking local prior coverage", flush=True)
    dm = create_datamodule(cfg, run_dir, stats, annotation, context_aliases, missing_gene_text)
    queries = dm.gene_query_text()
    atomic_json(work / "gene_text_coverage.json", dm.benchmark_gene_text_coverage)
    print("[PIE/stats] loading or fitting training-only grid/evidence", flush=True)
    stats = dm.setup_stats(rank=0)
    print("[PIE/stats] ready; constructing model", flush=True)
    module = PieLightningModule(cfg, stats, dm.source_dims, queries)
    del queries
    cfg_dump = cfg.model_dump(mode="json")
    atomic_json(work / "resolved_config.json", cfg_dump)

    class ResumeRNG(L.Callback):
        def on_save_checkpoint(self, trainer, pl_module, checkpoint):
            checkpoint["benchmark_rng"] = {"python": random.getstate(), "numpy": np.random.get_state(),
                                           "torch": torch.get_rng_state(),
                                           "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}

        def on_train_start(self, trainer, pl_module):
            if resume_rng is not None:
                rng = resume_rng
                random.setstate(rng["python"])
                np.random.set_state(rng["numpy"])
                torch.set_rng_state(rng["torch"])
                if torch.cuda.is_available():
                    torch.cuda.set_rng_state_all(rng["cuda"])

    trainer = build_trainer(cfg, run_dir, logger=None)
    trainer.callbacks.append(ResumeRNG())
    # Retain one complete recovery checkpoint and one smaller best-weight file.
    for cb in trainer.checkpoint_callbacks:
        if cb.monitor == "val/binary_auprc":
            cb.save_weights_only = True
    complete = resuming and completed_step >= cfg.trainer.max_steps
    if not complete:
        trainer.fit(module, datamodule=dm, ckpt_path=str(last) if resuming else None)
        if trainer.interrupted:
            raise KeyboardInterrupt("PIE training interrupted; recovery checkpoint retained")
    best_path = run_dir / "best_auprc.ckpt"
    if not best_path.is_file():
        raise RuntimeError("No best validation AUPRC checkpoint; recovery files retained")
    best = torch.load(best_path, map_location="cpu", weights_only=False)
    module.load_state_dict(best["state_dict"], strict=True)
    selected_step = int(best.get("global_step", -1))
    del best
    device = torch.device("cuda:0" if cfg.trainer.accelerator == "gpu" else "cpu")
    module.to(device).eval()
    refs = dm.rows_from_split(work / "test.json")
    dataset = dm.make_dataset(refs, "none")
    loader = DataLoader(dataset, batch_size=cfg.data.batch_size, num_workers=0,
                        shuffle=False, collate_fn=dm._collate_fn())
    with np.load(work / "test_plan.npz", allow_pickle=False) as archive:
        plan = {name: archive[name] for name in archive.files}
    row_lookup = {(int(di), int(row)): i for i, (di, row) in enumerate(zip(plan["dir_index"], plan["row_index"]))}
    outputs = {name: np.empty_like(plan["truth"]) for name in ("p_de", "lfc_pred", "delta_p_pred")}
    seen = set()
    mixed = cfg.trainer.precision == "bf16-mixed"
    with torch.inference_mode():
        for batch in loader:
            batch = _batch_to(batch, device, token_dtype=None if mixed else torch.float32)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=mixed):
                values = module.model(batch)
            for group, value in zip(batch.groups, values, strict=True):
                pred = readout(value, cfg.model, stats.delta_p)
                for j, position in enumerate(group.rows.cpu().tolist()):
                    index = row_lookup[(group.dir_index, int(batch.row_index[position]))]
                    if index in seen:
                        raise ValueError("Duplicate prediction row")
                    seen.add(index)
                    outputs["p_de"][index] = pred.p_de[j].float().cpu().numpy()
                    outputs["lfc_pred"][index] = pred.lfc[j].float().cpu().numpy()
                    outputs["delta_p_pred"][index] = pred.delta_p[j].float().cpu().numpy()
    if len(seen) != len(row_lookup) or any(not np.isfinite(v).all() for v in outputs.values()):
        raise ValueError("Missing/nonfinite native PIE predictions")
    detail = {"official_config": cfg_dump, "data_stats": stats.model_dump(mode="json"),
              "source_coverage": dm.benchmark_coverage, "selected_step": selected_step,
              "gene_text_coverage": dm.benchmark_gene_text_coverage,
              "effective_global_batch": cfg.data.batch_size * cfg.trainer.accumulate_grad_batches,
              "training_rows": json.loads((work / "prepared.json").read_text())["training_rows"]}
    # Drop references to mmapped cache arrays before the runner removes its work dir.
    del loader, dataset, dm, module, trainer
    return plan, outputs, detail
