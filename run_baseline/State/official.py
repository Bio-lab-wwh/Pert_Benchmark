"""Official cell-load classes; only fixed benchmark cell-index splits are adapted.

Import after environment/device selection. Sampling, control mapping, vocabulary
creation, collation and training are delegated to the installed official code.
"""
import json
from pathlib import Path

import numpy as np

from cell_load.data_modules import PerturbationDataModule
from torch.utils.data import Subset

from run_baseline.State.data import CELL_KEYS


class BenchmarkDataModule(PerturbationDataModule):
    def __init__(self, paths, fold, config, work):
        self.benchmark_paths = paths
        self.benchmark_fold = fold
        toml = work / "official_inputs.toml"
        lines = ["[datasets]"] + [f"{key} = {json.dumps(str(paths[key].parent.resolve()))}" for key in CELL_KEYS]
        lines += ["", "[training]"] + [f'{key} = "train"' for key in CELL_KEYS]
        toml.write_text("\n".join(lines)+"\n", encoding="utf-8")
        options = dict(config["data"]["kwargs"])
        options.update(toml_config_path=str(toml), pert_col="gene", cell_type_key="cell_type",
                       batch_col="gem_group", control_pert="ctrl", barcode=True,
                       random_seed=config["training"]["train_seed"])
        super().__init__(batch_size=config["training"]["batch_size"],
                         cell_sentence_len=config["model"]["kwargs"]["cell_set_len"], **options)

    def _setup_datasets(self):
        # A TOML fewshot list cannot express within-condition cell validation.
        # Supply the existing indices to the OFFICIAL to_subset_dataset method.
        self.benchmark_base_datasets = []
        for fi, key in enumerate(CELL_KEYS):
            ds = self._create_base_dataset(key, self.benchmark_paths[key])
            self.benchmark_base_datasets.append(ds)
            start, stop = self.benchmark_fold.reader.offsets[fi:fi+2]
            ds.benchmark_global_offset = int(start)
            obs = self.benchmark_fold.obs.iloc[int(start):int(stop)]
            ctrl = obs.is_control.to_numpy(dtype=bool)
            controls = np.flatnonzero(ctrl & obs.split.eq("train").to_numpy())
            # Register train last, as the official fewshot path does, because
            # controls are shared basal references across train and validation.
            for split in ("val", "test", "train"):
                perturbed = np.flatnonzero(~ctrl & obs.split.eq(split).to_numpy())
                if not len(perturbed) and split != "train":
                    continue
                if not len(perturbed) and not len(controls):
                    continue
                subset = ds.to_subset_dataset(split, perturbed, controls)
                if split == "test":
                    # Test output must cover real held-out perturbation cells,
                    # while train controls remain available for official mapping.
                    subset = Subset(ds, perturbed)
                getattr(self, split+"_datasets").append(subset)
                print(f"[State official split] {key}: {split}, {len(perturbed)} perturbed cells; "
                      f"{len(controls)} training controls available", flush=True)
        if not self.train_datasets or not self.val_datasets or not self.test_datasets:
            raise ValueError("Empty benchmark train/validation/test split")

    def close_inputs(self):
        for ds in getattr(self, "benchmark_base_datasets", []):
            handle = getattr(ds, "h5_file", None)
            if handle is not None:
                handle.close()
                ds.h5_file = None
        # Release this fold's singleton metadata cache before the next fold.
        from cell_load.utils.data_utils import GlobalH5MetadataCache
        cached = getattr(GlobalH5MetadataCache(), "_cache", {})
        for path in self.benchmark_paths.values():
            cached.pop(str(path), None)


def index_to_fold_rows(loader, fold):
    """Resolve the official concatenated Subset index space, without reordering."""
    subsets = loader.dataset.datasets
    cumulative = np.cumsum([len(ds) for ds in subsets])
    # Prepared file paths differ from source paths; dataset.name identifies the file.
    starts = {key: int(fold.reader.offsets[i]) for i, key in enumerate(CELL_KEYS)}
    rows = []
    for indices in loader.batch_sampler:
        for index in indices:
            di = int(np.searchsorted(cumulative, index, side="right"))
            local = int(index) - (int(cumulative[di-1]) if di else 0)
            subset = subsets[di]
            offset = getattr(subset.dataset, "benchmark_global_offset", starts.get(subset.dataset.name))
            if offset is None:
                raise ValueError("Official subset has no benchmark source-file offset")
            rows.append(offset + int(subset.indices[local]))
    return np.asarray(rows, dtype=np.int64)


def audit_training_sampler(loader, fold, config):
    """Check the installed official API/identity contract without consuming data/RNG."""
    sampler = loader.batch_sampler
    expected_batch_grouping = config["data"]["kwargs"]["basal_mapping_strategy"] == "batch"
    if getattr(sampler, "use_batch", None) != expected_batch_grouping:
        raise RuntimeError("Installed cell-load sampler does not expose the expected random/batch grouping contract")
    collate = getattr(loader.collate_fn, "func", loader.collate_fn)
    if not getattr(collate, "__module__", "").startswith("cell_load"):
        raise RuntimeError("Expected the official cell-load collate function")
    sentences = getattr(sampler, "sentences", None)
    if sentences is None:
        raise RuntimeError("Installed cell-load sampler API lacks sentences; verify the offline cell-load version")
    # Sample the index metadata only. Do not iterate the loader: that would
    # consume control-mapping RNG before model initialization.
    from types import SimpleNamespace
    for sentence in sentences[:128]:
        selected = index_to_fold_rows(SimpleNamespace(dataset=loader.dataset, batch_sampler=[sentence]), fold)
        obs = fold.obs.iloc[selected]
        columns = ["dataset", "cell_line", "condition"] + (["batch"] if expected_batch_grouping else [])
        if any(obs[name].nunique() != 1 for name in columns):
            raise ValueError("Official sampler produced a sentence mixing biological identities")
    print(f"[State official audit] {type(sampler).__module__}.{type(sampler).__name__}; "
          f"use_batch={sampler.use_batch}; {len(sentences)} sentences; native collate verified", flush=True)
