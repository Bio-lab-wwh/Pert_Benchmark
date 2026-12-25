"""Unified access for 11 datasets, including filenames containing parentheses.

Example (NO files written)::
    from data.registry import prepare_dataset
    from data.preprocessing import PreprocessConfig, control_means
    a = prepare_dataset('Replogle(K562)', config=PreprocessConfig(target_sum=4000))
    means = control_means(a)  # per dataset/cell line/batch, normalized scale

After defining splits, slice first and rebuild control pools on that slice,
optionally supplying eligible control indices. Do not reuse old row positions.
"""
from __future__ import annotations

from functools import lru_cache
import importlib.util
from pathlib import Path
import re
import sys

DATASET_FILES = {
    'adamson': 'Adamson.py',
    'norman': 'Norman.py',
    'replogle_k562': 'Replogle(K562).py',
    'replogle_rpe1': 'Replogle(RPE1).py',
    'nadig_hepg2': 'Nadig(HepG2).py',
    'nadig_jurkat': 'Nadig(Jurkat).py',
    'nan_gwas': 'Nan(GWAS).py',
    'nan_rqc': 'Nan(RQC).py',
    'xu': 'Xu.py',
    'yao_kd': 'Yao(KD).py',
    'yao_ko': 'Yao(KO).py',
}


def resolve_dataset_key(name):
    normalized = re.sub(r'[^a-z0-9]', '', str(name).lower())
    for key, filename in DATASET_FILES.items():
        if normalized in (re.sub(r'[^a-z0-9]', '', key),
                          re.sub(r'[^a-z0-9]', '', filename[:-3].lower())):
            return key
    raise KeyError(f'Unknown dataset {name!r}; choose from {list(DATASET_FILES)}')


@lru_cache(maxsize=None)
def dataset_adapter(name):
    key = resolve_dataset_key(name)
    module_name = f'data._adapter_{key}'
    spec = importlib.util.spec_from_file_location(module_name, Path(__file__).parent / DATASET_FILES[key])
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_dataset(name, source=None, **loader_options):
    """Read/standardize counts only. No normalization, splitting or export."""
    return dataset_adapter(name).load_raw(source, **loader_options)


def prepare_dataset(name, source=None, config=None, *, gene_symbol_map=None, **loader_options):
    """Read and normalize in memory. No splitting, pairing or export."""
    return dataset_adapter(name).prepare(source, config, gene_symbol_map=gene_symbol_map, **loader_options)
