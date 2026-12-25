"""Yao(KO): explicit adapter; no processing or file writing on import/execution.

Python API (from the project root)::
    from data.registry import load_dataset, prepare_dataset
    counts = load_dataset('yao_ko')
    prepared = prepare_dataset('yao_ko')  # in memory only

Use source=... to override the raw-data directory on another machine.
"""
from __future__ import annotations

# Also permit importing this file by path despite parentheses in its filename.
if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.preprocessing import DatasetSpec, PreprocessConfig, preprocess
from data._loaders import load_yao

SPEC = DatasetSpec('yao_ko', 'Yao(KO)', 'THP-1', 'CRISPRko', 'unseen_pert/Yao(KO)')


def load_raw(source=None, *, include_safe_targeting=False):
    """Return standardized raw counts, control labels and real batch metadata."""
    return load_yao(SPEC, source, include_safe_targeting=include_safe_targeting)


def prepare(source=None, config: PreprocessConfig | None = None, *, gene_symbol_map=None, **loader_options):
    """Return normalized AnnData in memory; caller handles future splits/export."""
    return preprocess(load_raw(source, **loader_options), config, gene_symbol_map=gene_symbol_map)
