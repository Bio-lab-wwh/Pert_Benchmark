"""Replogle(K562): explicit adapter; no processing or file writing on import/execution.

Python API (from the project root)::
    from data.registry import load_dataset, prepare_dataset
    counts = load_dataset('replogle_k562')
    prepared = prepare_dataset('replogle_k562')  # in memory only

Use source=... to override the raw-data directory on another machine.
"""
from __future__ import annotations

# Also permit importing this file by path despite parentheses in its filename.
if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.preprocessing import DatasetSpec, PreprocessConfig, preprocess
from data._loaders import load_replogle

SPEC = DatasetSpec('replogle_k562', 'Replogle(K562)', 'K562', 'CRISPRi', 'unseen_cell/Replogle(K562)')


def load_raw(source=None):
    """Return standardized raw counts, control labels and real batch metadata."""
    return load_replogle(SPEC, source)


def prepare(source=None, config: PreprocessConfig | None = None, *, gene_symbol_map=None, **loader_options):
    """Return normalized AnnData in memory; caller handles future splits/export."""
    return preprocess(load_raw(source, **loader_options), config, gene_symbol_map=gene_symbol_map)
