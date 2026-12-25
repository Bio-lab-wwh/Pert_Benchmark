"""Export annotated gene panels from existing benchmark H5AD metadata only.

Example: python -m divide.export_gene_panels divide/result
No expression matrices are loaded, no partitions are recomputed and no H5AD
files are modified. Existing panel sidecars are refreshed deterministically.
"""
from __future__ import annotations

if not __package__:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
from pathlib import Path
from types import SimpleNamespace

import h5py
try:
    from anndata.io import read_elem
except ImportError:
    from anndata.experimental import read_elem

from divide._common import RESULT, log, write_gene_panels


def export_existing(path):
    path = Path(path)
    with h5py.File(path, "r") as f:
        var = read_elem(f["var"])
        uns = {name: read_elem(f[f"uns/{name}"]) for name in
               ("gene_panel", "benchmark", "gene_normalization", "dataset_spec") if f"uns/{name}" in f}
    key = str(uns.get("dataset_spec", {}).get("key", path.stem))
    metadata = SimpleNamespace(var=var, var_names=var.index, uns=uns)
    exports = write_gene_panels(metadata, path.parent, key)
    log(f"[Metadata-only export] {path}: {len(exports)} panel descriptions saved; H5AD unchanged.")
    return exports


def main():
    parser = argparse.ArgumentParser(description="Export gene-panel sidecars without loading expression matrices.")
    parser.add_argument("path", nargs="?", type=Path, default=RESULT,
                        help="An existing H5AD file or the benchmark result directory.")
    args = parser.parse_args()
    files = [args.path] if args.path.is_file() else sorted(args.path.rglob("*.h5ad"))
    files = [p for p in files if not any(part.startswith("pert_cell_folds_") for part in p.parts)]
    if not files:
        raise FileNotFoundError(f"No benchmark H5AD files found under {args.path}")
    for path in files:
        export_existing(path)


if __name__ == "__main__":
    main()
