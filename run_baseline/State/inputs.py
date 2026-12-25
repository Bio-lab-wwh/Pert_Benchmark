"""Restartable, bounded-memory H5AD bridge to the unmodified cell-load dataset."""
import json
import os

import numpy as np
import pandas as pd

from run_baseline.artifacts import atomic_json
from run_baseline.State.data import CELL_KEYS


def prepare_inputs(fold, work, chunk_rows=2048):
    import h5py
    from scipy import sparse
    try:
        from anndata.io import write_elem
    except ImportError:
        from anndata.experimental import write_elem

    paths = {}
    for fi, key in enumerate(CELL_KEYS):
        folder = work / "inputs" / key
        folder.mkdir(parents=True, exist_ok=True)
        final = folder / "data.h5ad"
        partial = folder / "data.partial"
        journal = folder / "progress.json"
        start, stop = map(int, fold.reader.offsets[fi:fi+2])
        obs = fold.obs.iloc[start:stop].copy()
        n, g = len(obs), len(fold.genes)
        if final.is_file():
            with h5py.File(final, "r") as h:
                if not h.attrs.get("benchmark_complete", False) or tuple(h["X"].attrs["shape"]) != (n, g):
                    raise ValueError(f"Invalid completed State input: {final}")
            print(f"[State input/reuse] {key}: completed official H5AD", flush=True)
            paths[key] = final.resolve()
            continue
        if journal.is_file():
            state = json.loads(journal.read_text(encoding="utf-8"))
            if state["shape"] != [n, g] or not partial.is_file():
                raise ValueError(f"State H5AD recovery shape/file mismatch: {folder}")
        else:
            # Without a committed journal, no rows are reusable. The filename
            # is owned by this signed fold workspace; completed inputs stay intact.
            partial.unlink(missing_ok=True)
            for col, values in (("gene", obs.condition), ("cell_type", obs.cell_line), ("gem_group", obs.batch)):
                obs[col] = pd.Categorical(values.astype(str))
            obs["barcode"] = obs.index.astype(str)
            var = pd.DataFrame({"gene_name": fold.genes, "highly_variable": True}, index=pd.Index(fold.genes))
            with h5py.File(partial, "w") as h:
                h.attrs.update({"encoding-type": "anndata", "encoding-version": "0.1.0"})
                write_elem(h, "obs", obs)
                write_elem(h, "var", var)
                write_elem(h, "uns", {"log1p": {"base": None}, "expression_state": "log1p_normalized"})
                for name in ("layers", "varm", "obsm", "obsp", "varp"):
                    write_elem(h, name, {})
                x = h.create_group("X")
                x.attrs.update({"encoding-type": "csr_matrix", "encoding-version": "0.1.0", "shape": (n, g)})
                x.create_dataset("data", shape=(0,), maxshape=(None,), dtype="float32", compression="gzip", compression_opts=1)
                x.create_dataset("indices", shape=(0,), maxshape=(None,), dtype="int32", compression="gzip", compression_opts=1)
                x.create_dataset("indptr", data=np.zeros(1, dtype=np.int64), maxshape=(None,), compression="gzip", compression_opts=1)
                # One physical expression copy, exposed through both official keys.
                h["obsm"]["X_hvg"] = x
                h.flush()
            state = {"shape": [n, g], "rows": 0, "nnz": 0}
            atomic_json(journal, state)
        print(f"[State input/start] {key}: {state['rows']}/{n} cells cached", flush=True)
        with h5py.File(partial, "r+") as h:
            x = h["X"]
            # Roll back data written after the last complete journal commit.
            for name in ("data", "indices"):
                x[name].resize((state["nnz"],))
            x["indptr"].resize((state["rows"]+1,))
            for row in range(state["rows"], n, chunk_rows):
                end = min(row+chunk_rows, n)
                block = sparse.csr_matrix(fold.reader.read(np.arange(start+row, start+end)), dtype=np.float32)
                old, new = state["nnz"], state["nnz"] + block.nnz
                for name, values in (("data", block.data), ("indices", block.indices)):
                    x[name].resize((new,))
                    x[name][old:new] = values
                x["indptr"].resize((end+1,))
                x["indptr"][row+1:end+1] = block.indptr[1:] + old
                h.flush()
                state.update(rows=end, nnz=new)
                atomic_json(journal, state)
                if end == n or (row // chunk_rows) % 32 == 0:
                    print(f"[State input/progress] {key}: {end}/{n} cells saved", flush=True)
            h.attrs["benchmark_complete"] = True
            h.flush()
        os.replace(partial, final)
        paths[key] = final.resolve()
    return paths
