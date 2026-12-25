"""Shared, split-independent preparation for the Pert_Benchmark datasets.

Contract: X = log1p(counts / cell_total * target_sum) after preprocess();
layers['counts'] retains counts by default. No batch correction, HVG selection,
DE calculation, sampling, splitting or file export is performed here.
Controls are matched strictly within (dataset, cell_line, experimental batch).
Pool indices are row positions in the CURRENT AnnData, so rebuild after slicing.
Dependencies: numpy, pandas, scipy, h5py, anndata (see requirements.txt).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Mapping

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

DATA_DIR = Path(__file__).resolve().parent
CONTROL = "ctrl"
POOL_COLUMNS = ("dataset", "cell_line", "batch")


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    name: str
    cell_line: str
    technology: str
    relative_source: str

    @property
    def source(self) -> Path:
        return DATA_DIR / "dataset" / self.relative_source


@dataclass(frozen=True)
class PreprocessConfig:
    target_sum: float = 10_000.0
    min_genes_per_cell: int = 0
    min_cells_per_gene: int = 0
    min_cells_per_condition: int = 1
    retain_counts: bool = True
    # No fallback to other batches. 'drop' explicitly removes orphan treatments.
    missing_control_policy: str = "error"

    def __post_init__(self):
        if not np.isfinite(self.target_sum) or self.target_sum <= 0:
            raise ValueError("target_sum must be positive and finite")
        for name in ("min_genes_per_cell", "min_cells_per_gene", "min_cells_per_condition"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be nonnegative")
        if self.missing_control_policy not in {"error", "drop"}:
            raise ValueError("missing_control_policy must be 'error' or 'drop'")


def text(value) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def canonical_condition(targets) -> str:
    """Deduplicate same-target guides, sort combinations; [] means a KNOWN control."""
    genes = sorted(set(str(t).strip() for t in targets))
    if any(not g or g.lower() in {"nan", "none", "ctrl"} or "+" in g for g in genes):
        raise ValueError(f"Invalid target symbols: {genes}")
    return "+".join(genes) if genes else CONTROL


def validate_counts(matrix) -> None:
    values = matrix.data if sparse.issparse(matrix) else np.asarray(matrix).ravel()
    for start in range(0, values.size, 1_000_000):
        block = values[start:start + 1_000_000]
        if not np.all(np.isfinite(block)) or np.any(block < 0):
            raise ValueError("Counts contain nonfinite or negative values")
        if not np.allclose(block, np.rint(block), atol=1e-5, rtol=0):
            raise ValueError("Expected raw counts; transformed expression must not be normalized twice")


def standardize(raw: ad.AnnData, spec: DatasetSpec, conditions, batches, *,
                control_types=None, raw_conditions=None, source=None) -> ad.AnnData:
    """Attach common metadata without discarding source annotation columns."""
    if raw.n_obs == 0 or raw.n_vars == 0:
        raise ValueError(f"{spec.key}: empty dataset")
    condition = np.asarray(conditions, dtype=str)
    batch = np.asarray(batches, dtype=str)
    if len(condition) != raw.n_obs or len(batch) != raw.n_obs:
        raise ValueError("Condition/batch length does not match expression rows")
    if any(x.strip().lower() in {"", "nan", "none", "<na>"} for x in batch):
        raise ValueError("Missing experimental batch: refusing to merge with another batch")
    if any(x.strip().lower() in {"", "nan", "none", "<na>"} for x in condition):
        raise ValueError("Unassigned cells must be removed before standardization")
    if not np.any(condition == CONTROL):
        raise ValueError(f"{spec.key}: no identified control cells")
    validate_counts(raw.X)
    raw.X = sparse.csr_matrix(raw.X, dtype=np.float32)
    raw.X.sum_duplicates()
    raw.X.eliminate_zeros()
    raw.obs["source_barcode"] = raw.obs_names.astype(str)
    raw.obs["raw_condition"] = condition if raw_conditions is None else np.asarray(raw_conditions, dtype=str)
    raw.obs["condition"] = condition
    raw.obs["target_genes"] = np.where(condition == CONTROL, "", condition)
    raw.obs["n_targets"] = [0 if c == CONTROL else len(c.split("+")) for c in condition]
    raw.obs["is_control"] = condition == CONTROL
    raw.obs["control"] = (condition == CONTROL).astype(np.int8)
    raw.obs["control_type"] = (np.where(condition == CONTROL, "non-targeting", "perturbed")
                               if control_types is None else np.asarray(control_types, dtype=str))
    raw.obs["dataset"] = spec.key
    raw.obs["cell_line"] = spec.cell_line
    raw.obs["cell_type"] = spec.cell_line
    raw.obs["technology"] = spec.technology
    raw.obs["batch"] = batch
    raw.obs["control_pool"] = [json.dumps([spec.key, spec.cell_line, b], separators=(",", ":")) for b in batch]
    # Colon namespaces preserve source identities; duplicate barcodes must first
    # be disambiguated by the loader using the real batch, never make_unique().
    names = [json.dumps([spec.key, b, c], separators=(",", ":"))
             for b, c in zip(batch, raw.obs["source_barcode"])]
    if len(names) != len(set(names)):
        raise ValueError(f"{spec.key}: duplicated barcode within an experimental batch")
    raw.obs_names = pd.Index(names, name=None)
    raw.var.index.name = None
    raw.uns["dataset_spec"] = asdict(spec)
    raw.uns["source"] = str(source or spec.source)
    raw.uns["expression_state"] = "counts"
    return raw


def _collapse_genes(adata: ad.AnnData, mapping: Mapping[str, str] | None) -> ad.AnnData:
    symbols = adata.var.get("gene_name", pd.Series(adata.var_names, index=adata.var_names)).map(text)
    names = [str(mapping.get(g, g) if mapping else g).strip() for g in symbols]
    if any(not n or n.lower() in {"nan", "none"} for n in names):
        raise ValueError("Empty gene symbol in expression panel")
    conditions = []
    for c in adata.obs["condition"].astype(str):
        conditions.append(CONTROL if c == CONTROL else canonical_condition(
            [mapping.get(g, g) if mapping else g for g in c.split("+")]))
    adata.obs["condition"] = conditions
    adata.obs["target_genes"] = ["" if c == CONTROL else c for c in conditions]
    adata.obs["n_targets"] = [0 if c == CONTROL else len(c.split("+")) for c in conditions]
    codes, unique = pd.factorize(np.asarray(names, dtype=object), sort=False)
    if len(unique) != len(names):
        # Remap column indices in bounded blocks rather than allocating a
        # second full sparse expression matrix for gene aggregation.
        matrix = adata.X.tocsr(copy=False)
        code_map = codes.astype(matrix.indices.dtype)
        for start in range(0, matrix.indices.size, 4_000_000):
            matrix.indices[start:start + 4_000_000] = code_map[matrix.indices[start:start + 4_000_000]]
        matrix = sparse.csr_matrix((matrix.data, matrix.indices, matrix.indptr),
                                   shape=(adata.n_obs, len(unique)), copy=False)
        matrix.has_sorted_indices = False
        matrix.has_canonical_format = False
        matrix.sum_duplicates()
        first = np.full(len(unique), len(codes), dtype=np.int64)
        np.minimum.at(first, codes, np.arange(len(codes)))
        var = adata.var.iloc[first].copy()
        var.index = pd.Index(unique, name=None)
        var["n_source_features"] = np.bincount(codes)
        if "gene_id" in adata.var:
            ids = adata.var["gene_id"].map(text).to_numpy()
            combined = ids[first].astype(object)
            repeated = np.flatnonzero(np.bincount(codes) > 1)
            for code in repeated:
                combined[code] = ";".join(dict.fromkeys(ids[codes == code]))
            var["gene_id"] = combined
        adata = ad.AnnData(matrix, obs=adata.obs.copy(), var=var, uns=dict(adata.uns),
                          obsm={k: v.copy() for k, v in adata.obsm.items()})
    else:
        adata.var_names = pd.Index(names, name=None)
    adata.var["gene_name"] = adata.var_names.astype(str)
    return adata


def control_pools(adata: ad.AnnData, eligible_indices=None, *, require_all: bool = True) -> dict[str, np.ndarray]:
    """Build pool -> CURRENT row positions, optionally restricted to a future split.

    eligible_indices is a 1-D integer array of allowed CONTROL rows. Supplying it
    after splitting prevents accidental use of validation/test control cells.
    """
    ctrl = adata.obs["is_control"].to_numpy(dtype=bool)
    allowed = np.ones(adata.n_obs, dtype=bool)
    if eligible_indices is not None:
        indices = np.asarray(eligible_indices)
        if indices.ndim != 1 or indices.dtype.kind not in "iu" or np.any(indices < 0) or np.any(indices >= adata.n_obs):
            raise ValueError("eligible_indices must contain valid integer row positions")
        allowed[:] = False
        allowed[indices] = True
    keys = adata.obs["control_pool"].astype(str).to_numpy()
    pools = {key: np.flatnonzero(ctrl & allowed & (keys == key)) for key in pd.unique(keys)}
    missing = [key for key, rows in pools.items() if not len(rows) and np.any(~ctrl & (keys == key))]
    if require_all and missing:
        raise ValueError(f"No same-batch controls for pools: {missing}. No cross-batch fallback is allowed.")
    return {key: rows for key, rows in pools.items() if len(rows)}


def control_means(adata: ad.AnnData, eligible_indices=None, *, layer=None) -> dict[str, np.ndarray]:
    """Means on the requested expression scale, separately per control pool."""
    matrix = adata.X if layer is None else adata.layers[layer]
    return {key: np.asarray(matrix[rows].mean(axis=0)).ravel().astype(np.float32)
            for key, rows in control_pools(adata, eligible_indices).items()}


def sample_control_indices(adata: ad.AnnData, treatment_indices, *, seed=0,
                           eligible_control_indices=None) -> np.ndarray:
    """Optional future pairing helper; never called by loaders/preprocess()."""
    rows = np.asarray(treatment_indices)
    if rows.ndim != 1 or rows.dtype.kind not in "iu" or np.any(rows < 0) or np.any(rows >= adata.n_obs):
        raise ValueError("treatment_indices must be valid integer positions")
    pools = control_pools(adata, eligible_control_indices)
    keys = adata.obs["control_pool"].astype(str).to_numpy()
    rng = np.random.default_rng(seed)
    return np.asarray([rng.choice(pools[keys[i]]) for i in rows], dtype=np.int64)


def preprocess(raw: ad.AnnData, config: PreprocessConfig | None = None, *,
               gene_symbol_map: Mapping[str, str] | None = None) -> ad.AnnData:
    """Prepare an owned load_raw() result in memory. Does not create output files.

    Input is consumed/mutated to limit peak memory; copy explicitly if needed.
    Gene aliases are only changed using an explicit user-supplied mapping, shared
    by expression genes and perturbation targets. No model-prior coverage filter.
    """
    cfg = config or PreprocessConfig()
    if raw.uns.get("expression_state") != "counts":
        raise ValueError("preprocess expects standardized counts from load_raw(), once only")
    validate_counts(raw.X)
    raw = _collapse_genes(raw, gene_symbol_map)
    totals = np.asarray(raw.X.sum(axis=1)).ravel()
    raw.obs["normalization_total_counts"] = totals
    detected = np.diff(raw.X.indptr)
    keep = (totals > 0) & (detected >= cfg.min_genes_per_cell)
    removed_zero_qc = int((~keep).sum())
    raw = raw[keep].copy()
    if cfg.min_cells_per_condition > 1:
        counts = raw.obs["condition"].value_counts()
        keep = raw.obs["is_control"] | raw.obs["condition"].map(counts).ge(cfg.min_cells_per_condition)
        raw = raw[keep.to_numpy()].copy()
    if cfg.min_cells_per_gene:
        present = np.asarray((raw.X > 0).sum(axis=0)).ravel()
        raw = raw[:, present >= cfg.min_cells_per_gene].copy()
    if not raw.n_obs or not raw.n_vars:
        raise ValueError("All cells or genes were removed")
    # Normalization totals use the complete, collapsed expression panel before
    # gene filtering. HVG/panel selection is deferred to the split stage.
    if cfg.missing_control_policy == "drop":
        pools = control_pools(raw, require_all=False)
        raw = raw[raw.obs["control_pool"].isin(pools).to_numpy()].copy()
        if not raw.n_obs:
            raise ValueError("No cells with usable same-batch controls remain")
    pools = control_pools(raw)
    denominator = raw.obs["normalization_total_counts"].to_numpy()
    if np.any(denominator <= 0):
        raise ValueError("Nonpositive normalization denominator")
    if cfg.retain_counts:
        raw.layers["counts"] = raw.X.copy()
    raw.X = sparse.csr_matrix(raw.X.multiply((cfg.target_sum / denominator)[:, None]), dtype=np.float32)
    np.log1p(raw.X.data, out=raw.X.data)
    raw.obs["normalization_total_counts"] = denominator
    raw.obs["n_pool_controls"] = raw.obs["control_pool"].map({k: len(v) for k, v in pools.items()}).astype(int)
    raw.var["is_perturbation_target"] = raw.var_names.isin(
        {g for c in raw.obs.loc[~raw.obs["is_control"], "condition"] for g in c.split("+")})
    targets = {g for c in raw.obs.loc[~raw.obs["is_control"], "condition"] for g in c.split("+")}
    raw.uns["expression_state"] = "log1p_normalized"
    raw.uns["log1p"] = {"base": None}
    raw.uns["preprocessing"] = {**asdict(cfg), "n_zero_or_qc_cells_removed": removed_zero_qc,
                                "batch_strategy": "same_dataset_cell_line_batch_controls",
                                "targets_absent_from_expression": sorted(targets - set(raw.var_names))}
    return raw
