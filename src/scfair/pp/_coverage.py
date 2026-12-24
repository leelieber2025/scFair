"""Fair marker-coverage augmentation (Track B) and noise-pruning / deficit helpers (Track A).

Track A helpers:
- ``_prune_unstructured_hvgs`` (``balance_method="prune"``): computes analytical
  Cliff-Ord Moran's I permutation-null Z-scores on a lightweight kNN graph and
  drops unstructured white-noise HVGs (``Z < prune_min_z``) without losing true
  markers.
- ``_augment_deficit_genes`` (``balance_method="deficit"``): water-filling
  max-min top-up for under-represented clusters.

Track B entry point:
- :func:`select_coverage_genes`: builds a superset mask
  (``adata.var["highly_variable_coverage"]``) targeting at least
  ``min_markers_per_cluster`` specific markers per discovered subpopulation,
  with detection-rate specificity gates (blocking housekeeping / mito / ribo),
  batch-consistency gating, optional 1-vs-nearest-sister-cluster contrast,
  water-filling fairness under caps, and HDF5-safe DataFrame audit summaries.
"""

from __future__ import annotations

import logging
import math
import re
import warnings
from typing import Any, Literal

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp

from .._utils import UNS_KEY, _is_integer_counts_like

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

CoverageMethod = Literal["deficit", "strict", "round_robin"]
ContrastMode = Literal["rest", "nearest", "both"]
_COVERAGE_METHODS = frozenset({"deficit", "strict", "round_robin"})
_CONTRAST_MODES = frozenset({"rest", "nearest", "both"})

_MITO_RE = re.compile(r"^(?:MT-|MT\.|mt-|mt\.)")
_RIBO_RE = re.compile(
    r"^(?:RPLP?\d+(?:AL|L\d+|A\d+|[A-Z])?|RPS(?:A|\d+(?:Y\d+|L\d+|A\d+|[A-Z])?))$",
    re.IGNORECASE,
)


def _is_excluded_gene(name: str, *, filter_mito: bool, filter_ribo: bool) -> bool:
    if filter_mito and _MITO_RE.match(name):
        return True
    if filter_ribo and _RIBO_RE.match(name):
        return True
    return False


def _matrix_min_value(X: Any) -> float:
    if sp.issparse(X):
        if X.nnz == 0:
            return 0.0
        mn = float(np.nanmin(X.data))
        return min(mn, 0.0) if X.nnz < X.shape[0] * X.shape[1] else mn
    arr = np.asarray(X)
    return float(np.nanmin(arr)) if arr.size else 0.0


def _prepare_log_adata(
    adata: Any,
    *,
    layer: str | None = None,
    obs_cols: list[str] | None = None,
) -> tuple[ad.AnnData | None, str | None]:
    """Build a slim, log-normalized AnnData without mutating ``adata``.

    Returns ``(ad_log, reason_if_invalid)``. Detects scaled/negative matrices
    (when no integer counts layer is available) and warns clearly instead of
    silently producing 0 markers.
    """
    if layer is not None:
        if layer not in adata.layers:
            raise ValueError(f"layer={layer!r} not in adata.layers")
        X_src = adata.layers[layer]
    elif "counts" in getattr(adata, "layers", {}) and _is_integer_counts_like(
        adata.layers["counts"]
    ):
        X_src = adata.layers["counts"]
    else:
        X_src = adata.X
    if X_src is None:
        raise ValueError("Input matrix is None; provide raw counts or log-normalized data.")

    if _matrix_min_value(X_src) < -1e-6:
        warnings.warn(
            "Input matrix contains negative values (appears scaled/centered) and no "
            "raw counts layer was found. Marker-coverage selection requires raw counts "
            "or non-negative log-normalized expression (pass layer= with unscaled data). "
            "Returning 0 added genes.",
            UserWarning,
            stacklevel=3,
        )
        return None, "scaled_input_unsupported"

    X_copy = X_src.copy() if hasattr(X_src, "copy") else np.asarray(X_src).copy()
    keep_obs = [c for c in (obs_cols or []) if c in adata.obs.columns]
    obs_df = (
        adata.obs.loc[:, keep_obs].copy()
        if keep_obs
        else pd.DataFrame(index=pd.Index(map(str, adata.obs_names)))
    )
    obs_df.index = pd.Index(map(str, adata.obs_names))
    var_df = pd.DataFrame(index=pd.Index(map(str, adata.var_names)))
    tmp = ad.AnnData(X=X_copy, obs=obs_df, var=var_df)
    if _is_integer_counts_like(tmp.X):
        sc.pp.normalize_total(tmp, target_sum=1e4)
        sc.pp.log1p(tmp)
    else:
        # Linear non-integer counts/TPM (e.g., max > 50): normalize + log1p
        d = tmp.X.data if sp.issparse(tmp.X) else np.asarray(tmp.X).ravel()
        if d.size and float(np.nanmax(d)) > 50.0:
            sc.pp.normalize_total(tmp, target_sum=1e4)
            sc.pp.log1p(tmp)
    return tmp, None


def _build_base_graph(
    ad_log: ad.AnnData,
    base_genes: list[str],
    *,
    random_state: int = 0,
) -> ad.AnnData | None:
    """Build lightweight PCA + kNN graph on ``base_genes``."""
    valid_base = [g for g in base_genes if g in ad_log.var_names]
    n_obs = int(ad_log.n_obs)
    if len(valid_base) < 3 or n_obs < 6:
        return None
    sub = ad_log[:, valid_base].copy()
    n_pcs = min(30, sub.n_vars - 1, n_obs - 1)
    if n_pcs < 2:
        return None
    n_neighbors = min(15, n_obs - 1)
    sc.tl.pca(sub, n_comps=n_pcs, svd_solver="arpack", random_state=random_state, mask_var=None)
    sc.pp.neighbors(sub, n_neighbors=n_neighbors, n_pcs=n_pcs, random_state=random_state)
    return sub


def _cluster_from_base(
    ad_log: ad.AnnData,
    base_genes: list[str],
    *,
    resolution: float = 1.0,
    random_state: int = 0,
) -> tuple[np.ndarray | None, sp.spmatrix | None]:
    """Run lightweight PCA + kNN + Leiden on ``base_genes``; return (labels, W)."""
    sub = _build_base_graph(ad_log, base_genes, random_state=random_state)
    if sub is None:
        return None, None
    sc.tl.leiden(
        sub,
        resolution=float(resolution),
        flavor="igraph",
        n_iterations=2,
        directed=False,
        random_state=random_state,
    )
    return sub.obs["leiden"].astype(str).to_numpy(), sub.obsp["connectivities"]


def _morans_i_and_z_sparse(
    X: sp.spmatrix | np.ndarray,
    W: sp.spmatrix,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact sparse Moran's I and analytical Cliff-Ord permutation-null Z-score."""
    n = int(X.shape[0])
    W_csr = W.tocsr().astype(np.float64)
    row_sums = np.asarray(W_csr.sum(axis=1)).ravel()
    inv_rs = np.where(row_sums > 0, 1.0 / row_sums, 0.0)
    W_norm = sp.diags(inv_rs) @ W_csr
    S0 = float(W_norm.sum())
    if S0 <= 0 or n < 4:
        z = np.zeros(X.shape[1], dtype=np.float64)
        return z, z

    W_sym = W_norm + W_norm.T
    S1 = 0.5 * float(W_sym.multiply(W_sym).sum())
    w_row = np.asarray(W_norm.sum(axis=1)).ravel()
    w_col = np.asarray(W_norm.sum(axis=0)).ravel()
    S2 = float(np.sum((w_row + w_col) ** 2))
    E_I = -1.0 / (n - 1)
    var_I = (n * n * S1 - n * S2 + 3.0 * S0 * S0) / ((n * n - 1.0) * S0 * S0) - E_I * E_I
    sd_I = float(np.sqrt(max(var_I, 1e-12)))

    r_ind = (row_sums > 0).astype(np.float64)
    if sp.issparse(X):
        X_csc = X.tocsc().astype(np.float64)
        s1 = np.asarray(X_csc.sum(axis=0)).ravel()
        s2 = np.asarray(X_csc.multiply(X_csc).sum(axis=0)).ravel()
        mu = s1 / n
        denom = s2 - n * (mu ** 2)
        WX = W_norm @ X_csc
        xTWx = np.asarray(X_csc.multiply(WX).sum(axis=0)).ravel()
        cTx = np.asarray(w_col @ X_csc).ravel()
        xTr = np.asarray(r_ind @ X_csc).ravel()
    else:
        X_arr = np.asarray(X, dtype=np.float64)
        s1 = X_arr.sum(axis=0)
        s2 = (X_arr * X_arr).sum(axis=0)
        mu = s1 / n
        denom = s2 - n * (mu ** 2)
        WX = W_norm @ X_arr
        xTWx = (X_arr * WX).sum(axis=0)
        cTx = w_col @ X_arr
        xTr = r_ind @ X_arr

    numer = xTWx - mu * xTr - mu * cTx + (mu ** 2) * S0
    I_val = np.where(denom > 1e-12, (n / S0) * (numer / denom), np.nan)
    Z_val = np.where(np.isfinite(I_val), (I_val - E_I) / sd_I, -np.inf)
    return I_val, Z_val


def _prune_unstructured_hvgs(
    adata: Any,
    base_genes: list[str],
    *,
    counts_layer: str | None = None,
    min_z: float = 3.0,
    min_genes: int = 500,
    batch_key: str | None = None,
    random_state: int = 0,
) -> tuple[list[str], dict[str, Any]]:
    """Track A ``balance_method='prune'``: drop unstructured noise HVGs (Moran Z < min_z)."""
    base_str = [str(g) for g in base_genes]
    obs_cols = [batch_key] if batch_key is not None else []
    ad_log, reason = _prepare_log_adata(adata, layer=counts_layer, obs_cols=obs_cols)
    if ad_log is None:
        return base_str, {
            "method": "prune",
            "min_z": float(min_z),
            "n_base": len(base_str),
            "n_pruned": 0,
            "n_kept": len(base_str),
            "reason": reason,
        }

    valid_base = [g for g in base_str if g in ad_log.var_names]
    if len(valid_base) <= int(min_genes):
        return base_str, {
            "method": "prune",
            "min_z": float(min_z),
            "n_base": len(base_str),
            "n_pruned": 0,
            "n_kept": len(base_str),
            "reason": "base_at_or_below_min_genes",
        }

    Z_series: pd.Series | None = None
    mode_tag = "pooled"
    if batch_key is not None and batch_key in ad_log.obs.columns:
        batches = ad_log.obs[batch_key].astype(str).to_numpy()
        z_list = []
        for bv in pd.unique(batches):
            bmask = batches == bv
            if int(bmask.sum()) < 30:
                continue
            sub_b = _build_base_graph(ad_log[bmask], valid_base, random_state=random_state)
            if sub_b is None:
                continue
            _, zb = _morans_i_and_z_sparse(ad_log[bmask, valid_base].X, sub_b.obsp["connectivities"])
            z_list.append(zb)
        if z_list:
            Z_series = pd.Series(np.nanmedian(np.vstack(z_list), axis=0), index=valid_base)
            mode_tag = f"per_batch_median({len(z_list)})"

    if Z_series is None:
        sub = _build_base_graph(ad_log, valid_base, random_state=random_state)
        if sub is None:
            return base_str, {
                "method": "prune",
                "min_z": float(min_z),
                "n_base": len(base_str),
                "n_pruned": 0,
                "n_kept": len(base_str),
                "reason": "too_few_cells_or_pcs",
            }
        _, z_all = _morans_i_and_z_sparse(ad_log[:, valid_base].X, sub.obsp["connectivities"])
        Z_series = pd.Series(z_all, index=valid_base)

    kept = [g for g in valid_base if float(Z_series[g]) >= float(min_z)]
    floor_n = min(int(min_genes), len(valid_base))
    if len(kept) < floor_n:
        top_set = set(Z_series.sort_values(ascending=False).index[:floor_n].tolist())
        kept = [g for g in valid_base if g in top_set]

    n_pruned = len(valid_base) - len(kept)
    return kept, {
        "method": "prune",
        "min_z": float(min_z),
        "min_genes": int(min_genes),
        "n_base": len(valid_base),
        "n_pruned": int(n_pruned),
        "n_kept": len(kept),
        "frac_pruned": float(n_pruned / max(len(valid_base), 1)),
        "mode": mode_tag,
    }


def _run_auto_dual_track(
    adata: Any,
    base_genes: list[str],
    *,
    counts_layer: str | None = None,
    prune_min_z: float = 2.0,
    prune_max_frac: float = 0.30,
    prune_min_genes: int = 1000,
    coverage_quota: int = 35,
    coverage_pool: int = 50,
    coverage_max_added: int | None = 500,
    min_logfc: float = 0.5,
    max_padj: float = 0.05,
    min_in_pct: float = 0.20,
    min_pct_diff: float = 0.10,
    max_out_pct: float = 0.50,
    filter_mito: bool = True,
    filter_ribo: bool = True,
    min_cluster_cells: int = 10,
    batch_key: str | None = None,
    random_state: int = 0,
) -> tuple[list[str], dict[str, Any], list[str], dict[str, Any]]:
    """Single-pass automatic dual-track selection sharing one PCA+kNN graph.

    1. Track A (PCA / clustering set): conservatively prunes unstructured
       white-noise HVGs (``Moran Z < prune_min_z``), capped at ``prune_max_frac``
       and floored at ``min(prune_min_genes, len(base_genes))``.
    2. Track B (fair marker-coverage superset): reuses the exact same kNN graph
       to run Leiden + gated water-filling ``deficit`` (``contrast="rest"``),
       producing a clean, mito/ribo-free superset mask.
    """
    base_str = [str(g) for g in base_genes]
    obs_cols = [batch_key] if batch_key is not None else []
    ad_log, invalid_reason = _prepare_log_adata(adata, layer=counts_layer, obs_cols=obs_cols)
    if ad_log is None:
        prune_info = {
            "method": "auto_prune",
            "min_z": float(prune_min_z),
            "max_frac": float(prune_max_frac),
            "n_base": len(base_str),
            "n_pruned": 0,
            "n_kept": len(base_str),
            "frac_pruned": 0.0,
            "reason": invalid_reason,
        }
        _, cov_info = _select_from_cluster_markers(
            base_str,
            {},
            {},
            method="deficit",
            min_markers_per_cluster=int(coverage_quota),
            pool_size=int(coverage_pool),
            max_added=coverage_max_added,
        )
        cov_info["clustering_source"] = invalid_reason or "invalid_input"
        cov_info["reason"] = invalid_reason
        return base_str, prune_info, base_str, cov_info

    valid_base = [g for g in base_str if g in ad_log.var_names]
    n_base = len(valid_base)
    max_drop = int(math.floor(float(prune_max_frac) * n_base))
    floor_n = min(n_base, max(min(int(prune_min_genes), n_base), n_base - max_drop))

    # Build graph ONCE (pooled or per-batch) and reuse for both Track A pruning & Track B coverage
    Z_series: pd.Series | None = None
    prune_mode = "pooled"
    reused_sub: ad.AnnData | None = None
    batch_graphs: list[tuple[str, ad.AnnData, ad.AnnData]] = []

    if batch_key is not None and batch_key in ad_log.obs.columns:
        batches = ad_log.obs[batch_key].astype(str).to_numpy()
        z_list = []
        for bv in pd.unique(batches):
            bmask = batches == bv
            if int(bmask.sum()) < max(30, int(min_cluster_cells) * 2):
                continue
            sub_b_log = ad_log[bmask].copy()
            sub_b_graph = _build_base_graph(sub_b_log, valid_base, random_state=random_state)
            if sub_b_graph is None:
                continue
            _, zb = _morans_i_and_z_sparse(
                sub_b_log[:, valid_base].X, sub_b_graph.obsp["connectivities"]
            )
            z_list.append(zb)
            batch_graphs.append((str(bv), sub_b_log, sub_b_graph))
        if z_list:
            Z_series = pd.Series(np.nanmedian(np.vstack(z_list), axis=0), index=valid_base)
            prune_mode = f"per_batch_median({len(z_list)})"

    if Z_series is None:
        reused_sub = _build_base_graph(ad_log, valid_base, random_state=random_state)
        if reused_sub is not None:
            _, z_all = _morans_i_and_z_sparse(
                ad_log[:, valid_base].X, reused_sub.obsp["connectivities"]
            )
            Z_series = pd.Series(z_all, index=valid_base)

    # Track A: conservative noise pruning
    if Z_series is None or n_base <= floor_n:
        kept_pca = list(valid_base)
    else:
        kept_pca = [g for g in valid_base if float(Z_series[g]) >= float(prune_min_z)]
        if len(kept_pca) < floor_n:
            top_set = set(Z_series.sort_values(ascending=False).index[:floor_n].tolist())
            kept_pca = [g for g in valid_base if g in top_set]

    n_pruned = n_base - len(kept_pca)
    prune_info: dict[str, Any] = {
        "method": "auto_prune",
        "min_z": float(prune_min_z),
        "max_frac": float(prune_max_frac),
        "min_genes": int(floor_n),
        "n_base": int(n_base),
        "n_pruned": int(n_pruned),
        "n_kept": int(len(kept_pca)),
        "frac_pruned": float(n_pruned / max(n_base, 1)),
        "mode": prune_mode,
    }

    # Track B: reuse graph(s) for Leiden + gated water-filling deficit
    cluster_markers: dict[str, list[str]] = {}
    cluster_sizes: dict[str, int] = {}
    cov_source = "too_few_cells"
    if batch_graphs:
        n_b_used = 0
        for bv, sub_b_log, sub_b_graph in batch_graphs:
            sc.tl.leiden(
                sub_b_graph,
                resolution=1.0,
                flavor="igraph",
                n_iterations=2,
                directed=False,
                random_state=random_state,
            )
            lbl_b = sub_b_graph.obs["leiden"].astype(str).to_numpy()
            mk_b, cs_b = _rank_specific_markers_single(
                sub_b_log,
                lbl_b,
                contrast="rest",
                pool_size=int(coverage_pool),
                min_logfc=float(min_logfc),
                max_padj=float(max_padj),
                min_in_pct=float(min_in_pct),
                min_pct_diff=float(min_pct_diff),
                max_out_pct=float(max_out_pct),
                filter_mito=bool(filter_mito),
                filter_ribo=bool(filter_ribo),
                min_cluster_cells=int(min_cluster_cells),
            )
            if mk_b:
                n_b_used += 1
                for cl, genes in mk_b.items():
                    key = f"{bv}:{cl}"
                    cluster_markers[key] = genes
                    cluster_sizes[key] = cs_b.get(cl, 0)
        cov_source = f"per_batch_leiden_reused({n_b_used})" if n_b_used else "too_few_clusters"
    elif reused_sub is not None:
        sc.tl.leiden(
            reused_sub,
            resolution=1.0,
            flavor="igraph",
            n_iterations=2,
            directed=False,
            random_state=random_state,
        )
        lbl = reused_sub.obs["leiden"].astype(str).to_numpy()
        cluster_markers, cluster_sizes = _rank_specific_markers_single(
            ad_log,
            lbl,
            contrast="rest",
            pool_size=int(coverage_pool),
            min_logfc=float(min_logfc),
            max_padj=float(max_padj),
            min_in_pct=float(min_in_pct),
            min_pct_diff=float(min_pct_diff),
            max_out_pct=float(max_out_pct),
            filter_mito=bool(filter_mito),
            filter_ribo=bool(filter_ribo),
            min_cluster_cells=int(min_cluster_cells),
        )
        cov_source = "internal_leiden_reused"

    cov_added, cov_info = _select_from_cluster_markers(
        kept_pca,
        cluster_markers,
        cluster_sizes,
        method="deficit",
        min_markers_per_cluster=int(coverage_quota),
        pool_size=int(coverage_pool),
        max_added=coverage_max_added,
    )
    cov_info["clustering_source"] = cov_source
    cov_info["contrast"] = "rest"
    cov_info["min_logfc"] = float(min_logfc)
    cov_info["max_padj"] = float(max_padj)
    cov_info["min_in_pct"] = float(min_in_pct)
    cov_info["min_pct_diff"] = float(min_pct_diff)
    cov_info["max_out_pct"] = float(max_out_pct)
    cov_info["filter_mito"] = bool(filter_mito)
    cov_info["filter_ribo"] = bool(filter_ribo)
    cov_info["min_cluster_cells"] = int(min_cluster_cells)
    cov_info["batch_key"] = batch_key
    cov_info["groupby"] = None
    return kept_pca, prune_info, kept_pca + cov_added, cov_info


def _detection_rates(
    X: sp.spmatrix | np.ndarray,
    group_mask: np.ndarray,
    ref_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (in_pct, out_pct) detection fractions per gene."""
    n_in = int(group_mask.sum())
    if ref_mask is None:
        ref_mask = ~group_mask
    n_out = int(ref_mask.sum())
    if sp.issparse(X):
        X_csr = X.tocsr()
        in_nnz = np.asarray((X_csr[group_mask] > 0).sum(axis=0)).ravel()
        out_nnz = np.asarray((X_csr[ref_mask] > 0).sum(axis=0)).ravel()
    else:
        arr = np.asarray(X)
        in_nnz = np.sum(arr[group_mask] > 0, axis=0)
        out_nnz = np.sum(arr[ref_mask] > 0, axis=0)
    in_pct = in_nnz / max(n_in, 1)
    out_pct = out_nnz / max(n_out, 1)
    return np.asarray(in_pct, dtype=np.float64), np.asarray(out_pct, dtype=np.float64)


def _nearest_sister_map(
    W: sp.spmatrix,
    labels: np.ndarray,
    valid: list[str],
) -> dict[str, str]:
    """For each cluster c in ``valid``, return its closest neighbor cluster on ``W``."""
    s = pd.Series(labels).astype(str)
    cl_map = {c: i for i, c in enumerate(valid)}
    valid_mask = s.isin(valid).to_numpy()
    idx_valid = np.where(valid_mask)[0]
    if len(valid) < 2 or idx_valid.size < 2:
        return {}
    W_sub = W.tocsr()[idx_valid][:, idx_valid]
    ci = np.array([cl_map[c] for c in s.to_numpy()[valid_mask]])
    K = len(valid)
    H = sp.csr_matrix(
        (np.ones(len(idx_valid)), (np.arange(len(idx_valid)), ci)),
        shape=(len(idx_valid), K),
    )
    aff = (H.T @ W_sub @ H).toarray()
    np.fill_diagonal(aff, 0.0)
    sizes = np.bincount(ci, minlength=K).astype(float)
    norm_aff = aff / np.maximum(np.minimum(sizes[:, None], sizes[None, :]), 1.0)
    out: dict[str, str] = {}
    for i, c in enumerate(valid):
        j = int(np.argmax(norm_aff[i]))
        if norm_aff[i, j] > 0:
            out[c] = valid[j]
    return out


def _rank_specific_markers_single(
    ad_log: ad.AnnData,
    labels: np.ndarray,
    *,
    W: sp.spmatrix | None = None,
    contrast: ContrastMode = "rest",
    pool_size: int = 50,
    min_logfc: float = 0.5,
    max_padj: float = 0.05,
    min_in_pct: float = 0.20,
    min_pct_diff: float = 0.10,
    max_out_pct: float = 0.50,
    filter_mito: bool = True,
    filter_ribo: bool = True,
    min_cluster_cells: int = 10,
) -> tuple[dict[str, list[str]], dict[str, int]]:
    """Specific markers per cluster with logFC, padj, detection-rate, and mito/ribo gates."""
    s = pd.Series(labels, index=ad_log.obs_names).astype(str)
    vc = s.value_counts()
    valid = vc[vc >= int(min_cluster_cells)].index.tolist()
    if len(valid) < 2:
        return {}, {}
    cluster_sizes = {str(g): int(vc[g]) for g in valid}

    mask = s.isin(valid).to_numpy()
    tmp = ad_log[mask].copy()
    lbl_sub = s.to_numpy()[mask]
    tmp.obs["_scfair_grp"] = pd.Categorical(lbl_sub, categories=valid)
    var_to_idx = {str(g): i for i, g in enumerate(tmp.var_names)}

    # Precompute global in_pct / out_pct per valid cluster once (fast sparse sum)
    global_in: dict[str, np.ndarray] = {}
    global_out: dict[str, np.ndarray] = {}
    for grp in valid:
        gmask = lbl_sub == grp
        global_in[grp], global_out[grp] = _detection_rates(tmp.X, gmask)

    n_fetch = min(max(int(pool_size) * 4, 200), int(tmp.n_vars))
    rest_markers: dict[str, list[str]] = {g: [] for g in valid}
    if contrast in ("rest", "both"):
        sc.tl.rank_genes_groups(
            tmp,
            groupby="_scfair_grp",
            method="wilcoxon",
            n_genes=n_fetch,
            use_raw=False,
        )
        rg = tmp.uns["rank_genes_groups"]
        for grp in valid:
            in_p = global_in[grp]
            out_p = global_out[grp]
            kept: list[str] = []
            for nm, lfc, p in zip(rg["names"][grp], rg["logfoldchanges"][grp], rg["pvals_adj"][grp]):
                nm_s = str(nm)
                if _is_excluded_gene(nm_s, filter_mito=filter_mito, filter_ribo=filter_ribo):
                    continue
                if not (
                    np.isfinite(lfc)
                    and float(lfc) > float(min_logfc)
                    and np.isfinite(p)
                    and float(p) < float(max_padj)
                ):
                    continue
                idx = var_to_idx[nm_s]
                if (
                    in_p[idx] >= float(min_in_pct)
                    and (in_p[idx] - out_p[idx]) >= float(min_pct_diff)
                    and out_p[idx] <= float(max_out_pct)
                ):
                    kept.append(nm_s)
                    if len(kept) >= int(pool_size):
                        break
            rest_markers[grp] = kept

    nearest_markers: dict[str, list[str]] = {g: [] for g in valid}
    if contrast in ("nearest", "both") and W is not None:
        sister_map = _nearest_sister_map(W, labels, valid)
        for grp, sister in sister_map.items():
            pmask = (lbl_sub == grp) | (lbl_sub == sister)
            ptmp = tmp[pmask].copy()
            plbl = lbl_sub[pmask]
            ptmp.obs["_pair"] = pd.Categorical(plbl, categories=[grp, sister])
            sc.tl.rank_genes_groups(
                ptmp,
                groupby="_pair",
                groups=[grp],
                reference=sister,
                method="wilcoxon",
                n_genes=min(max(int(pool_size) * 2, 100), int(ptmp.n_vars)),
                use_raw=False,
            )
            rg_p = ptmp.uns["rank_genes_groups"]
            in_p, sis_p = _detection_rates(ptmp.X, plbl == grp, plbl == sister)
            g_out_p = global_out[grp]
            kept_n: list[str] = []
            for nm, lfc, p in zip(
                rg_p["names"][grp], rg_p["logfoldchanges"][grp], rg_p["pvals_adj"][grp]
            ):
                nm_s = str(nm)
                if _is_excluded_gene(nm_s, filter_mito=filter_mito, filter_ribo=filter_ribo):
                    continue
                if not (
                    np.isfinite(lfc)
                    and float(lfc) > float(min_logfc)
                    and np.isfinite(p)
                    and float(p) < float(max_padj)
                ):
                    continue
                idx = var_to_idx[nm_s]
                if (
                    in_p[idx] >= float(min_in_pct)
                    and (in_p[idx] - sis_p[idx]) >= float(min_pct_diff)
                    and g_out_p[idx] <= float(max_out_pct)
                ):
                    kept_n.append(nm_s)
                    if len(kept_n) >= int(pool_size):
                        break
            nearest_markers[grp] = kept_n

    if contrast == "rest":
        return rest_markers, cluster_sizes
    if contrast == "nearest":
        return nearest_markers, cluster_sizes
    # "both": interleave sister-contrast and 1-vs-rest markers (deduplicated) up to pool_size
    merged: dict[str, list[str]] = {}
    for grp in valid:
        seen: set[str] = set()
        out_list: list[str] = []
        r_list = rest_markers[grp]
        n_list = nearest_markers[grp]
        for i in range(max(len(r_list), len(n_list))):
            for src in (n_list, r_list):
                if i < len(src) and src[i] not in seen:
                    seen.add(src[i])
                    out_list.append(src[i])
                    if len(out_list) >= int(pool_size):
                        break
            if len(out_list) >= int(pool_size):
                break
        merged[grp] = out_list
    return merged, cluster_sizes


def _rank_specific_markers_batched(
    ad_log: ad.AnnData,
    base_genes: list[str],
    *,
    groupby: str | None,
    batch_key: str,
    contrast: ContrastMode = "rest",
    pool_size: int = 50,
    min_logfc: float = 0.5,
    max_padj: float = 0.05,
    min_in_pct: float = 0.20,
    min_pct_diff: float = 0.10,
    max_out_pct: float = 0.50,
    filter_mito: bool = True,
    filter_ribo: bool = True,
    min_cluster_cells: int = 10,
    resolution: float = 1.0,
    random_state: int = 0,
) -> tuple[dict[str, list[str]], dict[str, int], str]:
    """Batch-consistent specific marker ranking.

    Fixes donor-specific gene leakage: absent batches are scored as 0 (never
    ignored), and a gene must pass the specificity + significance gates in at
    least 50% of the batches where that cluster is present.
    """
    batches = ad_log.obs[batch_key].astype(str).to_numpy()
    uniq_b = pd.unique(batches)

    if groupby is not None:
        labels_all = ad_log.obs[groupby].astype(str).to_numpy()
        vc_all = pd.Series(labels_all).value_counts()
        # cluster -> total number of batches where cluster had >= min_cluster_cells
        n_batches_present: dict[str, int] = {}
        # cluster -> gene -> list of (score, lfc, padj, passed_gate) for batches where gene appeared
        per_cl_stats: dict[str, dict[str, list[tuple[float, float, float, bool]]]] = {}
        n_batches_used = 0
        var_to_idx = {str(g): i for i, g in enumerate(ad_log.var_names)}

        for bv in uniq_b:
            bmask = batches == bv
            if int(bmask.sum()) < int(min_cluster_cells) * 2:
                continue
            sub_b = ad_log[bmask].copy()
            lbl_b = labels_all[bmask]
            vc = pd.Series(lbl_b).value_counts()
            valid = vc[vc >= int(min_cluster_cells)].index.tolist()
            if len(valid) < 2:
                continue
            n_batches_used += 1
            vmask = np.isin(lbl_b, valid)
            sub_b = sub_b[vmask].copy()
            lbl_v = lbl_b[vmask]
            sub_b.obs["_scfair_grp"] = pd.Categorical(lbl_v, categories=valid)
            n_fetch = min(max(int(pool_size) * 4, 200), int(sub_b.n_vars))
            sc.tl.rank_genes_groups(
                sub_b,
                groupby="_scfair_grp",
                method="wilcoxon",
                n_genes=n_fetch,
                use_raw=False,
            )
            rg = sub_b.uns["rank_genes_groups"]
            for grp in valid:
                n_batches_present[grp] = n_batches_present.get(grp, 0) + 1
                in_p, out_p = _detection_rates(sub_b.X, lbl_v == grp)
                cl_dict = per_cl_stats.setdefault(str(grp), {})
                for nm, sc_val, lfc, p in zip(
                    rg["names"][grp],
                    rg["scores"][grp],
                    rg["logfoldchanges"][grp],
                    rg["pvals_adj"][grp],
                ):
                    nm_s = str(nm)
                    if _is_excluded_gene(nm_s, filter_mito=filter_mito, filter_ribo=filter_ribo):
                        continue
                    if not (np.isfinite(sc_val) and np.isfinite(lfc) and np.isfinite(p)):
                        continue
                    idx = var_to_idx[nm_s]
                    passed = bool(
                        float(lfc) > float(min_logfc)
                        and float(p) < float(max_padj)
                        and in_p[idx] >= float(min_in_pct)
                        and (in_p[idx] - out_p[idx]) >= float(min_pct_diff)
                        and out_p[idx] <= float(max_out_pct)
                    )
                    cl_dict.setdefault(nm_s, []).append(
                        (float(sc_val), float(lfc), float(p), passed)
                    )

        if n_batches_used == 0:
            mk, cs = _rank_specific_markers_single(
                ad_log,
                labels_all,
                contrast="rest",
                pool_size=pool_size,
                min_logfc=min_logfc,
                max_padj=max_padj,
                min_in_pct=min_in_pct,
                min_pct_diff=min_pct_diff,
                max_out_pct=max_out_pct,
                filter_mito=filter_mito,
                filter_ribo=filter_ribo,
                min_cluster_cells=min_cluster_cells,
            )
            return mk, cs, "pooled_fallback_small_batches"

        out: dict[str, list[str]] = {}
        cluster_sizes = {grp: int(vc_all.get(grp, 0)) for grp in n_batches_present}
        for grp, nb in n_batches_present.items():
            min_pass_batches = math.ceil(nb / 2.0)
            gmap = per_cl_stats.get(grp, {})
            scored: list[tuple[float, str]] = []
            for nm_s, vals in gmap.items():
                n_passed = sum(1 for v in vals if v[3])
                if n_passed < min_pass_batches:
                    continue
                # Pad absent batches with neutral/null values (score=0, lfc=0, padj=1)
                n_miss = max(0, nb - len(vals))
                scores_full = [v[0] for v in vals] + [0.0] * n_miss
                lfcs_full = [v[1] for v in vals] + [0.0] * n_miss
                padjs_full = [v[2] for v in vals] + [1.0] * n_miss
                med_sc = float(np.median(scores_full))
                med_lfc = float(np.median(lfcs_full))
                med_p = float(np.median(padjs_full))
                if med_lfc > float(min_logfc) and med_p < float(max_padj):
                    scored.append((med_sc, nm_s))
            scored.sort(key=lambda x: -x[0])
            out[grp] = [nm for _, nm in scored[: int(pool_size)]]
        return out, cluster_sizes, f"per_batch_consistent({n_batches_used})"

    # Unsupervised + batch_key: cluster and rank within each batch independently
    out_unsup: dict[str, list[str]] = {}
    sizes_unsup: dict[str, int] = {}
    n_batches_used = 0
    for bv in uniq_b:
        bmask = batches == bv
        if int(bmask.sum()) < int(min_cluster_cells) * 2:
            continue
        sub_b = ad_log[bmask].copy()
        lbl_b, W_b = _cluster_from_base(
            sub_b, base_genes, resolution=resolution, random_state=random_state
        )
        if lbl_b is None:
            continue
        mk_b, cs_b = _rank_specific_markers_single(
            sub_b,
            lbl_b,
            W=W_b,
            contrast=contrast,
            pool_size=pool_size,
            min_logfc=min_logfc,
            max_padj=max_padj,
            min_in_pct=min_in_pct,
            min_pct_diff=min_pct_diff,
            max_out_pct=max_out_pct,
            filter_mito=filter_mito,
            filter_ribo=filter_ribo,
            min_cluster_cells=min_cluster_cells,
        )
        if mk_b:
            n_batches_used += 1
            for cl, genes in mk_b.items():
                key = f"{bv}:{cl}"
                out_unsup[key] = genes
                sizes_unsup[key] = cs_b.get(cl, 0)
    if n_batches_used == 0:
        lbl, W_all = _cluster_from_base(
            ad_log, base_genes, resolution=resolution, random_state=random_state
        )
        if lbl is None:
            return {}, {}, "too_few_cells"
        mk, cs = _rank_specific_markers_single(
            ad_log,
            lbl,
            W=W_all,
            contrast=contrast,
            pool_size=pool_size,
            min_logfc=min_logfc,
            max_padj=max_padj,
            min_in_pct=min_in_pct,
            min_pct_diff=min_pct_diff,
            max_out_pct=max_out_pct,
            filter_mito=filter_mito,
            filter_ribo=filter_ribo,
            min_cluster_cells=min_cluster_cells,
        )
        return mk, cs, "pooled_fallback_small_batches"
    return out_unsup, sizes_unsup, f"per_batch_leiden({n_batches_used})"


def _select_from_cluster_markers(
    base_genes: list[str],
    cluster_markers: dict[str, list[str]],
    cluster_sizes: dict[str, int],
    *,
    method: CoverageMethod = "deficit",
    min_markers_per_cluster: int = 25,
    pool_size: int = 50,
    max_added: int | None = 500,
) -> tuple[list[str], dict[str, Any]]:
    """Apply water-filling ``deficit``, ``strict``, or ``round_robin`` selection.

    Returns HDF5-safe metadata (per-cluster summary stored as a DataFrame rather
    than a dict keyed by cluster names that may contain ``'/'``).
    """
    selected = set(base_genes)
    added: list[str] = []
    cap = int(max_added) if max_added is not None else None
    quota = int(min_markers_per_cluster)
    pool_m = int(pool_size)

    pools: dict[str, list[str]] = {c: mlist[:pool_m] for c, mlist in cluster_markers.items()}
    pool_sets: dict[str, set[str]] = {c: set(pl) for c, pl in pools.items()}
    cov_before: dict[str, int] = {
        c: int(sum(g in selected for g in pl)) for c, pl in pools.items()
    }
    cov_curr: dict[str, int] = dict(cov_before)
    added_for_cluster: dict[str, int] = {c: 0 for c in pools}
    hit_cap = False

    if cluster_markers and (cap is None or cap > 0):
        clusters = sorted(pools.keys())
        ptrs = {c: 0 for c in clusters}

        if method == "deficit":
            # Water-filling max-min: every step gives +1 gene to the cluster
            # with the lowest current coverage (< quota). Fair even when capped!
            while cap is None or len(added) < cap:
                # Advance pointers past already-selected genes
                eligible: list[str] = []
                for c in clusters:
                    if cov_curr[c] >= quota:
                        continue
                    pl = pools[c]
                    while ptrs[c] < len(pl) and pl[ptrs[c]] in selected:
                        ptrs[c] += 1
                    if ptrs[c] < len(pl):
                        eligible.append(c)
                if not eligible:
                    break
                c_min = min(eligible, key=lambda c: (cov_curr[c], c))
                g = pools[c_min][ptrs[c_min]]
                ptrs[c_min] += 1
                selected.add(g)
                added.append(g)
                added_for_cluster[c_min] += 1
                for c2, pset in pool_sets.items():
                    if g in pset:
                        cov_curr[c2] += 1
            if cap is not None and len(added) >= cap:
                # Check if any cluster still had eligible markers below quota
                for c in clusters:
                    if cov_curr[c] < quota and any(g not in selected for g in pools[c]):
                        hit_cap = True
                        break

        elif method == "strict":
            # Water-filling across top-`quota` markers per cluster
            strict_pools = {c: pools[c][:quota] for c in clusters}
            while cap is None or len(added) < cap:
                eligible = []
                for c in clusters:
                    pl = strict_pools[c]
                    while ptrs[c] < len(pl) and pl[ptrs[c]] in selected:
                        ptrs[c] += 1
                    if ptrs[c] < len(pl):
                        eligible.append(c)
                if not eligible:
                    break
                c_min = min(eligible, key=lambda c: (cov_curr[c], c))
                g = strict_pools[c_min][ptrs[c_min]]
                ptrs[c_min] += 1
                selected.add(g)
                added.append(g)
                added_for_cluster[c_min] += 1
                for c2, pset in pool_sets.items():
                    if g in pset:
                        cov_curr[c2] += 1
            if cap is not None and len(added) >= cap:
                for c in clusters:
                    if any(g not in selected for g in strict_pools[c]):
                        hit_cap = True
                        break

        elif method == "round_robin":
            budget = 200 if cap is None else cap
            clusters_rr = sorted(clusters, key=lambda c: (cov_before[c], c))
            while len(added) < budget:
                progressed = False
                for c in clusters_rr:
                    if len(added) >= budget:
                        break
                    pl = pools[c]
                    while ptrs[c] < len(pl) and pl[ptrs[c]] in selected:
                        ptrs[c] += 1
                    if ptrs[c] < len(pl):
                        g = pl[ptrs[c]]
                        ptrs[c] += 1
                        selected.add(g)
                        added.append(g)
                        added_for_cluster[c] += 1
                        for c2, pset in pool_sets.items():
                            if g in pset:
                                cov_curr[c2] += 1
                        progressed = True
                if not progressed:
                    break
        else:
            raise ValueError(
                f"Unknown coverage method={method!r}. Use 'deficit', 'strict', or 'round_robin'."
            )

    summary_rows = [
        {
            "cluster": str(c),
            "n_cells": int(cluster_sizes.get(c, 0)),
            "n_candidates": int(len(pools[c])),
            "coverage_before": int(cov_before[c]),
            "coverage_after": int(cov_curr[c]),
            "n_added": int(added_for_cluster[c]),
            "deficit_remaining": int(max(0, quota - cov_curr[c])),
        }
        for c in sorted(pools.keys())
    ]
    cluster_summary = pd.DataFrame(
        summary_rows,
        columns=[
            "cluster",
            "n_cells",
            "n_candidates",
            "coverage_before",
            "coverage_after",
            "n_added",
            "deficit_remaining",
        ],
    )

    n_deprived_before = int(sum(v < quota for v in cov_before.values()))
    n_deprived_after = int(sum(v < quota for v in cov_curr.values()))
    info: dict[str, Any] = {
        "method": str(method),
        "min_markers_per_cluster": quota,
        "pool_size": pool_m,
        "max_added": cap,
        "hit_max_added": bool(hit_cap),
        "n_base": len(base_genes),
        "n_added": len(added),
        "n_total": len(base_genes) + len(added),
        "n_clusters": len(pools),
        "n_clusters_deprived_before": n_deprived_before,
        "n_clusters_deprived_after": n_deprived_after,
        "min_coverage_before": min(cov_before.values()) if cov_before else None,
        "min_coverage_after": min(cov_curr.values()) if cov_curr else None,
        "median_coverage_before": (
            float(np.median(list(cov_before.values()))) if cov_before else None
        ),
        "median_coverage_after": (
            float(np.median(list(cov_curr.values()))) if cov_curr else None
        ),
        "cluster_summary": cluster_summary,
        "added_genes": added,
    }
    return added, info


def _augment_deficit_genes(
    adata: Any,
    base_genes: list[str],
    *,
    counts_layer: str | None = None,
    method: CoverageMethod = "deficit",
    contrast: ContrastMode = "rest",
    min_markers_per_cluster: int = 25,
    pool_size: int = 50,
    min_logfc: float = 0.5,
    max_padj: float = 0.05,
    min_in_pct: float = 0.20,
    min_pct_diff: float = 0.10,
    max_out_pct: float = 0.50,
    filter_mito: bool = True,
    filter_ribo: bool = True,
    min_cluster_cells: int = 10,
    max_added: int | None = 500,
    groupby: str | None = None,
    batch_key: str | None = None,
    resolution: float = 1.0,
    random_state: int = 0,
    warn_unmet: bool = True,
) -> tuple[list[str], dict[str, Any]]:
    """Internal helper shared by Track A (``balance_method='deficit'``) and Track B."""
    obs_cols = [c for c in (groupby, batch_key) if c is not None]
    ad_log, invalid_reason = _prepare_log_adata(adata, layer=counts_layer, obs_cols=obs_cols)
    base_str = [str(g) for g in base_genes]

    if ad_log is None:
        _, info = _select_from_cluster_markers(
            base_str,
            {},
            {},
            method=method,
            min_markers_per_cluster=min_markers_per_cluster,
            pool_size=pool_size,
            max_added=max_added,
        )
        info["clustering_source"] = invalid_reason or "invalid_input"
        info["reason"] = invalid_reason
        return base_str, info

    if batch_key is not None:
        cluster_markers, cluster_sizes, mode_tag = _rank_specific_markers_batched(
            ad_log,
            base_str,
            groupby=groupby,
            batch_key=batch_key,
            contrast=contrast,
            pool_size=pool_size,
            min_logfc=min_logfc,
            max_padj=max_padj,
            min_in_pct=min_in_pct,
            min_pct_diff=min_pct_diff,
            max_out_pct=max_out_pct,
            filter_mito=filter_mito,
            filter_ribo=filter_ribo,
            min_cluster_cells=min_cluster_cells,
            resolution=resolution,
            random_state=random_state,
        )
    else:
        W_graph: sp.spmatrix | None = None
        if groupby is not None:
            labels = ad_log.obs[groupby].astype(str).to_numpy()
            mode_tag = f"groupby:{groupby}"
            if contrast in ("nearest", "both"):
                sub_g = _build_base_graph(ad_log, base_str, random_state=random_state)
                W_graph = sub_g.obsp["connectivities"] if sub_g is not None else None
        else:
            labels, W_graph = _cluster_from_base(
                ad_log, base_str, resolution=resolution, random_state=random_state
            )
            mode_tag = "internal_leiden"
        if labels is None:
            cluster_markers, cluster_sizes = {}, {}
            mode_tag = "too_few_cells"
        else:
            cluster_markers, cluster_sizes = _rank_specific_markers_single(
                ad_log,
                labels,
                W=W_graph,
                contrast=contrast,
                pool_size=pool_size,
                min_logfc=min_logfc,
                max_padj=max_padj,
                min_in_pct=min_in_pct,
                min_pct_diff=min_pct_diff,
                max_out_pct=max_out_pct,
                filter_mito=filter_mito,
                filter_ribo=filter_ribo,
                min_cluster_cells=min_cluster_cells,
            )

    added, info = _select_from_cluster_markers(
        base_str,
        cluster_markers,
        cluster_sizes,
        method=method,
        min_markers_per_cluster=min_markers_per_cluster,
        pool_size=pool_size,
        max_added=max_added,
    )
    info["clustering_source"] = mode_tag
    info["contrast"] = str(contrast)
    info["min_logfc"] = float(min_logfc)
    info["max_padj"] = float(max_padj)
    info["min_in_pct"] = float(min_in_pct)
    info["min_pct_diff"] = float(min_pct_diff)
    info["max_out_pct"] = float(max_out_pct)
    info["filter_mito"] = bool(filter_mito)
    info["filter_ribo"] = bool(filter_ribo)
    info["min_cluster_cells"] = int(min_cluster_cells)
    info["batch_key"] = batch_key
    info["groupby"] = groupby

    if (
        warn_unmet
        and method in ("deficit", "strict")
        and info["n_clusters"] > 0
        and info["n_clusters_deprived_after"] > 0
    ):
        reasons = []
        if int(pool_size) < int(min_markers_per_cluster):
            reasons.append(f"pool_size={pool_size} < min_markers_per_cluster={min_markers_per_cluster}")
        if info["hit_max_added"]:
            reasons.append(f"hit max_added={max_added}")
        if not reasons:
            reasons.append("fewer markers passed specificity/significance gates")
        warnings.warn(
            f"{info['n_clusters_deprived_after']}/{info['n_clusters']} cluster(s) remained "
            f"below min_markers_per_cluster={min_markers_per_cluster} "
            f"(min_coverage_after={info['min_coverage_after']}; {'; '.join(reasons)}).",
            UserWarning,
            stacklevel=3,
        )

    return base_str + added, info


def select_coverage_genes(
    adata: Any,
    *,
    base_key: str = "highly_variable",
    groupby: str | None = None,
    method: CoverageMethod = "deficit",
    contrast: ContrastMode = "rest",
    min_markers_per_cluster: int = 35,
    pool_size: int = 50,
    max_added: int | None = 500,
    min_logfc: float = 0.5,
    max_padj: float = 0.05,
    min_in_pct: float = 0.20,
    min_pct_diff: float = 0.10,
    max_out_pct: float = 0.50,
    filter_mito: bool = True,
    filter_ribo: bool = True,
    min_cluster_cells: int = 10,
    resolution: float = 1.0,
    batch_key: str | None = None,
    key_added: str = "highly_variable_coverage",
    layer: str | None = None,
    random_state: int = 0,
    inplace: bool = True,
) -> pd.DataFrame | None:
    """Build a fair marker-coverage gene mask (Track B) on top of a base HVG set.

    Unlike ``adata.var["highly_variable"]`` (Track A, tuned for clean PCA and
    clustering), ``select_coverage_genes`` constructs a superset mask
    (``adata.var[key_added]``) targeting at least ``min_markers_per_cluster``
    specific markers per discovered subpopulation. Warns if any cluster cannot
    reach the target (due to ``max_added``, ``pool_size``, or specificity gates).

    Parameters
    ----------
    adata
        AnnData with an existing boolean base mask in ``adata.var[base_key]``.
    base_key
        Column in ``adata.var`` defining the starting HVG set.
    groupby
        Optional ``adata.obs`` cluster/label column (e.g. ``"leiden"`` after
        your own clustering). When ``None``, runs an internal lightweight
        Leiden clustering on ``base_key`` without modifying ``adata.obs`` or
        ``adata.obsm``.
    method
        - ``"deficit"`` (default): water-filling max-min top-up — each step
          adds 1 missing specific marker to the cluster with the lowest current
          coverage until every cluster reaches ``min_markers_per_cluster`` (or
          ``max_added`` is reached).
        - ``"strict"``: water-filling across each cluster's top
          ``min_markers_per_cluster`` specific markers.
        - ``"round_robin"``: cycle across clusters adding 1 missing specific
          marker per cluster per round up to ``max_added`` (default 200 if None).
    contrast
        - ``"rest"`` (default): 1-vs-rest Wilcoxon markers.
        - ``"nearest"``: 1-vs-nearest-sister-cluster markers on the kNN graph
          (specifically targets closely related subpopulations).
        - ``"both"``: interleaves nearest-sister and 1-vs-rest markers.
    min_markers_per_cluster
        Target minimum number of specific markers per cluster.
    pool_size
        Number of top specific markers inspected per cluster.
    max_added
        Optional cap on total added genes (``None`` for uncapped).
    min_logfc, max_padj
        Fold-change and adjusted p-value gates on Wilcoxon markers.
    min_in_pct, min_pct_diff, max_out_pct
        Detection-rate specificity gates: in-cluster fraction >= ``min_in_pct``,
        ``in_pct - out_pct >= min_pct_diff``, and out-of-cluster fraction <=
        ``max_out_pct`` (blocks ubiquitous housekeeping genes like Malat1/Ubb).
    filter_mito, filter_ribo
        Exclude mitochondrial and ribosomal structural-protein genes from added
        coverage markers (both default True).
    min_cluster_cells
        Ignore clusters with fewer than this many cells.
    resolution
        Leiden resolution used only when ``groupby is None``.
    batch_key
        Optional ``adata.obs`` batch column. When set with ``groupby``, scores
        within each batch (absent batches scored 0) and requires passing gates
        in at least 50% of batches where the cluster is present.
    key_added
        Output boolean column name in ``adata.var``. Also writes
        ``f"{key_added}_added"`` and an HDF5-safe audit table in
        ``adata.uns["scfair"]["coverage"]["cluster_summary"]``.
    layer
        Optional layer with raw counts or non-negative log-normalized expression.
    random_state
        Seed for internal PCA/kNN/Leiden when ``groupby is None``.
    inplace
        If True, write results to ``adata`` and return ``None``; otherwise
        return a DataFrame with ``[key_added, f"{key_added}_added"]``.
    """
    if getattr(adata, "isbacked", False):
        raise NotImplementedError(
            "backed AnnData is not supported by select_coverage_genes. "
            "Call adata = adata.to_memory() first."
        )
    if method not in _COVERAGE_METHODS:
        raise ValueError(
            f"Unknown method={method!r}. Expected one of {sorted(_COVERAGE_METHODS)}."
        )
    if contrast not in _CONTRAST_MODES:
        raise ValueError(
            f"Unknown contrast={contrast!r}. Expected one of {sorted(_CONTRAST_MODES)}."
        )
    if base_key not in adata.var.columns:
        raise ValueError(
            f"base_key={base_key!r} not in adata.var. "
            "Run highly_variable_genes() first or pass an existing boolean var column."
        )
    if groupby is not None and groupby not in adata.obs.columns:
        raise ValueError(f"groupby={groupby!r} not in adata.obs")
    if batch_key is not None:
        if batch_key not in adata.obs.columns:
            raise ValueError(f"batch_key={batch_key!r} not in adata.obs")
        if int(pd.isna(adata.obs[batch_key]).sum()) > 0:
            raise ValueError(f"batch_key={batch_key!r} contains missing values.")
    if int(min_markers_per_cluster) < 0:
        raise ValueError("min_markers_per_cluster must be >= 0.")
    if int(pool_size) < 1:
        raise ValueError("pool_size must be >= 1.")
    if int(min_cluster_cells) < 2:
        raise ValueError("min_cluster_cells must be >= 2.")
    if max_added is not None and int(max_added) < 0:
        raise ValueError("max_added must be >= 0 or None.")

    dup_var = adata.var_names[adata.var_names.duplicated()]
    if len(dup_var):
        raise ValueError("adata.var_names contains duplicates; call adata.var_names_make_unique().")
    dup_obs = adata.obs_names[adata.obs_names.duplicated()]
    if len(dup_obs):
        raise ValueError("adata.obs_names contains duplicates; call adata.obs_names_make_unique().")

    base_mask = np.asarray(adata.var[base_key].to_numpy(), dtype=bool)
    base_genes = [str(g) for g in adata.var_names[base_mask]]
    if not base_genes:
        warnings.warn(
            f"base_key={base_key!r} has 0 selected genes; select_coverage_genes cannot cluster.",
            UserWarning,
            stacklevel=2,
        )

    selected_genes, info = _augment_deficit_genes(
        adata,
        base_genes,
        counts_layer=layer,
        method=method,
        contrast=contrast,
        min_markers_per_cluster=int(min_markers_per_cluster),
        pool_size=int(pool_size),
        min_logfc=float(min_logfc),
        max_padj=float(max_padj),
        min_in_pct=float(min_in_pct),
        min_pct_diff=float(min_pct_diff),
        max_out_pct=float(max_out_pct),
        filter_mito=bool(filter_mito),
        filter_ribo=bool(filter_ribo),
        min_cluster_cells=int(min_cluster_cells),
        max_added=max_added,
        groupby=groupby,
        batch_key=batch_key,
        resolution=float(resolution),
        random_state=int(random_state),
        warn_unmet=True,
    )

    sel_set = set(selected_genes)
    added_set = set(info["added_genes"])
    var_names_str = [str(g) for g in adata.var_names]
    cov_mask = np.array([g in sel_set for g in var_names_str], dtype=bool)
    added_mask = np.array([g in added_set for g in var_names_str], dtype=bool)

    added_col = f"{key_added}_added"
    if not inplace:
        return pd.DataFrame(
            {key_added: cov_mask, added_col: added_mask},
            index=adata.var_names.copy(),
        )

    adata.var[key_added] = cov_mask
    adata.var[added_col] = added_mask
    scfair_uns = adata.uns.get(UNS_KEY)
    if not isinstance(scfair_uns, dict):
        scfair_uns = {}
        adata.uns[UNS_KEY] = scfair_uns
    info_store = dict(info)
    info_store["base_key"] = str(base_key)
    info_store["key_added"] = str(key_added)
    scfair_uns["coverage"] = info_store
    return None
