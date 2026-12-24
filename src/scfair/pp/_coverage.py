"""Fair marker-coverage augmentation (Track B) and noise-pruning / deficit helpers (Track A).

Shared single-source-of-truth helpers:
- ``_build_graph_context``: builds PCA + kNN graph(s) once (pooled or per-batch).
- ``_prune_from_context`` / ``_prune_unstructured_hvgs``: Track A noise pruning.
- ``_rank_specific_markers_single`` / ``_rank_specific_markers_batched``: unified
  specificity-gated marker ranking supporting ``contrast in ("rest", "nearest", "both")``
  and >=50% cross-batch consistency (for BOTH supervised ``groupby`` and unsupervised
  ``batch_key`` paths!).
- ``_run_auto_dual_track``: single-pass Track A + Track B reusing one graph context.
- :func:`select_coverage_genes`: Track B public entry point.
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
    """Build a slim, log-normalized AnnData without mutating ``adata``."""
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
    I_val = np.full(numer.shape, np.nan, dtype=np.float64)
    np.divide((n / S0) * numer, denom, out=I_val, where=denom > 1e-12)
    Z_val = np.where(np.isfinite(I_val), (I_val - E_I) / sd_I, -np.inf)
    return I_val, Z_val


def _build_graph_context(
    ad_log: ad.AnnData,
    valid_base: list[str],
    *,
    batch_key: str | None = None,
    min_batch_cells: int = 30,
    random_state: int = 0,
) -> dict[str, Any]:
    """Build PCA + kNN graph(s) once (per-batch if ``batch_key`` is set, else pooled)."""
    batch_graphs: list[tuple[str, ad.AnnData, ad.AnnData]] = []
    pooled_graph: ad.AnnData | None = None

    if batch_key is not None and batch_key in ad_log.obs.columns:
        batches = ad_log.obs[batch_key].astype(str).to_numpy()
        for bv in pd.unique(batches):
            bmask = batches == bv
            if int(bmask.sum()) < int(min_batch_cells):
                continue
            sub_b_log = ad_log[bmask].copy()
            sub_b_graph = _build_base_graph(sub_b_log, valid_base, random_state=random_state)
            if sub_b_graph is not None:
                batch_graphs.append((str(bv), sub_b_log, sub_b_graph))

    if not batch_graphs:
        pooled_graph = _build_base_graph(ad_log, valid_base, random_state=random_state)

    return {"batch_graphs": batch_graphs, "pooled_graph": pooled_graph}


def _permute_columns_independently(
    X: sp.spmatrix | np.ndarray,
    rng: np.random.Generator,
) -> sp.spmatrix | np.ndarray:
    """Independently permute each column across rows (cells), preserving sparsity & marginals."""
    n_rows, n_cols = int(X.shape[0]), int(X.shape[1])
    if n_rows <= 1 or n_cols == 0:
        return X.copy()
    if sp.issparse(X):
        X_csc = X.tocsc()
        indptr = X_csc.indptr.copy()
        data = X_csc.data.copy()
        new_indices = np.empty_like(X_csc.indices)
        for j in range(n_cols):
            start, end = int(indptr[j]), int(indptr[j + 1])
            k = end - start
            if k > 0:
                if k == n_rows:
                    perm = rng.permutation(n_rows)
                    data[start:end] = data[start:end][perm]
                    new_indices[start:end] = np.arange(n_rows, dtype=new_indices.dtype)
                else:
                    chosen = rng.choice(n_rows, size=k, replace=False)
                    order = np.argsort(chosen)
                    new_indices[start:end] = chosen[order]
                    data[start:end] = data[start:end][order]
        return sp.csc_matrix((data, new_indices, indptr), shape=X_csc.shape)
    arr = np.asarray(X, dtype=np.float64).copy()
    for j in range(n_cols):
        rng.shuffle(arr[:, j])
    return arr


def _combine_batch_z(z_list: list[np.ndarray]) -> np.ndarray:
    """Combine per-batch Moran Z arrays via max(Stouffer Z, max Z)."""
    z_mat = np.vstack(z_list)
    n_fin = np.sum(np.isfinite(z_mat), axis=0)
    z_stouffer = np.where(
        n_fin > 0, np.nansum(z_mat, axis=0) / np.sqrt(np.maximum(n_fin, 1.0)), -np.inf
    )
    z_max = np.where(n_fin > 0, np.nanmax(z_mat, axis=0), -np.inf)
    return np.maximum(z_stouffer, z_max)


def _prune_from_context(
    ad_log: ad.AnnData,
    valid_base: list[str],
    ctx: dict[str, Any],
    *,
    min_z: float = 3.0,
    min_genes: int = 500,
    max_frac: float | None = None,
    method_label: str = "prune",
    calibrate_null: bool = True,
    null_quantile: float = 0.95,
    n_decoys: int = 200,
    random_state: int = 0,
) -> tuple[list[str], dict[str, Any]]:
    """Single source of truth for Moran-Z noise pruning (used by both ``prune`` and ``auto``).

    When ``calibrate_null=True`` (default), permutes up to ``n_decoys`` sampled
    base genes across cells (within each batch when ``batch_key`` is set) and
    scores them with the exact same Moran's I + batch-combination statistic.
    The effective pruning threshold is ``max(min_z, quantile(Z_decoy, null_quantile))``,
    automatically cancelling both zero-inflation heavy tails and multi-batch
    multiple-testing inflation.
    """
    n_base = len(valid_base)
    floor_n = min(int(min_genes), n_base)
    if max_frac is not None:
        max_drop = int(math.floor(float(max_frac) * n_base))
        floor_n = min(n_base, max(floor_n, n_base - max_drop))

    if n_base <= floor_n:
        return list(valid_base), {
            "method": method_label,
            "min_z": float(min_z),
            "effective_min_z": float(min_z),
            "empirical_null_q95": None,
            "max_frac": max_frac,
            "min_genes": int(floor_n),
            "n_base": n_base,
            "n_pruned": 0,
            "n_kept": n_base,
            "frac_pruned": 0.0,
            "reason": "base_at_or_below_floor",
        }

    batch_graphs = ctx["batch_graphs"]
    pooled_graph = ctx["pooled_graph"]
    Z_series: pd.Series | None = None
    z_decoy: np.ndarray | None = None
    mode_tag = "pooled"

    rng = np.random.default_rng(int(random_state) + 1729)
    decoy_genes: list[str] = []
    if calibrate_null and n_base > 0 and int(n_decoys) > 0:
        n_d = min(int(n_decoys), n_base)
        decoy_idx = rng.choice(n_base, size=n_d, replace=False)
        decoy_genes = [valid_base[int(i)] for i in decoy_idx]

    if batch_graphs:
        z_list = [
            _morans_i_and_z_sparse(sub_b_log[:, valid_base].X, sub_b_graph.obsp["connectivities"])[1]
            for _, sub_b_log, sub_b_graph in batch_graphs
        ]
        # Keep if combined Stouffer Z passes (no sample-size shrinkage from splitting
        # into batches) OR if any batch has clear local structure (preserves
        # donor-restricted / disease-specific cell types).
        Z_series = pd.Series(_combine_batch_z(z_list), index=valid_base)
        mode_tag = f"per_batch_stouffer_max({len(z_list)})"
        if decoy_genes:
            z_decoy_list = [
                _morans_i_and_z_sparse(
                    _permute_columns_independently(sub_b_log[:, decoy_genes].X, rng),
                    sub_b_graph.obsp["connectivities"],
                )[1]
                for _, sub_b_log, sub_b_graph in batch_graphs
            ]
            z_decoy = _combine_batch_z(z_decoy_list)
    elif pooled_graph is not None:
        _, z_all = _morans_i_and_z_sparse(
            ad_log[:, valid_base].X, pooled_graph.obsp["connectivities"]
        )
        Z_series = pd.Series(z_all, index=valid_base)
        if decoy_genes:
            _, z_decoy = _morans_i_and_z_sparse(
                _permute_columns_independently(ad_log[:, decoy_genes].X, rng),
                pooled_graph.obsp["connectivities"],
            )

    if Z_series is None:
        return list(valid_base), {
            "method": method_label,
            "min_z": float(min_z),
            "effective_min_z": float(min_z),
            "empirical_null_q95": None,
            "max_frac": max_frac,
            "min_genes": int(floor_n),
            "n_base": n_base,
            "n_pruned": 0,
            "n_kept": n_base,
            "frac_pruned": 0.0,
            "reason": "too_few_cells_or_pcs",
        }

    null_q: float | None = None
    eff_min_z = float(min_z)
    if z_decoy is not None:
        fin_d = z_decoy[np.isfinite(z_decoy)]
        if fin_d.size >= 10:
            null_q = float(np.quantile(fin_d, float(null_quantile)))
            eff_min_z = max(float(min_z), null_q)

    kept = [g for g in valid_base if float(Z_series[g]) >= eff_min_z]
    if len(kept) < floor_n:
        top_set = set(Z_series.sort_values(ascending=False).index[:floor_n].tolist())
        kept = [g for g in valid_base if g in top_set]

    n_pruned = n_base - len(kept)
    return kept, {
        "method": method_label,
        "min_z": float(min_z),
        "effective_min_z": float(eff_min_z),
        "empirical_null_q95": null_q,
        "n_decoys": len(decoy_genes),
        "max_frac": max_frac,
        "min_genes": int(floor_n),
        "n_base": n_base,
        "n_pruned": int(n_pruned),
        "n_kept": len(kept),
        "frac_pruned": float(n_pruned / max(n_base, 1)),
        "mode": mode_tag,
    }


def _prune_unstructured_hvgs(
    adata: Any,
    base_genes: list[str],
    *,
    counts_layer: str | None = None,
    min_z: float = 3.0,
    min_genes: int = 500,
    max_frac: float | None = None,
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
            "frac_pruned": 0.0,
            "reason": reason,
        }
    valid_base = [g for g in base_str if g in ad_log.var_names]
    ctx = _build_graph_context(ad_log, valid_base, batch_key=batch_key, random_state=random_state)
    return _prune_from_context(
        ad_log,
        valid_base,
        ctx,
        min_z=min_z,
        min_genes=min_genes,
        max_frac=max_frac,
        method_label="prune",
        random_state=random_state,
    )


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

    global_in: dict[str, np.ndarray] = {}
    global_out: dict[str, np.ndarray] = {}
    for grp in valid:
        global_in[grp], global_out[grp] = _detection_rates(tmp.X, lbl_sub == grp)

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


def _match_clusters_across_batches(
    per_batch_mk: list[tuple[str, dict[str, list[str]], dict[str, int], dict[str, np.ndarray]]],
    *,
    min_jaccard: float = 0.20,
    min_shared: int = 3,
    min_centroid_corr: float = 0.50,
    top_k: int = 50,
) -> list[list[tuple[str, str, list[str], int]]]:
    """Group matching clusters across different batches by marker overlap OR HVG centroid correlation.

    Using HVG centroid Pearson correlation in addition to marker Jaccard ensures
    that a cluster with a strong batch-specific gene spike still matches its true
    counterpart in other batches (so batch-only genes are filtered out), while a
    genuinely donor/disease-specific cell type remains unmatched and gets flagged
    ``single_batch_only=True``.
    """
    nodes: list[tuple[str, str, list[str], int, set[str], np.ndarray]] = []
    for bv, mk_b, cs_b, cent_b in per_batch_mk:
        for cl, glist in mk_b.items():
            vec = cent_b[cl]
            v_c = vec - float(np.mean(vec))
            norm = float(np.linalg.norm(v_c))
            v_unit = v_c / norm if norm > 1e-12 else np.zeros_like(v_c)
            nodes.append((bv, cl, glist, int(cs_b.get(cl, 0)), set(glist[:top_k]), v_unit))
    n = len(nodes)
    parent = list(range(n))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(x: int, y: int) -> None:
        rx, ry = _find(x), _find(y)
        if rx != ry:
            parent[rx] = ry

    for i in range(n):
        bi, _, _, _, si, vi = nodes[i]
        for j in range(i + 1, n):
            bj, _, _, _, sj, vj = nodes[j]
            if bi == bj:
                continue
            matched = False
            if si and sj:
                inter = len(si & sj)
                if inter >= min_shared:
                    union_sz = len(si | sj)
                    if union_sz > 0 and (inter / union_sz) >= min_jaccard:
                        matched = True
            if not matched and vi.size > 0 and vj.size == vi.size:
                if float(np.dot(vi, vj)) >= min_centroid_corr:
                    matched = True
            if matched:
                _union(i, j)

    comps: dict[int, list[tuple[str, str, list[str], int]]] = {}
    for i, (bv, cl, glist, sz, _, _) in enumerate(nodes):
        comps.setdefault(_find(i), []).append((bv, cl, glist, sz))
    return list(comps.values())


def _rank_markers_from_context(
    ad_log: ad.AnnData,
    valid_base: list[str],
    ctx: dict[str, Any],
    *,
    groupby: str | None = None,
    batch_key: str | None = None,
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
) -> tuple[dict[str, list[str]], dict[str, int], dict[str, int], str]:
    """Single source of truth for marker ranking across all modes.

    Returns ``(cluster_markers, cluster_sizes, cluster_n_batches, mode_tag)``.

    Batch-consistency rules:
    - ``nb == 1`` (single-batch-only / donor-unique cell type): markers are KEPT
      and flagged as ``single_batch_only=True`` in ``cluster_summary`` (with a
      warning) so disease-specific / rare donor types are not silently dropped.
    - ``nb == 2``: requires passing in BOTH batches (2/2) to block 1-batch artifacts.
    - ``nb >= 3``: requires passing in at least ``ceil(nb / 2)`` of the ``nb``
      batches where that (matched) cluster is present.
    """
    rank_kw = dict(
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

    batch_graphs = ctx["batch_graphs"]
    pooled_graph = ctx["pooled_graph"]

    if batch_key is not None and batch_graphs:
        if groupby is not None:
            labels_all = ad_log.obs[groupby].astype(str).to_numpy()
            vc_all = pd.Series(labels_all).value_counts()
            n_batches_present: dict[str, int] = {}
            per_cl_ranks: dict[str, dict[str, list[float]]] = {}
            n_batches_used = 0
            for _, sub_b_log, sub_b_graph in batch_graphs:
                lbl_b = sub_b_log.obs[groupby].astype(str).to_numpy()
                W_b = sub_b_graph.obsp["connectivities"] if contrast in ("nearest", "both") else None
                mk_b, _ = _rank_specific_markers_single(sub_b_log, lbl_b, W=W_b, **rank_kw)
                if not mk_b:
                    continue
                n_batches_used += 1
                for grp, glist in mk_b.items():
                    n_batches_present[grp] = n_batches_present.get(grp, 0) + 1
                    gmap = per_cl_ranks.setdefault(grp, {})
                    for rank_idx, nm in enumerate(glist):
                        gmap.setdefault(nm, []).append(float(pool_size - rank_idx) / float(pool_size))

            if n_batches_used > 0:
                out: dict[str, list[str]] = {}
                cluster_sizes = {grp: int(vc_all.get(grp, 0)) for grp in n_batches_present}
                cluster_nb = dict(n_batches_present)
                for grp, nb in n_batches_present.items():
                    min_pass = 2 if nb == 2 else math.ceil(nb / 2.0)
                    gmap = per_cl_ranks.get(grp, {})
                    scored: list[tuple[float, str]] = []
                    for nm, scores in gmap.items():
                        if len(scores) < min_pass:
                            continue
                        full_scores = scores + [0.0] * max(0, nb - len(scores))
                        scored.append((float(np.median(full_scores)), nm))
                    scored.sort(key=lambda x: (-x[0], x[1]))
                    out[grp] = [nm for _, nm in scored[: int(pool_size)]]
                return out, cluster_sizes, cluster_nb, f"per_batch_consistent({n_batches_used})"
        else:
            # Unsupervised + batch_key: cluster & rank per batch, match clusters across
            # batches by marker Jaccard overlap, then apply batch-consistency WITHIN
            # each matched cell type (so 1/5 or 2/5 donor-specific types are preserved!).
            per_batch_mk: list[
                tuple[str, dict[str, list[str]], dict[str, int], dict[str, np.ndarray]]
            ] = []
            for bv, sub_b_log, sub_b_graph in batch_graphs:
                sc.tl.leiden(
                    sub_b_graph,
                    resolution=float(resolution),
                    flavor="igraph",
                    n_iterations=2,
                    directed=False,
                    random_state=random_state,
                )
                lbl_b = sub_b_graph.obs["leiden"].astype(str).to_numpy()
                W_b = sub_b_graph.obsp["connectivities"] if contrast in ("nearest", "both") else None
                mk_b, cs_b = _rank_specific_markers_single(sub_b_log, lbl_b, W=W_b, **rank_kw)
                if mk_b:
                    X_base = sub_b_log[:, valid_base].X
                    if sp.issparse(X_base):
                        X_base = X_base.tocsr()
                    cent_b: dict[str, np.ndarray] = {}
                    for cl in mk_b:
                        cmask = lbl_b == cl
                        if sp.issparse(X_base):
                            cent_b[cl] = np.asarray(X_base[cmask].mean(axis=0)).ravel()
                        else:
                            cent_b[cl] = np.asarray(X_base[cmask]).mean(axis=0).ravel()
                    per_batch_mk.append((bv, mk_b, cs_b, cent_b))

            n_b_used = len(per_batch_mk)
            if n_b_used > 0:
                comps = _match_clusters_across_batches(per_batch_mk)
                out_u: dict[str, list[str]] = {}
                sizes_u: dict[str, int] = {}
                nb_u: dict[str, int] = {}
                for comp_idx, comp in enumerate(comps):
                    comp_batches = sorted({bv for bv, _, _, _ in comp})
                    nb = len(comp_batches)
                    min_pass = 1 if nb == 1 else (2 if nb == 2 else math.ceil(nb / 2.0))
                    # Aggregate per-batch best rank score per gene within this matched type
                    # (deduplicated per batch so a split cluster in one batch counts once)
                    gene_batch_scores: dict[str, dict[str, float]] = {}
                    total_cells = 0
                    for bv, _, glist, sz in comp:
                        total_cells += sz
                        for rank_idx, nm in enumerate(glist):
                            sc_v = float(pool_size - rank_idx) / float(pool_size)
                            bmap = gene_batch_scores.setdefault(nm, {})
                            if sc_v > bmap.get(bv, -1.0):
                                bmap[bv] = sc_v
                    scored_u: list[tuple[float, str]] = []
                    for nm, bmap in gene_batch_scores.items():
                        if len(bmap) < min_pass:
                            continue
                        vals = list(bmap.values()) + [0.0] * max(0, nb - len(bmap))
                        scored_u.append((float(np.median(vals)), nm))
                    scored_u.sort(key=lambda x: (-x[0], x[1]))
                    key = (
                        f"{comp[0][0]}:{comp[0][1]}"
                        if len(comp) == 1
                        else f"matched_{comp_idx}({nb}b)"
                    )
                    out_u[key] = [nm for _, nm in scored_u[: int(pool_size)]]
                    sizes_u[key] = total_cells
                    nb_u[key] = nb
                return out_u, sizes_u, nb_u, f"per_batch_matched({n_b_used})"

    # Pooled path (no batch_key, or fallback when batches are too small)
    W_all = pooled_graph.obsp["connectivities"] if pooled_graph is not None else None
    if groupby is not None:
        labels = ad_log.obs[groupby].astype(str).to_numpy()
        tag = f"groupby:{groupby}" if batch_key is None else "pooled_fallback_small_batches"
    else:
        if pooled_graph is None:
            return {}, {}, {}, "too_few_cells"
        sc.tl.leiden(
            pooled_graph,
            resolution=float(resolution),
            flavor="igraph",
            n_iterations=2,
            directed=False,
            random_state=random_state,
        )
        labels = pooled_graph.obs["leiden"].astype(str).to_numpy()
        tag = "internal_leiden" if batch_key is None else "pooled_fallback_small_batches"

    mk, cs = _rank_specific_markers_single(ad_log, labels, W=W_all, **rank_kw)
    nb_default = {c: 0 for c in mk}
    return mk, cs, nb_default, tag


def _select_from_cluster_markers(
    base_genes: list[str],
    cluster_markers: dict[str, list[str]],
    cluster_sizes: dict[str, int],
    *,
    cluster_n_batches: dict[str, int] | None = None,
    method: CoverageMethod = "deficit",
    min_markers_per_cluster: int = 25,
    pool_size: int = 50,
    max_added: int | None = 500,
) -> tuple[list[str], dict[str, Any]]:
    """Apply water-filling ``deficit``, ``strict``, or ``round_robin`` selection.

    Stores per-cluster summary as an HDF5-safe DataFrame (never dict keyed by
    cluster names that may contain ``'/'``).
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
            while cap is None or len(added) < cap:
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
                for c in clusters:
                    if cov_curr[c] < quota and any(g not in selected for g in pools[c]):
                        hit_cap = True
                        break

        elif method == "strict":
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

    nb_map = cluster_n_batches or {}
    summary_rows = [
        {
            "cluster": str(c),
            "n_cells": int(cluster_sizes.get(c, 0)),
            "n_batches_supported": int(nb_map.get(c, 0)),
            "single_batch_only": bool(nb_map.get(c, 0) == 1),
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
            "n_batches_supported",
            "single_batch_only",
            "n_candidates",
            "coverage_before",
            "coverage_after",
            "n_added",
            "deficit_remaining",
        ],
    )
    n_single_batch = int(sum(1 for c in pools if nb_map.get(c, 0) == 1))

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
        "n_single_batch_clusters": n_single_batch,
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


def _finalize_coverage_info(
    info: dict[str, Any],
    *,
    mode_tag: str,
    contrast: ContrastMode,
    min_logfc: float,
    max_padj: float,
    min_in_pct: float,
    min_pct_diff: float,
    max_out_pct: float,
    filter_mito: bool,
    filter_ribo: bool,
    min_cluster_cells: int,
    batch_key: str | None,
    groupby: str | None,
    warn_unmet: bool,
) -> dict[str, Any]:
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
    if batch_key is not None and int(info.get("n_single_batch_clusters") or 0) > 0:
        warnings.warn(
            f"{info['n_single_batch_clusters']} cluster(s) appeared in only 1 batch; "
            "their markers were kept and flagged with single_batch_only=True in "
            "uns['scfair']['coverage']['cluster_summary'] for review (could be a "
            "donor/disease-specific cell type or a batch effect).",
            UserWarning,
            stacklevel=4,
        )
    if (
        warn_unmet
        and info["method"] in ("deficit", "strict")
        and info["n_clusters"] > 0
        and info["n_clusters_deprived_after"] > 0
    ):
        reasons = []
        if int(info["pool_size"]) < int(info["min_markers_per_cluster"]):
            reasons.append(
                f"pool_size={info['pool_size']} < min_markers_per_cluster={info['min_markers_per_cluster']}"
            )
        if info["hit_max_added"]:
            reasons.append(f"hit max_added={info['max_added']}")
        if not reasons:
            reasons.append("fewer markers passed specificity/significance gates")
        warnings.warn(
            f"{info['n_clusters_deprived_after']}/{info['n_clusters']} cluster(s) remained "
            f"below min_markers_per_cluster={info['min_markers_per_cluster']} "
            f"(min_coverage_after={info['min_coverage_after']}; {'; '.join(reasons)}).",
            UserWarning,
            stacklevel=4,
        )
    return info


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
    """Shared coverage augmentation engine (Track A ``deficit`` and Track B)."""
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

    valid_base = [g for g in base_str if g in ad_log.var_names]
    need_graph = groupby is None or contrast in ("nearest", "both") or batch_key is not None
    if need_graph:
        ctx = _build_graph_context(
            ad_log,
            valid_base,
            batch_key=batch_key,
            min_batch_cells=int(min_cluster_cells) * 2,
            random_state=random_state,
        )
    else:
        ctx = {"batch_graphs": [], "pooled_graph": None}

    cluster_markers, cluster_sizes, cluster_nb, mode_tag = _rank_markers_from_context(
        ad_log,
        valid_base,
        ctx,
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

    added, info = _select_from_cluster_markers(
        base_str,
        cluster_markers,
        cluster_sizes,
        cluster_n_batches=cluster_nb,
        method=method,
        min_markers_per_cluster=min_markers_per_cluster,
        pool_size=pool_size,
        max_added=max_added,
    )
    _finalize_coverage_info(
        info,
        mode_tag=mode_tag,
        contrast=contrast,
        min_logfc=min_logfc,
        max_padj=max_padj,
        min_in_pct=min_in_pct,
        min_pct_diff=min_pct_diff,
        max_out_pct=max_out_pct,
        filter_mito=filter_mito,
        filter_ribo=filter_ribo,
        min_cluster_cells=min_cluster_cells,
        batch_key=batch_key,
        groupby=groupby,
        warn_unmet=warn_unmet,
    )
    return base_str + added, info


def _run_auto_dual_track(
    adata: Any,
    base_genes: list[str],
    *,
    counts_layer: str | None = None,
    do_prune: bool = True,
    prune_min_z: float = 2.0,
    prune_max_frac: float = 0.30,
    prune_min_genes: int = 1000,
    coverage_method: CoverageMethod = "deficit",
    coverage_contrast: ContrastMode = "rest",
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
) -> tuple[list[str], dict[str, Any] | None, list[str], dict[str, Any]]:
    """Single-pass automatic dual-track sharing one graph context.

    Calls the exact same ``_prune_from_context`` and ``_rank_markers_from_context``
    as the standalone paths (zero duplicated logic!).
    """
    base_str = [str(g) for g in base_genes]
    obs_cols = [batch_key] if batch_key is not None else []
    ad_log, invalid_reason = _prepare_log_adata(adata, layer=counts_layer, obs_cols=obs_cols)
    if ad_log is None:
        prune_info = (
            {
                "method": "auto_prune",
                "min_z": float(prune_min_z),
                "max_frac": float(prune_max_frac),
                "n_base": len(base_str),
                "n_pruned": 0,
                "n_kept": len(base_str),
                "frac_pruned": 0.0,
                "reason": invalid_reason,
            }
            if do_prune
            else None
        )
        _, cov_info = _select_from_cluster_markers(
            base_str,
            {},
            {},
            method=coverage_method,
            min_markers_per_cluster=int(coverage_quota),
            pool_size=int(coverage_pool),
            max_added=coverage_max_added,
        )
        cov_info["clustering_source"] = invalid_reason or "invalid_input"
        cov_info["reason"] = invalid_reason
        return base_str, prune_info, base_str, cov_info

    valid_base = [g for g in base_str if g in ad_log.var_names]
    ctx = _build_graph_context(
        ad_log,
        valid_base,
        batch_key=batch_key,
        min_batch_cells=max(30, int(min_cluster_cells) * 2),
        random_state=random_state,
    )

    if do_prune:
        kept_pca, prune_info = _prune_from_context(
            ad_log,
            valid_base,
            ctx,
            min_z=float(prune_min_z),
            min_genes=int(prune_min_genes),
            max_frac=float(prune_max_frac),
            method_label="auto_prune",
            random_state=random_state,
        )
    else:
        kept_pca = list(valid_base)
        prune_info = None

    cluster_markers, cluster_sizes, cluster_nb, mode_tag = _rank_markers_from_context(
        ad_log,
        valid_base,
        ctx,
        groupby=None,
        batch_key=batch_key,
        contrast=coverage_contrast,
        pool_size=int(coverage_pool),
        min_logfc=float(min_logfc),
        max_padj=float(max_padj),
        min_in_pct=float(min_in_pct),
        min_pct_diff=float(min_pct_diff),
        max_out_pct=float(max_out_pct),
        filter_mito=bool(filter_mito),
        filter_ribo=bool(filter_ribo),
        min_cluster_cells=int(min_cluster_cells),
        resolution=1.0,
        random_state=random_state,
    )

    cov_added, cov_info = _select_from_cluster_markers(
        kept_pca,
        cluster_markers,
        cluster_sizes,
        cluster_n_batches=cluster_nb,
        method=coverage_method,
        min_markers_per_cluster=int(coverage_quota),
        pool_size=int(coverage_pool),
        max_added=coverage_max_added,
    )
    _finalize_coverage_info(
        cov_info,
        mode_tag=f"{mode_tag}_reused",
        contrast=coverage_contrast,
        min_logfc=float(min_logfc),
        max_padj=float(max_padj),
        min_in_pct=float(min_in_pct),
        min_pct_diff=float(min_pct_diff),
        max_out_pct=float(max_out_pct),
        filter_mito=bool(filter_mito),
        filter_ribo=bool(filter_ribo),
        min_cluster_cells=int(min_cluster_cells),
        batch_key=batch_key,
        groupby=None,
        warn_unmet=False,
    )
    return kept_pca, prune_info, kept_pca + cov_added, cov_info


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

    Targets at least ``min_markers_per_cluster`` specific markers per discovered
    subpopulation using water-filling max-min fairness, detection-rate specificity
    gates, mito/ribo exclusion, and >=50% cross-batch consistency when
    ``batch_key`` is provided. Warns if any cluster cannot reach the target.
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
