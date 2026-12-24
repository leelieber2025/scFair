"""Fair marker-coverage augmentation (Track B) and deficit-quota helper (Track A).

Implements max-min subpopulation marker coverage ("per-cluster minimum quota"):
given a base HVG set (Track A, ``adata.var["highly_variable"]``), check how many
specific markers each discovered cluster already has in the base set, and top up
only deprived clusters until every cluster reaches ``min_markers_per_cluster``
(or ``max_added`` is hit).

Separating the PCA/geometry mask (``highly_variable``) from the fair marker
coverage mask (``highly_variable_coverage``) lets downstream clustering keep a
clean variance spectrum while gene-panel design, subsetting, reference mapping,
and generative models retain markers for every subpopulation.
"""

from __future__ import annotations

import logging
import warnings
from typing import Any, Literal

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc

from .._utils import UNS_KEY, _is_integer_counts_like

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())

CoverageMethod = Literal["deficit", "strict", "round_robin"]
_COVERAGE_METHODS = frozenset({"deficit", "strict", "round_robin"})


def _prepare_log_adata(
    adata: Any,
    *,
    layer: str | None = None,
    obs_cols: list[str] | None = None,
) -> ad.AnnData:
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
    return tmp


def _cluster_from_base(
    ad_log: ad.AnnData,
    base_genes: list[str],
    *,
    resolution: float = 1.0,
    random_state: int = 0,
) -> np.ndarray | None:
    """Run lightweight PCA + kNN + Leiden on ``base_genes``."""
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
    sc.tl.leiden(
        sub,
        resolution=float(resolution),
        flavor="igraph",
        n_iterations=2,
        directed=False,
        random_state=random_state,
    )
    return sub.obs["leiden"].astype(str).to_numpy()


def _rank_specific_markers_single(
    ad_log: ad.AnnData,
    labels: np.ndarray,
    *,
    pool_size: int = 50,
    min_logfc: float = 0.5,
    max_padj: float = 0.05,
    min_cluster_cells: int = 10,
) -> dict[str, list[str]]:
    """1-vs-rest Wilcoxon specific markers per cluster (up-regulated + significant)."""
    s = pd.Series(labels, index=ad_log.obs_names).astype(str)
    vc = s.value_counts()
    valid = vc[vc >= int(min_cluster_cells)].index.tolist()
    if len(valid) < 2:
        return {}
    mask = s.isin(valid).to_numpy()
    tmp = ad_log[mask].copy()
    tmp.obs["_scfair_grp"] = pd.Categorical(s.to_numpy()[mask], categories=valid)
    n_fetch = min(max(int(pool_size) * 3, 150), int(tmp.n_vars))
    sc.tl.rank_genes_groups(
        tmp,
        groupby="_scfair_grp",
        method="wilcoxon",
        n_genes=n_fetch,
        use_raw=False,
    )
    rg = tmp.uns["rank_genes_groups"]
    out: dict[str, list[str]] = {}
    for grp in valid:
        names = [str(x) for x in rg["names"][grp]]
        lfcs = rg["logfoldchanges"][grp]
        padjs = rg["pvals_adj"][grp]
        kept = [
            nm
            for nm, lfc, p in zip(names, lfcs, padjs)
            if np.isfinite(lfc)
            and float(lfc) > float(min_logfc)
            and np.isfinite(p)
            and float(p) < float(max_padj)
        ]
        out[str(grp)] = kept[: int(pool_size)]
    return out


def _rank_specific_markers_batched(
    ad_log: ad.AnnData,
    base_genes: list[str],
    *,
    groupby: str | None,
    batch_key: str,
    pool_size: int = 50,
    min_logfc: float = 0.5,
    max_padj: float = 0.05,
    min_cluster_cells: int = 10,
    resolution: float = 1.0,
    random_state: int = 0,
) -> tuple[dict[str, list[str]], str]:
    """Batch-aware specific marker ranking to avoid selecting donor/batch genes."""
    batches = ad_log.obs[batch_key].astype(str).to_numpy()
    uniq_b = pd.unique(batches)

    if groupby is not None:
        # User supplied integrated cluster labels: score each cluster within each
        # batch and aggregate by median score across batches.
        labels_all = ad_log.obs[groupby].astype(str).to_numpy()
        # cluster -> gene -> list of (score, lfc, padj)
        per_cl_stats: dict[str, dict[str, list[tuple[float, float, float]]]] = {}
        n_batches_used = 0
        for bv in uniq_b:
            bmask = batches == bv
            if int(bmask.sum()) < int(min_cluster_cells) * 2:
                continue
            sub_b = ad_log[bmask].copy()
            s = pd.Series(labels_all[bmask], index=sub_b.obs_names).astype(str)
            vc = s.value_counts()
            valid = vc[vc >= int(min_cluster_cells)].index.tolist()
            if len(valid) < 2:
                continue
            n_batches_used += 1
            vmask = s.isin(valid).to_numpy()
            sub_b = sub_b[vmask].copy()
            sub_b.obs["_scfair_grp"] = pd.Categorical(s.to_numpy()[vmask], categories=valid)
            n_fetch = min(max(int(pool_size) * 3, 150), int(sub_b.n_vars))
            sc.tl.rank_genes_groups(
                sub_b,
                groupby="_scfair_grp",
                method="wilcoxon",
                n_genes=n_fetch,
                use_raw=False,
            )
            rg = sub_b.uns["rank_genes_groups"]
            for grp in valid:
                cl_dict = per_cl_stats.setdefault(str(grp), {})
                for nm, sc_val, lfc, p in zip(
                    rg["names"][grp],
                    rg["scores"][grp],
                    rg["logfoldchanges"][grp],
                    rg["pvals_adj"][grp],
                ):
                    if np.isfinite(sc_val) and np.isfinite(lfc) and np.isfinite(p):
                        cl_dict.setdefault(str(nm), []).append(
                            (float(sc_val), float(lfc), float(p))
                        )
        if n_batches_used == 0:
            return (
                _rank_specific_markers_single(
                    ad_log,
                    labels_all,
                    pool_size=pool_size,
                    min_logfc=min_logfc,
                    max_padj=max_padj,
                    min_cluster_cells=min_cluster_cells,
                ),
                "pooled_fallback_small_batches",
            )
        out: dict[str, list[str]] = {}
        for grp, gmap in per_cl_stats.items():
            scored: list[tuple[float, str]] = []
            for nm, vals in gmap.items():
                med_sc = float(np.median([v[0] for v in vals]))
                med_lfc = float(np.median([v[1] for v in vals]))
                med_p = float(np.median([v[2] for v in vals]))
                if med_lfc > float(min_logfc) and med_p < float(max_padj):
                    scored.append((med_sc, nm))
            scored.sort(key=lambda x: -x[0])
            out[grp] = [nm for _, nm in scored[: int(pool_size)]]
        return out, f"per_batch_median({n_batches_used})"

    # Unsupervised + batch_key: cluster and rank within each batch independently
    # so batch-specific genes never look like cluster markers.
    out_unsupervised: dict[str, list[str]] = {}
    n_batches_used = 0
    for bv in uniq_b:
        bmask = batches == bv
        if int(bmask.sum()) < int(min_cluster_cells) * 2:
            continue
        sub_b = ad_log[bmask].copy()
        lbl_b = _cluster_from_base(
            sub_b, base_genes, resolution=resolution, random_state=random_state
        )
        if lbl_b is None:
            continue
        mk_b = _rank_specific_markers_single(
            sub_b,
            lbl_b,
            pool_size=pool_size,
            min_logfc=min_logfc,
            max_padj=max_padj,
            min_cluster_cells=min_cluster_cells,
        )
        if mk_b:
            n_batches_used += 1
            for cl, genes in mk_b.items():
                out_unsupervised[f"{bv}:{cl}"] = genes
    if n_batches_used == 0:
        lbl = _cluster_from_base(
            ad_log, base_genes, resolution=resolution, random_state=random_state
        )
        if lbl is None:
            return {}, "too_few_cells"
        return (
            _rank_specific_markers_single(
                ad_log,
                lbl,
                pool_size=pool_size,
                min_logfc=min_logfc,
                max_padj=max_padj,
                min_cluster_cells=min_cluster_cells,
            ),
            "pooled_fallback_small_batches",
        )
    return out_unsupervised, f"per_batch_leiden({n_batches_used})"


def _select_from_cluster_markers(
    base_genes: list[str],
    cluster_markers: dict[str, list[str]],
    *,
    method: CoverageMethod = "deficit",
    min_markers_per_cluster: int = 25,
    pool_size: int = 50,
    max_added: int | None = 500,
) -> tuple[list[str], dict[str, Any]]:
    """Apply ``deficit``, ``strict``, or ``round_robin`` quota selection."""
    selected = set(base_genes)
    added: list[str] = []
    cap = int(max_added) if max_added is not None else None
    quota = int(min_markers_per_cluster)
    pool_m = int(pool_size)

    cov_before: dict[str, int] = {
        c: int(sum(g in selected for g in mlist[:pool_m]))
        for c, mlist in cluster_markers.items()
    }

    if not cluster_markers or (cap is not None and cap <= 0):
        cov_after = dict(cov_before)
    elif method == "deficit":
        # Most deprived clusters first so shared markers credit everyone cleanly.
        clusters = sorted(cluster_markers.keys(), key=lambda c: (cov_before[c], c))
        for c in clusters:
            if cap is not None and len(added) >= cap:
                break
            pool = cluster_markers[c][:pool_m]
            have = sum(g in selected for g in pool)
            need = quota - have
            if need <= 0:
                continue
            for g in pool:
                if need <= 0 or (cap is not None and len(added) >= cap):
                    break
                if g not in selected:
                    selected.add(g)
                    added.append(g)
                    need -= 1
    elif method == "strict":
        clusters = sorted(cluster_markers.keys(), key=lambda c: (cov_before[c], c))
        for c in clusters:
            if cap is not None and len(added) >= cap:
                break
            for g in cluster_markers[c][:quota]:
                if cap is not None and len(added) >= cap:
                    break
                if g not in selected:
                    selected.add(g)
                    added.append(g)
    elif method == "round_robin":
        budget = 200 if cap is None else cap
        clusters = sorted(cluster_markers.keys(), key=lambda c: (cov_before[c], c))
        ptrs = {c: 0 for c in clusters}
        while len(added) < budget:
            progressed = False
            for c in clusters:
                if len(added) >= budget:
                    break
                mlist = cluster_markers[c][:pool_m]
                while ptrs[c] < len(mlist) and mlist[ptrs[c]] in selected:
                    ptrs[c] += 1
                if ptrs[c] < len(mlist):
                    g = mlist[ptrs[c]]
                    ptrs[c] += 1
                    selected.add(g)
                    added.append(g)
                    progressed = True
            if not progressed:
                break
    else:
        raise ValueError(
            f"Unknown coverage method={method!r}. Use 'deficit', 'strict', or 'round_robin'."
        )

    cov_after = {
        c: int(sum(g in selected for g in mlist[:pool_m]))
        for c, mlist in cluster_markers.items()
    }
    n_deprived_before = int(sum(v < quota for v in cov_before.values()))
    n_deprived_after = int(sum(v < quota for v in cov_after.values()))
    info: dict[str, Any] = {
        "method": str(method),
        "min_markers_per_cluster": quota,
        "pool_size": pool_m,
        "max_added": cap,
        "n_base": len(base_genes),
        "n_added": len(added),
        "n_total": len(base_genes) + len(added),
        "n_clusters": len(cluster_markers),
        "n_clusters_deprived_before": n_deprived_before,
        "n_clusters_deprived_after": n_deprived_after,
        "min_coverage_before": min(cov_before.values()) if cov_before else None,
        "min_coverage_after": min(cov_after.values()) if cov_after else None,
        "median_coverage_before": (
            float(np.median(list(cov_before.values()))) if cov_before else None
        ),
        "median_coverage_after": (
            float(np.median(list(cov_after.values()))) if cov_after else None
        ),
        "coverage_before": cov_before,
        "coverage_after": cov_after,
        "added_genes": added,
    }
    return added, info


def _augment_deficit_genes(
    adata: Any,
    base_genes: list[str],
    *,
    counts_layer: str | None = None,
    method: CoverageMethod = "deficit",
    min_markers_per_cluster: int = 25,
    pool_size: int = 50,
    min_logfc: float = 0.5,
    max_padj: float = 0.05,
    min_cluster_cells: int = 10,
    max_added: int | None = 500,
    groupby: str | None = None,
    batch_key: str | None = None,
    resolution: float = 1.0,
    random_state: int = 0,
) -> tuple[list[str], dict[str, Any]]:
    """Internal helper shared by Track A (``balance_method='deficit'``) and Track B."""
    obs_cols = [c for c in (groupby, batch_key) if c is not None]
    ad_log = _prepare_log_adata(adata, layer=counts_layer, obs_cols=obs_cols)
    base_str = [str(g) for g in base_genes]

    if batch_key is not None:
        cluster_markers, mode_tag = _rank_specific_markers_batched(
            ad_log,
            base_str,
            groupby=groupby,
            batch_key=batch_key,
            pool_size=pool_size,
            min_logfc=min_logfc,
            max_padj=max_padj,
            min_cluster_cells=min_cluster_cells,
            resolution=resolution,
            random_state=random_state,
        )
    else:
        if groupby is not None:
            labels = ad_log.obs[groupby].astype(str).to_numpy()
            mode_tag = f"groupby:{groupby}"
        else:
            labels = _cluster_from_base(
                ad_log, base_str, resolution=resolution, random_state=random_state
            )
            mode_tag = "internal_leiden"
        if labels is None:
            cluster_markers = {}
            mode_tag = "too_few_cells"
        else:
            cluster_markers = _rank_specific_markers_single(
                ad_log,
                labels,
                pool_size=pool_size,
                min_logfc=min_logfc,
                max_padj=max_padj,
                min_cluster_cells=min_cluster_cells,
            )

    added, info = _select_from_cluster_markers(
        base_str,
        cluster_markers,
        method=method,
        min_markers_per_cluster=min_markers_per_cluster,
        pool_size=pool_size,
        max_added=max_added,
    )
    info["clustering_source"] = mode_tag
    info["min_logfc"] = float(min_logfc)
    info["max_padj"] = float(max_padj)
    info["min_cluster_cells"] = int(min_cluster_cells)
    info["batch_key"] = batch_key
    info["groupby"] = groupby
    return base_str + added, info


def select_coverage_genes(
    adata: Any,
    *,
    base_key: str = "highly_variable",
    groupby: str | None = None,
    method: CoverageMethod = "deficit",
    min_markers_per_cluster: int = 35,
    pool_size: int = 50,
    max_added: int | None = 500,
    min_logfc: float = 0.5,
    max_padj: float = 0.05,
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
    (``adata.var[key_added]``) guaranteeing that every discovered subpopulation
    retains at least ``min_markers_per_cluster`` specific markers. Use this mask
    when subsetting genes for reference mapping, cell-type annotation, deep
    generative models (e.g. scVI), or targeted/spatial gene panels.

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
        - ``"deficit"`` (default): count how many of each cluster's top
          ``pool_size`` specific markers are already in ``base_key``; add 0 for
          already-covered clusters and top up only deprived clusters until each
          reaches ``min_markers_per_cluster``.
        - ``"strict"``: ensure every cluster's top ``min_markers_per_cluster``
          specific markers are all included.
        - ``"round_robin"``: cycle across clusters adding 1 missing specific
          marker per cluster per round up to ``max_added`` (default 200 if None).
    min_markers_per_cluster
        Minimum number of specific markers guaranteed per cluster (``deficit`` /
        ``strict``).
    pool_size
        Number of top specific markers inspected per cluster.
    max_added
        Optional cap on total added genes (``None`` for uncapped).
    min_logfc, max_padj
        Specificity and significance gates on 1-vs-rest Wilcoxon markers
        (prevents housekeeping, ribosomal, and noise-cluster pollution).
    min_cluster_cells
        Ignore clusters with fewer than this many cells.
    resolution
        Leiden resolution used only when ``groupby is None``.
    batch_key
        Optional ``adata.obs`` batch column. When set, markers are scored within
        each batch to avoid selecting batch-specific genes.
    key_added
        Output boolean column name in ``adata.var``. Also writes
        ``f"{key_added}_added"`` (newly added genes only) and records a fairness
        audit in ``adata.uns["scfair"]["coverage"]``.
    layer
        Optional layer with raw counts or log-normalized expression.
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
        min_markers_per_cluster=int(min_markers_per_cluster),
        pool_size=int(pool_size),
        min_logfc=float(min_logfc),
        max_padj=float(max_padj),
        min_cluster_cells=int(min_cluster_cells),
        max_added=max_added,
        groupby=groupby,
        batch_key=batch_key,
        resolution=float(resolution),
        random_state=int(random_state),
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
