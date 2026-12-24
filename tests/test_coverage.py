"""Tests for Track B fair marker coverage and Track A balance_method='deficit'."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import scfair as scf
from scfair.pp import HVGOptions


def _make_clustered_counts(
    n_clusters: int = 4,
    cells_per_cluster: int = 40,
    n_genes: int = 300,
    markers_per_cluster: int = 12,
    seed: int = 0,
    with_batch: bool = False,
) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    n_obs = n_clusters * cells_per_cluster
    lam = np.full((n_obs, n_genes), 0.3, dtype=np.float64)
    labels = []
    for c in range(n_clusters):
        r0 = c * cells_per_cluster
        r1 = r0 + cells_per_cluster
        labels.extend([f"type_{c}"] * cells_per_cluster)
        g0 = c * markers_per_cluster
        g1 = g0 + markers_per_cluster
        lam[r0:r1, g0:g1] = 8.0
    X = rng.poisson(lam).astype(np.float32)
    obs = pd.DataFrame({"cell_type": labels}, index=[f"cell_{i}" for i in range(n_obs)])
    if with_batch:
        obs["batch"] = [f"b{i % 2}" for i in range(n_obs)]
    var = pd.DataFrame(index=[f"gene_{j}" for j in range(n_genes)])
    return ad.AnnData(X=sp.csr_matrix(X), obs=obs, var=var)


def test_select_coverage_genes_superset_and_deficit_stop():
    adata = _make_clustered_counts(n_clusters=4, cells_per_cluster=40, n_genes=300, markers_per_cluster=15)
    # Give a tiny base set that misses most cluster markers
    scf.pp.highly_variable_genes(adata, n_top_genes=25, balance_method="none", diagnose=False)
    base_before = adata.var["highly_variable"].to_numpy().copy()

    scf.pp.select_coverage_genes(
        adata,
        base_key="highly_variable",
        groupby="cell_type",
        method="deficit",
        min_markers_per_cluster=10,
        pool_size=20,
        max_added=100,
    )

    # Track A mask is untouched
    assert np.array_equal(adata.var["highly_variable"].to_numpy(), base_before)
    cov = adata.var["highly_variable_coverage"].to_numpy()
    added = adata.var["highly_variable_coverage_added"].to_numpy()
    # Track B is a strict superset of Track A and disjoint from added
    assert np.all(cov[base_before])
    assert np.array_equal(cov, base_before | added)
    assert not np.any(base_before & added)

    meta = adata.uns["scfair"]["coverage"]
    assert meta["method"] == "deficit"
    assert meta["n_added"] == int(added.sum())
    assert meta["n_added"] > 0
    assert meta["min_coverage_after"] >= meta["min_coverage_before"]
    assert meta["min_coverage_after"] >= 10


def test_select_coverage_genes_unsupervised_and_non_inplace():
    adata = _make_clustered_counts(n_clusters=3, cells_per_cluster=45, n_genes=250, markers_per_cluster=12)
    scf.pp.highly_variable_genes(adata, n_top_genes=30, balance_method="none", diagnose=False)

    df = scf.pp.select_coverage_genes(
        adata,
        groupby=None,
        method="deficit",
        min_markers_per_cluster=8,
        pool_size=20,
        inplace=False,
    )
    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ["highly_variable_coverage", "highly_variable_coverage_added"]
    assert "highly_variable_coverage" not in adata.var.columns
    assert "leiden" not in adata.obs.columns
    assert "X_pca" not in adata.obsm


def test_select_coverage_genes_strict_and_round_robin():
    adata = _make_clustered_counts(n_clusters=3, cells_per_cluster=40, n_genes=250, markers_per_cluster=12)
    scf.pp.highly_variable_genes(adata, n_top_genes=20, balance_method="none", diagnose=False)

    for method in ("strict", "round_robin"):
        df = scf.pp.select_coverage_genes(
            adata,
            groupby="cell_type",
            method=method,
            min_markers_per_cluster=8,
            pool_size=20,
            max_added=30,
            inplace=False,
        )
        assert int(df["highly_variable_coverage_added"].sum()) <= 30
        assert int(df["highly_variable_coverage"].sum()) >= 20


def test_select_coverage_genes_batch_aware():
    adata = _make_clustered_counts(
        n_clusters=3, cells_per_cluster=60, n_genes=250, markers_per_cluster=12, with_batch=True
    )
    scf.pp.highly_variable_genes(
        adata,
        n_top_genes=25,
        balance_method="none",
        options=HVGOptions(batch_key="batch"),
        diagnose=False,
    )
    # With groupby + batch_key
    scf.pp.select_coverage_genes(
        adata,
        groupby="cell_type",
        batch_key="batch",
        min_markers_per_cluster=8,
        pool_size=20,
    )
    assert adata.uns["scfair"]["coverage"]["clustering_source"].startswith("per_batch_median")

    # Unsupervised + batch_key
    scf.pp.select_coverage_genes(
        adata,
        groupby=None,
        batch_key="batch",
        min_markers_per_cluster=8,
        pool_size=20,
        key_added="cov_unsup",
    )
    assert adata.uns["scfair"]["coverage"]["clustering_source"].startswith("per_batch_leiden")
    assert "cov_unsup" in adata.var.columns


def test_balance_method_deficit_and_integrated_coverage_option():
    adata = _make_clustered_counts(n_clusters=4, cells_per_cluster=40, n_genes=300, markers_per_cluster=12)
    scf.pp.highly_variable_genes(
        adata,
        n_top_genes=30,
        balance_method="deficit",
        options=HVGOptions(deficit_quota=10, deficit_pool=20, coverage=True, coverage_quota=12),
        diagnose=True,
    )
    hvg_meta = adata.uns["scfair"]["hvg"]
    assert hvg_meta["balance_method"] == "deficit"
    assert hvg_meta["selection"] == "hvg_base_plus_cluster_deficit"
    assert isinstance(hvg_meta["deficit"], dict)
    assert hvg_meta["n_top_genes_used"] == 30
    assert int(adata.var["highly_variable"].sum()) >= 30
    assert "highly_variable_coverage" in adata.var.columns
    assert np.all(
        adata.var["highly_variable_coverage"].to_numpy()[adata.var["highly_variable"].to_numpy()]
    )


def test_select_coverage_genes_validation_errors():
    adata = _make_clustered_counts(n_clusters=2, cells_per_cluster=30, n_genes=100, markers_per_cluster=8)
    with pytest.raises(ValueError, match="base_key"):
        scf.pp.select_coverage_genes(adata)

    scf.pp.highly_variable_genes(adata, n_top_genes=20, balance_method="none", diagnose=False)
    with pytest.raises(ValueError, match="Unknown method"):
        scf.pp.select_coverage_genes(adata, method="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="groupby"):
        scf.pp.select_coverage_genes(adata, groupby="missing_col")
    with pytest.raises(ValueError, match="batch_key"):
        scf.pp.select_coverage_genes(adata, batch_key="missing_batch")
