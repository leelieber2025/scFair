"""Tests for Track B fair marker coverage, Track A deficit/prune, and regression fixes."""

from __future__ import annotations

import warnings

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
    cluster_names: list[str] | None = None,
) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    n_obs = n_clusters * cells_per_cluster
    # Sparse low background (~10% detection outside cluster) so markers pass max_out_pct <= 0.50
    lam = np.full((n_obs, n_genes), 0.1, dtype=np.float64)
    labels = []
    names = cluster_names or [f"type_{c}" for c in range(n_clusters)]
    for c in range(n_clusters):
        r0 = c * cells_per_cluster
        r1 = r0 + cells_per_cluster
        labels.extend([names[c]] * cells_per_cluster)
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

    assert np.array_equal(adata.var["highly_variable"].to_numpy(), base_before)
    cov = adata.var["highly_variable_coverage"].to_numpy()
    added = adata.var["highly_variable_coverage_added"].to_numpy()
    assert np.all(cov[base_before])
    assert np.array_equal(cov, base_before | added)
    assert not np.any(base_before & added)

    meta = adata.uns["scfair"]["coverage"]
    assert meta["method"] == "deficit"
    assert meta["n_added"] == int(added.sum())
    assert meta["n_added"] > 0
    assert meta["min_coverage_after"] >= 10
    assert isinstance(meta["cluster_summary"], pd.DataFrame)
    assert "cluster" in meta["cluster_summary"].columns


def test_mito_ribo_and_ubiquitous_housekeeping_blocked():
    """Rps/Rpl/mt- and ubiquitous genes (>50% out_pct like Malat1/Ubb) must be excluded."""
    rng = np.random.default_rng(42)
    adata = _make_clustered_counts(n_clusters=3, cells_per_cluster=50, n_genes=250, markers_per_cluster=12)
    X = adata.X.toarray()
    var_names = list(adata.var_names)

    # Inject 5 ribo, 3 mito, and 2 ubiquitous housekeeping genes (expressed in ~95% of all cells,
    # slightly higher in cluster 0 so logFC > 0.5)
    bad_names = ["Rps12", "Rpl13", "Rps27a", "RPLP0", "RPS4Y1", "mt-Co1", "MT-ND1", "mt-Cytb", "Malat1", "Ubb"]
    for idx, nm in enumerate(bad_names):
        col = 200 + idx
        var_names[col] = nm
        X[:, col] = rng.poisson(5.0, size=adata.n_obs)
        X[:50, col] = rng.poisson(15.0, size=50)
    adata.X = sp.csr_matrix(X)
    adata.var_names = pd.Index(var_names)

    scf.pp.highly_variable_genes(
        adata,
        n_top_genes=20,
        balance_method="none",
        options=HVGOptions(filter_mito=True, filter_ribo=True, coverage=True, coverage_quota=10),
        diagnose=False,
    )
    added_genes = set(adata.var_names[adata.var["highly_variable_coverage_added"]])
    assert added_genes.isdisjoint(set(bad_names))


def test_batch_key_blocks_single_donor_genes():
    """5 donors, 20 genes high ONLY in donor 0: batch_key must reject donor-specific genes."""
    rng = np.random.default_rng(7)
    n_donors = 5
    n_clusters = 3
    cells_per = 30  # per donor per cluster => 450 cells
    n_obs = n_donors * n_clusters * cells_per
    n_genes = 300
    lam = np.full((n_obs, n_genes), 0.1, dtype=np.float64)
    labels = []
    donors = []
    row = 0
    for d in range(n_donors):
        for c in range(n_clusters):
            r0, r1 = row, row + cells_per
            labels.extend([f"cl_{c}"] * cells_per)
            donors.extend([f"donor_{d}"] * cells_per)
            # True markers for cluster c across ALL donors (genes 0..35)
            lam[r0:r1, c * 12 : (c + 1) * 12] = 7.0
            # Donor-0-only fake markers for cluster 0 (genes 100..119)
            if d == 0 and c == 0:
                lam[r0:r1, 100:120] = 25.0
            row = r1
    X = rng.poisson(lam).astype(np.float32)
    adata = ad.AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame({"cell_type": labels, "donor": donors}, index=[f"c{i}" for i in range(n_obs)]),
        var=pd.DataFrame(index=[f"g{j}" for j in range(n_genes)]),
    )
    # Give a minimal base mask of unrelated genes so all markers are candidates
    adata.var["highly_variable"] = False
    adata.var.iloc[250:280, adata.var.columns.get_loc("highly_variable")] = True

    scf.pp.select_coverage_genes(
        adata,
        groupby="cell_type",
        batch_key="donor",
        method="deficit",
        min_markers_per_cluster=10,
        pool_size=20,
    )
    added = set(adata.var_names[adata.var["highly_variable_coverage_added"]])
    donor_only = {f"g{j}" for j in range(100, 120)}
    true_cl0 = {f"g{j}" for j in range(0, 12)}
    assert len(added & donor_only) == 0
    assert len(added & true_cl0) >= 8


def test_slash_in_cluster_name_h5ad_safe(tmp_path):
    """Cluster names containing '/' (e.g. 'MZ/Marco-high macrophages') must write_h5ad cleanly."""
    names = ["MZ/Marco-high macrophages", "T/NK cells", "B/Plasma cells"]
    adata = _make_clustered_counts(
        n_clusters=3, cells_per_cluster=40, n_genes=200, markers_per_cluster=12, cluster_names=names
    )
    scf.pp.highly_variable_genes(adata, n_top_genes=20, balance_method="none", diagnose=False)
    scf.pp.select_coverage_genes(adata, groupby="cell_type", min_markers_per_cluster=8, pool_size=15)

    # Ensure no dict in uns["scfair"]["coverage"] has '/' in keys
    cov_uns = adata.uns["scfair"]["coverage"]
    assert isinstance(cov_uns["cluster_summary"], pd.DataFrame)
    assert "MZ/Marco-high macrophages" in set(cov_uns["cluster_summary"]["cluster"])
    for k, v in cov_uns.items():
        if isinstance(v, dict):
            assert not any("/" in str(dk) for dk in v)

    # Verify h5ad write succeeds (enable nullable strings if pandas 3 + anndata 0.12)
    ad.settings.allow_write_nullable_strings = True
    out = tmp_path / "slash_test.h5ad"
    adata.write_h5ad(out)
    assert out.exists()


def test_water_filling_fairness_under_cap():
    """8 clusters, quota=25, max_added=80: water-filling must distribute ~10/cluster evenly."""
    adata = _make_clustered_counts(
        n_clusters=8, cells_per_cluster=30, n_genes=400, markers_per_cluster=25
    )
    # Base mask has 0 of the 200 true markers (only background genes 350..380)
    adata.var["highly_variable"] = False
    adata.var.iloc[350:380, adata.var.columns.get_loc("highly_variable")] = True

    with pytest.warns(UserWarning, match="remained below min_markers_per_cluster"):
        scf.pp.select_coverage_genes(
            adata,
            groupby="cell_type",
            method="deficit",
            min_markers_per_cluster=25,
            pool_size=30,
            max_added=80,
        )

    summary = adata.uns["scfair"]["coverage"]["cluster_summary"]
    cov_after = summary["coverage_after"].to_numpy()
    assert int(adata.var["highly_variable_coverage_added"].sum()) == 80
    assert cov_after.min() >= 9
    assert cov_after.max() - cov_after.min() <= 1


def test_subset_true_with_coverage_warns():
    adata = _make_clustered_counts(n_clusters=3, cells_per_cluster=40, n_genes=250, markers_per_cluster=12)
    with pytest.warns(UserWarning, match="subset=True subsets adata to 'highly_variable'"):
        scf.pp.highly_variable_genes(
            adata,
            n_top_genes=20,
            balance_method="none",
            subset=True,
            options=HVGOptions(coverage=True, coverage_quota=10),
            diagnose=False,
        )


def test_scaled_input_warns_clearly():
    adata = _make_clustered_counts(n_clusters=3, cells_per_cluster=30, n_genes=150, markers_per_cluster=10)
    scf.pp.highly_variable_genes(adata, n_top_genes=20, balance_method="none", diagnose=False)
    # Replace .X with centered/scaled negative values and remove any counts layer
    X = adata.X.toarray().astype(np.float32)
    X_scaled = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-6)
    adata.X = X_scaled
    adata.layers.clear()

    with pytest.warns(UserWarning, match="negative values"):
        scf.pp.select_coverage_genes(adata, groupby="cell_type", min_markers_per_cluster=8)
    assert int(adata.var["highly_variable_coverage_added"].sum()) == 0
    assert adata.uns["scfair"]["coverage"]["reason"] == "scaled_input_unsupported"


def test_contrast_nearest_and_both():
    adata = _make_clustered_counts(n_clusters=4, cells_per_cluster=40, n_genes=250, markers_per_cluster=12)
    scf.pp.highly_variable_genes(adata, n_top_genes=25, balance_method="none", diagnose=False)
    for contrast in ("nearest", "both"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            df = scf.pp.select_coverage_genes(
                adata,
                groupby=None,
                contrast=contrast,
                min_markers_per_cluster=8,
                pool_size=20,
                inplace=False,
            )
        assert isinstance(df, pd.DataFrame)
        assert int(df["highly_variable_coverage"].sum()) >= 25


def test_balance_method_prune_drops_noise_preserves_markers():
    """balance_method='prune' should drop unstructured noise HVGs while keeping cluster markers."""
    adata = _make_clustered_counts(n_clusters=4, cells_per_cluster=50, n_genes=300, markers_per_cluster=12)
    ad_base = adata.copy()
    scf.pp.highly_variable_genes(ad_base, n_top_genes=120, balance_method="none", diagnose=False)
    base_selected = set(ad_base.var_names[ad_base.var["highly_variable"]])

    scf.pp.highly_variable_genes(
        adata,
        n_top_genes=120,
        balance_method="prune",
        options=HVGOptions(prune_min_z=3.0, prune_min_genes=20),
        diagnose=True,
    )
    hvg_meta = adata.uns["scfair"]["hvg"]
    assert hvg_meta["balance_method"] == "prune"
    assert isinstance(hvg_meta["prune"], dict)
    assert hvg_meta["prune"]["n_pruned"] > 0
    selected = set(adata.var_names[adata.var["highly_variable"]])
    true_markers = {f"gene_{j}" for j in range(48)}
    # Every true marker present in the base top-120 must survive noise pruning
    assert (base_selected & true_markers).issubset(selected)
    assert len(selected) < len(base_selected)


def test_default_auto_dual_track_one_liner():
    """Zero-config scf.pp.highly_variable_genes(adata) runs single-pass auto dual-track."""
    adata = _make_clustered_counts(
        n_clusters=4, cells_per_cluster=45, n_genes=300, markers_per_cluster=12, with_batch=True
    )
    scf.pp.highly_variable_genes(adata, diagnose=True)
    hvg_meta = adata.uns["scfair"]["hvg"]
    assert hvg_meta["balance_method"] == "auto"
    assert hvg_meta["selection"] == "hvg_auto_dual_track"
    assert "PCA set:" in str(hvg_meta["auto_message"])
    assert "highly_variable" in adata.var.columns
    assert "highly_variable_coverage" in adata.var.columns
    assert "highly_variable_coverage_added" in adata.var.columns
    hv = adata.var["highly_variable"].to_numpy()
    cov = adata.var["highly_variable_coverage"].to_numpy()
    assert np.all(cov[hv])
    assert isinstance(adata.uns["scfair"]["coverage"]["cluster_summary"], pd.DataFrame)
    # Conservative 30% prune cap holds
    pinfo = hvg_meta["prune"]
    assert pinfo["frac_pruned"] <= 0.30 + 1e-9

    # Non-inplace also returns both Track A and Track B columns
    adata2 = _make_clustered_counts(n_clusters=3, cells_per_cluster=40, n_genes=250, markers_per_cluster=10)
    df = scf.pp.highly_variable_genes(adata2, n_top_genes=80, inplace=False, diagnose=False)
    assert isinstance(df, pd.DataFrame)
    assert "highly_variable" in df.columns
    assert "highly_variable_coverage" in df.columns
    assert "highly_variable_coverage_added" in df.columns

