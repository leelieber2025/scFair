"""Tests for Track B fair marker coverage, Track A deficit/prune/auto, and all regression fixes."""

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


def _make_five_donor_data(seed: int = 7) -> ad.AnnData:
    """5 donors × 3 clusters; genes 0..35 are true multi-donor markers,
    genes 100..119 are donor-0-only spikes."""
    rng = np.random.default_rng(seed)
    n_donors, n_clusters, cells_per, n_genes = 5, 3, 30, 300
    n_obs = n_donors * n_clusters * cells_per
    lam = np.full((n_obs, n_genes), 0.1, dtype=np.float64)
    labels, donors = [], []
    row = 0
    for d in range(n_donors):
        for c in range(n_clusters):
            r0, r1 = row, row + cells_per
            labels.extend([f"cl_{c}"] * cells_per)
            donors.extend([f"donor_{d}"] * cells_per)
            lam[r0:r1, c * 12 : (c + 1) * 12] = 7.0
            if d == 0 and c == 0:
                lam[r0:r1, 100:120] = 25.0
            row = r1
    X = rng.poisson(lam).astype(np.float32)
    return ad.AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame({"cell_type": labels, "donor": donors}, index=[f"c{i}" for i in range(n_obs)]),
        var=pd.DataFrame(index=[f"g{j}" for j in range(n_genes)]),
    )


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
    assert meta["n_added"] == int(added.sum()) > 0
    assert meta["min_coverage_after"] >= 10
    assert isinstance(meta["cluster_summary"], pd.DataFrame)


def test_select_coverage_genes_unsupervised_and_non_inplace():
    adata = _make_clustered_counts(n_clusters=3, cells_per_cluster=45, n_genes=250, markers_per_cluster=12)
    scf.pp.highly_variable_genes(adata, n_top_genes=30, balance_method="none", diagnose=False)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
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
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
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


def test_select_coverage_genes_batch_aware_supervised_and_unsupervised():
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
    # Supervised + batch_key + contrast='both'
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scf.pp.select_coverage_genes(
            adata,
            groupby="cell_type",
            batch_key="batch",
            contrast="both",
            min_markers_per_cluster=8,
            pool_size=20,
        )
    assert adata.uns["scfair"]["coverage"]["clustering_source"].startswith("per_batch_consistent")
    assert adata.uns["scfair"]["coverage"]["contrast"] == "both"

    # Unsupervised + batch_key
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scf.pp.select_coverage_genes(
            adata,
            groupby=None,
            batch_key="batch",
            min_markers_per_cluster=8,
            pool_size=20,
            key_added="cov_unsup",
        )
    assert adata.uns["scfair"]["coverage"]["clustering_source"].startswith("per_batch_matched")
    assert "cov_unsup" in adata.var.columns


def test_balance_method_deficit_and_integrated_coverage_option():
    adata = _make_clustered_counts(n_clusters=4, cells_per_cluster=40, n_genes=300, markers_per_cluster=12)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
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
    with pytest.raises(ValueError, match="Unknown contrast"):
        scf.pp.select_coverage_genes(adata, contrast="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="groupby"):
        scf.pp.select_coverage_genes(adata, groupby="missing_col")
    with pytest.raises(ValueError, match="batch_key"):
        scf.pp.select_coverage_genes(adata, batch_key="missing_batch")


def test_mito_ribo_and_ubiquitous_housekeeping_blocked():
    rng = np.random.default_rng(42)
    adata = _make_clustered_counts(n_clusters=3, cells_per_cluster=50, n_genes=250, markers_per_cluster=12)
    X = adata.X.toarray()
    var_names = list(adata.var_names)

    bad_names = ["Rps12", "Rpl13", "Rps27a", "RPLP0", "RPS4Y1", "mt-Co1", "MT-ND1", "mt-Cytb", "Malat1", "Ubb"]
    for idx, nm in enumerate(bad_names):
        col = 200 + idx
        var_names[col] = nm
        X[:, col] = rng.poisson(5.0, size=adata.n_obs)
        X[:50, col] = rng.poisson(15.0, size=50)
    adata.X = sp.csr_matrix(X)
    adata.var_names = pd.Index(var_names)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scf.pp.highly_variable_genes(
            adata,
            n_top_genes=20,
            balance_method="none",
            options=HVGOptions(filter_mito=True, filter_ribo=True, coverage=True, coverage_quota=10),
            diagnose=False,
        )
    added_genes = set(adata.var_names[adata.var["highly_variable_coverage_added"]])
    assert added_genes.isdisjoint(set(bad_names))


def test_batch_key_blocks_single_donor_genes_supervised_and_unsupervised():
    """5 donors, 20 donor-0-only genes: BOTH supervised and unsupervised batch_key reject them."""
    donor_only = {f"g{j}" for j in range(100, 120)}
    true_cl0 = {f"g{j}" for j in range(0, 12)}

    # 1. Supervised groupby + batch_key
    adata = _make_five_donor_data(seed=7)
    adata.var["highly_variable"] = False
    adata.var.iloc[250:280, adata.var.columns.get_loc("highly_variable")] = True
    scf.pp.select_coverage_genes(
        adata, groupby="cell_type", batch_key="donor", method="deficit", min_markers_per_cluster=10, pool_size=20
    )
    added = set(adata.var_names[adata.var["highly_variable_coverage_added"]])
    assert len(added & donor_only) == 0
    assert len(added & true_cl0) >= 8

    # 2. Unsupervised (default auto dual-track) + batch_key across 3 seeds
    for seed in (0, 1, 2):
        ad_u = _make_five_donor_data(seed=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            scf.pp.highly_variable_genes(
                ad_u,
                n_top_genes=40,
                balance_method="auto",
                options=HVGOptions(batch_key="donor", coverage_quota=10, deficit_pool=20),
                diagnose=False,
            )
        added_u = set(ad_u.uns["scfair"]["coverage"]["added_genes"])
        assert len(added_u & donor_only) == 0


def test_slash_in_cluster_name_h5ad_safe(tmp_path):
    names = ["MZ/Marco-high macrophages", "T/NK cells", "B/Plasma cells"]
    adata = _make_clustered_counts(
        n_clusters=3, cells_per_cluster=40, n_genes=200, markers_per_cluster=12, cluster_names=names
    )
    scf.pp.highly_variable_genes(adata, n_top_genes=20, balance_method="none", diagnose=False)
    scf.pp.select_coverage_genes(adata, groupby="cell_type", min_markers_per_cluster=8, pool_size=15)

    cov_uns = adata.uns["scfair"]["coverage"]
    assert isinstance(cov_uns["cluster_summary"], pd.DataFrame)
    assert "MZ/Marco-high macrophages" in set(cov_uns["cluster_summary"]["cluster"])
    for _, v in cov_uns.items():
        if isinstance(v, dict):
            assert not any("/" in str(dk) for dk in v)

    if hasattr(ad, "settings") and hasattr(ad.settings, "allow_write_nullable_strings"):
        ad.settings.allow_write_nullable_strings = True
    out = tmp_path / "slash_test.h5ad"
    adata.write_h5ad(out)
    assert out.exists()


def test_water_filling_fairness_under_cap():
    adata = _make_clustered_counts(n_clusters=8, cells_per_cluster=30, n_genes=400, markers_per_cluster=25)
    adata.var["highly_variable"] = False
    adata.var.iloc[350:380, adata.var.columns.get_loc("highly_variable")] = True

    with pytest.warns(UserWarning, match="remained below min_markers_per_cluster"):
        scf.pp.select_coverage_genes(
            adata, groupby="cell_type", method="deficit", min_markers_per_cluster=25, pool_size=30, max_added=80
        )

    cov_after = adata.uns["scfair"]["coverage"]["cluster_summary"]["coverage_after"].to_numpy()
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
    X = adata.X.toarray().astype(np.float32)
    adata.X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-6)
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
                adata, groupby=None, contrast=contrast, min_markers_per_cluster=8, pool_size=20, inplace=False
            )
        assert isinstance(df, pd.DataFrame)
        assert int(df["highly_variable_coverage"].sum()) >= 25


def test_balance_method_prune_drops_noise_preserves_markers():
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
    assert hvg_meta["prune"]["n_pruned"] > 0
    selected = set(adata.var_names[adata.var["highly_variable"]])
    true_markers = {f"gene_{j}" for j in range(48)}
    assert (base_selected & true_markers).issubset(selected)
    assert len(selected) < len(base_selected)


def test_default_auto_fixed_int_stale_cleanup_and_option_warnings():
    """Verify: (1) default unified auto adds gated fair markers directly into highly_variable;
    (2) balance_method='none' strictly returns exact count and clears stale coverage uns;
    (3) ignored options in auto emit UserWarning and explicit coverage options are honored."""
    adata = _make_clustered_counts(
        n_clusters=4, cells_per_cluster=45, n_genes=300, markers_per_cluster=12
    )
    # 1. Unified single-mask balance_method='auto' writes directly into highly_variable
    scf.pp.highly_variable_genes(adata, n_top_genes=60, diagnose=False)
    assert int(adata.var["highly_variable"].sum()) >= 60
    assert "highly_variable_coverage" not in adata.var.columns
    assert "coverage" in adata.uns["scfair"]
    assert "0 mito/ribo added" in str(adata.uns["scfair"]["hvg"]["auto_message"])

    # 2. Repeated call with balance_method='none' strictly returns exact count & clears coverage uns
    scf.pp.highly_variable_genes(adata, n_top_genes=100, balance_method="none", diagnose=False)
    assert int(adata.var["highly_variable"].sum()) == 100
    assert "highly_variable_coverage" not in adata.var.columns
    assert "highly_variable_coverage_added" not in adata.var.columns
    assert "coverage" not in adata.uns["scfair"]

    # 3. Ignored options in auto warn clearly
    with pytest.warns(UserWarning, match="append_budget"):
        scf.pp.highly_variable_genes(
            adata, n_top_genes=60, options=HVGOptions(append_budget=10), diagnose=False
        )
    with pytest.warns(UserWarning, match="prune_min_z"):
        scf.pp.highly_variable_genes(
            adata, n_top_genes=60, options=HVGOptions(prune_min_z=3.0), diagnose=False
        )

    # 4. Explicit coverage_method / coverage_contrast / max_added are honored in auto
    scf.pp.highly_variable_genes(
        adata,
        n_top_genes=60,
        options=HVGOptions(coverage_method="deficit", coverage_contrast="both", coverage_max_added=15),
        diagnose=False,
    )
    cov_meta = adata.uns["scfair"]["coverage"]
    assert cov_meta["method"] == "deficit"
    assert cov_meta["contrast"] == "both"
    assert cov_meta["n_added"] <= 15


def test_donor_restricted_cell_type_preserved_and_flagged():
    """Cell type present in only 1/5 or 2/5 donors keeps its markers (1/5 flagged single_batch_only)."""
    for n_present in (1, 2):
        rng = np.random.default_rng(10 + n_present)
        n_donors, cells_per, n_genes = 5, 30, 300
        rows_X, labels, donors = [], [], []
        for d in range(n_donors):
            # 2 shared types in all 5 donors (markers 0..14 and 15..29)
            for c in range(2):
                lam = np.full((cells_per, n_genes), 0.1)
                lam[:, c * 15 : (c + 1) * 15] = 8.0
                rows_X.append(rng.poisson(lam))
                labels.extend([f"shared_{c}"] * cells_per)
                donors.extend([f"donor_{d}"] * cells_per)
            # 1 rare/disease type ONLY in first `n_present` donors (markers 60..74)
            if d < n_present:
                lam = np.full((cells_per, n_genes), 0.1)
                lam[:, 60:75] = 9.0
                rows_X.append(rng.poisson(lam))
                labels.extend(["disease_only"] * cells_per)
                donors.extend([f"donor_{d}"] * cells_per)
        X = np.vstack(rows_X).astype(np.float32)
        adata = ad.AnnData(
            X=sp.csr_matrix(X),
            obs=pd.DataFrame({"cell_type": labels, "donor": donors}, index=[f"c{i}" for i in range(X.shape[0])]),
            var=pd.DataFrame(index=[f"g{j}" for j in range(n_genes)]),
        )
        # Base mask has shared markers + background, missing most of disease_only (60..74)
        adata.var["highly_variable"] = False
        adata.var.iloc[0:30, adata.var.columns.get_loc("highly_variable")] = True
        adata.var.iloc[60:63, adata.var.columns.get_loc("highly_variable")] = True

        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            scf.pp.select_coverage_genes(
                adata,
                groupby=None,
                batch_key="donor",
                method="deficit",
                min_markers_per_cluster=12,
                pool_size=25,
            )
        cov_set = set(adata.var_names[adata.var["highly_variable_coverage"]])
        disease_markers = {f"g{j}" for j in range(60, 75)}
        assert len(cov_set & disease_markers) >= 10
        summary = adata.uns["scfair"]["coverage"]["cluster_summary"]
        if n_present == 1:
            assert bool(summary["single_batch_only"].any())
            assert any("single_batch_only" in str(w.message) for w in rec)
        else:
            assert not bool(summary["single_batch_only"].any())


def test_two_batches_requires_both_batches():
    """With exactly 2 batches, a 1-batch-only artifact gene must be rejected (requires 2/2)."""
    rng = np.random.default_rng(99)
    n_donors, n_clusters, cells_per, n_genes = 2, 3, 35, 250
    n_obs = n_donors * n_clusters * cells_per
    lam = np.full((n_obs, n_genes), 0.1)
    labels, donors = [], []
    row = 0
    for d in range(n_donors):
        for c in range(n_clusters):
            r0, r1 = row, row + cells_per
            labels.extend([f"cl_{c}"] * cells_per)
            donors.extend([f"b{d}"] * cells_per)
            lam[r0:r1, c * 12 : (c + 1) * 12] = 8.0
            if d == 0 and c == 0:
                lam[r0:r1, 100:120] = 25.0  # batch-0-only artifact
            row = r1
    adata = ad.AnnData(
        X=sp.csr_matrix(rng.poisson(lam).astype(np.float32)),
        obs=pd.DataFrame({"cell_type": labels, "batch": donors}, index=[f"c{i}" for i in range(n_obs)]),
        var=pd.DataFrame(index=[f"g{j}" for j in range(n_genes)]),
    )
    adata.var["highly_variable"] = False
    adata.var.iloc[200:230, adata.var.columns.get_loc("highly_variable")] = True

    scf.pp.select_coverage_genes(
        adata, groupby="cell_type", batch_key="batch", min_markers_per_cluster=10, pool_size=20
    )
    added = set(adata.var_names[adata.var["highly_variable_coverage_added"]])
    assert len(added & {f"g{j}" for j in range(100, 120)}) == 0


def test_batch_prune_stouffer_max_preserves_donor_restricted_type():
    """Stouffer+Max batch pruning preserves markers of a cell type present in only 2/5 donors."""
    rng = np.random.default_rng(123)
    n_donors, cells_per, n_genes = 5, 35, 300
    rows_X, donors = [], []
    for d in range(n_donors):
        for c in range(2):
            lam = np.full((cells_per, n_genes), 0.1)
            lam[:, c * 15 : (c + 1) * 15] = 8.0
            rows_X.append(rng.poisson(lam))
            donors.extend([f"d{d}"] * cells_per)
        if d < 2:
            lam = np.full((cells_per, n_genes), 0.1)
            lam[:, 60:75] = 9.0
            rows_X.append(rng.poisson(lam))
            donors.extend([f"d{d}"] * cells_per)
    X = np.vstack(rows_X).astype(np.float32)
    adata = ad.AnnData(
        X=sp.csr_matrix(X),
        obs=pd.DataFrame({"donor": donors}, index=[f"c{i}" for i in range(X.shape[0])]),
        var=pd.DataFrame(index=[f"g{j}" for j in range(n_genes)]),
    )
    # Force all 15 rare-type markers into base_genes alongside 100 noise genes
    base = [f"g{j}" for j in range(0, 30)] + [f"g{j}" for j in range(60, 75)] + [f"g{j}" for j in range(150, 250)]
    from scfair.pp._coverage import _prune_unstructured_hvgs

    kept, info = _prune_unstructured_hvgs(
        adata, base, min_z=3.0, min_genes=20, batch_key="donor", random_state=0
    )
    assert info["mode"].startswith("per_batch_stouffer_max")
    assert info["n_pruned"] > 0
    rare_markers = {f"g{j}" for j in range(60, 75)}
    assert rare_markers.issubset(set(kept))


def test_filter_mito_ribo_runs_before_prune_no_refill_of_noise():
    """When filter_mito/ribo=True with balance_method='prune', pruned noise genes must not be refilled."""
    adata = _make_clustered_counts(n_clusters=4, cells_per_cluster=45, n_genes=300, markers_per_cluster=12)
    var_names = list(adata.var_names)
    var_names[5] = "MT-CO1"
    var_names[6] = "RPL13"
    adata.var_names = pd.Index(var_names)

    scf.pp.highly_variable_genes(
        adata,
        n_top_genes=120,
        balance_method="prune",
        options=HVGOptions(prune_min_z=3.0, prune_min_genes=20, filter_mito=True, filter_ribo=True),
        diagnose=False,
    )
    selected = set(adata.var_names[adata.var["highly_variable"]])
    assert "MT-CO1" not in selected and "RPL13" not in selected
    pinfo = adata.uns["scfair"]["hvg"]["prune"]
    # Final selected count must equal pruned kept count (no post-prune noise refill!)
    assert len(selected) == pinfo["n_kept"]


def test_empirical_decoy_null_controls_multibatch_noise():
    """Decoy-null calibration raises effective_min_z with batch count so multi-batch noise stays low."""
    rng = np.random.default_rng(77)
    n_batches, n_clusters, cells_per, n_genes = 8, 4, 35, 600
    n_obs = n_batches * n_clusters * cells_per
    # Realistic sparse background + strong cluster markers so PCA reflects clusters, not pure noise
    X = rng.poisson(0.05, size=(n_obs, n_genes)).astype(np.float32)
    batches = []
    row = 0
    for b in range(n_batches):
        for c in range(n_clusters):
            r0, r1 = row, row + cells_per
            X[r0:r1, c * 40 : (c + 1) * 40] = rng.poisson(6.0, size=(cells_per, 40))
            batches.extend([f"b{b}"] * cells_per)
            row = r1
    # Log-normalized directly (no library-size confounding) with 160 real markers + 100 noise genes
    adata = ad.AnnData(
        X=sp.csr_matrix(np.log1p(X)),
        obs=pd.DataFrame({"batch": batches}, index=[f"c{i}" for i in range(n_obs)]),
        var=pd.DataFrame(index=[f"g{j}" for j in range(n_genes)]),
    )
    base = [f"g{j}" for j in range(160)] + [f"g{j}" for j in range(200, 300)]
    from scfair.pp._coverage import _build_graph_context, _prune_from_context

    ctx = _build_graph_context(adata, base, batch_key="batch", random_state=0)

    kept_fix, info_fix = _prune_from_context(
        adata, base, ctx, min_z=2.0, min_genes=50, calibrate_null=False, random_state=0
    )
    kept_cal, info_cal = _prune_from_context(
        adata, base, ctx, min_z=2.0, min_genes=50, calibrate_null=True, random_state=0
    )
    noise_set = {f"g{j}" for j in range(200, 300)}
    real_set = {f"g{j}" for j in range(160)}
    noise_fix = len(set(kept_fix) & noise_set)
    noise_cal = len(set(kept_cal) & noise_set)

    assert info_cal["empirical_null_q95"] is not None
    assert info_cal["effective_min_z"] > 2.0
    assert noise_cal < noise_fix
    assert noise_cal <= int(noise_fix * 0.70)
    assert real_set.issubset(set(kept_cal))


