"""Regression tests for bugs and performance fixes across scfair."""

from __future__ import annotations

import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scanpy as sc
import scipy.sparse as sparse

import scfair as scf
from scfair.pp._auto_n import _prepare_structure_embedding, _structure_features_from_embedding
from scfair.pp._granularity import estimate_n_populations, population_count_from_embedding
from scfair.pp._highly_variable_genes import _batch_merge_scores
from scfair.pp._raw_counts import _count_matrices_equal, _prepare_counts_layer, restore_raw_counts


def _make_counts_adata(n_obs: int = 80, n_vars: int = 60, seed: int = 0) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    X = rng.poisson(2.0, size=(n_obs, n_vars)).astype(np.float32)
    X[: n_obs // 2, :5] += rng.poisson(10.0, size=(n_obs // 2, 5))
    adata = ad.AnnData(X=X)
    adata.obs_names = [f"c{i}" for i in range(n_obs)]
    adata.var_names = [f"g{i}" for i in range(n_vars)]
    return adata


def test_log_flavor_strict_true_succeeds_without_non_integer_warning():
    adata = _make_counts_adata()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    for flavor in ("seurat", "cell_ranger"):
        a = adata.copy()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            scf.pp.highly_variable_genes(
                a,
                n_top_genes=20,
                flavor=flavor,
                balance_method="none",
                strict=True,
                diagnose=False,
            )
        assert int(a.var["highly_variable"].sum()) == 20
        bad = [
            w
            for w in caught
            if "does not look like raw" in str(w.message)
            or "does not look like raw integer counts" in str(w.message)
        ]
        assert not bad, [str(w.message) for w in bad]


def test_prepare_structure_embedding_does_not_double_log():
    adata = _make_counts_adata(n_obs=60, n_vars=50)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    x_before = adata.X.copy()

    e, fail = _prepare_structure_embedding(adata, n_hvg=30, random_state=0)
    assert fail == {}
    assert e is not None
    # Subsetted columns in `e` must match the original log1p values (not re-normalized/re-logged).
    col_idx = adata.var_names.get_indexer(e.var_names)
    np.testing.assert_allclose(np.asarray(e.X), x_before[:, col_idx], rtol=1e-5, atol=1e-5)


def test_stale_uns_does_not_force_fine_mode():
    adata = _make_counts_adata(n_obs=80, n_vars=60)
    # Inject stale v7_fine_atlas_band from a hypothetical earlier run.
    adata.uns["scfair"] = {
        "hvg": {
            "auto_n": {
                "rule_branch": "v7_fine_atlas_band",
            }
        }
    }
    scf.pp.highly_variable_genes(
        adata,
        n_top_genes=20,
        balance_method="none",
        mode="auto",
        diagnose=False,
    )
    assert adata.uns["scfair"]["hvg"]["mode"] == "balanced"


def test_auto_n_fallback_clamped_to_n_vars(monkeypatch):
    adata = _make_counts_adata(n_obs=60, n_vars=40)

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated structure failure")

    monkeypatch.setattr("scfair.pp._auto_n.estimate_n_top_structure", _boom)
    with pytest.warns(UserWarning, match="structure auto_n failed"):
        scf.pp.highly_variable_genes(
            adata,
            n_top_genes="auto",
            balance_method="none",
            diagnose=False,
            options=scf.pp.HVGOptions(n_top_min=500, n_top_max=5000),
        )
    meta = adata.uns["scfair"]["hvg"]
    assert meta["n_top_genes_used"] == 40
    assert meta["auto_n"]["n_top_selected"] == 40


def test_granularity_input_validation_and_small_depth():
    est0 = population_count_from_embedding(np.array(1.0))
    assert est0.n_populations is None
    assert est0.reason == "too_few_cells"

    rng = np.random.default_rng(0)
    X = np.vstack([rng.normal(0.0, 0.2, (50, 3)), rng.normal(5.0, 0.2, (50, 3))])

    with pytest.raises(ValueError, match="depth"):
        population_count_from_embedding(X, depth=-0.1)
    with pytest.raises(ValueError, match="depth"):
        population_count_from_embedding(X, depth=1.5)
    with pytest.raises(ValueError, match="bandwidth"):
        population_count_from_embedding(X, bandwidth=0)
    with pytest.raises(ValueError, match="k_graph"):
        population_count_from_embedding(X, k_graph=0)

    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        population_count_from_embedding(X_nan)

    est_small = population_count_from_embedding(X, depth=0.02, bandwidth=10)
    assert est_small.depth_sensitivity is not None
    assert est_small.depth_sensitivity >= 0


def test_estimate_n_populations_missing_custom_neighbors_key_warns():
    adata = _make_counts_adata(n_obs=60, n_vars=40)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.pca(adata, n_comps=10)
    sc.pp.neighbors(adata)  # writes default obsp['connectivities']

    with pytest.warns(UserWarning, match="neighbor graph"):
        est = estimate_n_populations(adata, neighbors_key="nonexistent_neighbors")
    assert est.n_populations is None
    assert est.reason == "no_embedding"


def test_small_n_obs_structure_features_reports_too_few_cells():
    adata = _make_counts_adata(n_obs=20, n_vars=40)
    e, fail = _prepare_structure_embedding(adata, n_hvg=30, random_state=0)
    assert fail == {}
    assert e is not None
    feat = _structure_features_from_embedding(e, n_obs=20, random_state=0)
    assert feat["n_density_pops"] is None
    assert np.isnan(feat["valley_median"])
    assert feat["reason"] == "too_few_cells"


def test_batch_merge_scores_handles_inf():
    adata = _make_counts_adata(n_obs=20, n_vars=6)
    adata.var["highly_variable_nbatches"] = [0, 1, 2, 0, 1, 2]
    adata.var["dispersions_norm"] = [1.0, np.inf, 2.0, -np.inf, np.nan, 0.5]
    scores = _batch_merge_scores(adata, flavor_used="seurat")
    assert scores is not None
    assert np.all(np.isfinite(scores.to_numpy()))
    # Genes with more batches must strictly outrank genes with fewer batches.
    assert scores["g2"] > scores["g1"] > scores["g0"]


def test_restore_full_genes_preserves_uns_and_obsp():
    adata = _make_counts_adata(n_obs=40, n_vars=30)
    adata.uns["custom_meta"] = {"keep": True}
    adata.obsp["connectivities"] = sparse.eye(40, format="csr")
    adata.raw = adata.copy()
    sub = adata[:, :15].copy()
    sc.pp.normalize_total(sub, target_sum=1e4)
    sc.pp.log1p(sub)

    restored = restore_raw_counts(sub, full_genes=True)
    assert restored.n_vars == 30
    assert restored.uns.get("custom_meta") == {"keep": True}
    assert "connectivities" in restored.obsp


def test_prepare_counts_layer_superset_raw_and_none_x():
    adata = _make_counts_adata(n_obs=40, n_vars=30)
    raw_full = adata.copy()
    sub = adata[:, :15].copy()
    sub.raw = raw_full
    sc.pp.normalize_total(sub, target_sum=1e4)
    sc.pp.log1p(sub)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        layer = _prepare_counts_layer(sub, expect_integer=True)
    assert not caught
    np.testing.assert_allclose(sub.layers[layer], raw_full.X[:, :15])

    empty_x = ad.AnnData(
        obs=pd.DataFrame(index=["c0", "c1"]),
        var=pd.DataFrame(index=["g0", "g1"]),
    )
    with pytest.raises(ValueError, match="adata.X is None"):
        _prepare_counts_layer(empty_x)


def test_count_matrices_equal_sparse_and_dense():
    dense = np.array([[0, 1, 0], [2, 0, 3]], dtype=np.float32)
    sp = sparse.csr_matrix(dense)
    diff_dense = dense.copy()
    diff_dense[0, 1] = 2
    diff_sp = sparse.csr_matrix(diff_dense)

    assert _count_matrices_equal(sp, sp.copy())
    assert _count_matrices_equal(sp, dense)
    assert _count_matrices_equal(dense, sp)
    assert not _count_matrices_equal(sp, diff_sp)
    assert not _count_matrices_equal(sp, diff_dense)


def test_inplace_false_matches_inplace_and_does_not_mutate():
    adata = _make_counts_adata(n_obs=80, n_vars=60)
    adata.obsm["X_big"] = np.ones((80, 10), dtype=np.float32)
    adata.obsp["graph"] = sparse.eye(80, format="csr")
    adata.layers["other"] = adata.X.copy()

    df = scf.pp.highly_variable_genes(
        adata,
        n_top_genes=20,
        balance_method="append",
        inplace=False,
        diagnose=False,
    )
    assert df is not None
    assert "highly_variable" not in adata.var.columns
    assert "scfair" not in adata.uns

    scf.pp.highly_variable_genes(
        adata,
        n_top_genes=20,
        balance_method="append",
        inplace=True,
        diagnose=False,
    )
    np.testing.assert_array_equal(
        df["highly_variable"].to_numpy(),
        adata.var["highly_variable"].to_numpy(),
    )
    np.testing.assert_allclose(
        df["scfair_score"].to_numpy(),
        adata.var["scfair_score"].to_numpy(),
    )


def test_complex_matrix_not_integer_counts():
    from scfair._utils import _is_integer_counts_like

    arr = np.array([[1 + 1j, 2 + 0j], [0 + 0j, 3 + 2j]])
    assert _is_integer_counts_like(arr) is False
    assert _is_integer_counts_like(sparse.csr_matrix(arr)) is False


def test_diagnosis_edge_cases():
    from scfair.pp._diagnosis import (
        cluster_size_metrics,
        diagnose_from_labels,
        resolve_cluster_resolution,
    )

    # Whitespace-padded missing tokens must be dropped
    diag = diagnose_from_labels(["T", "T", "B", "B", "   ", " NA ", " nan "])
    assert diag["n_labels_dropped"] == 3
    assert diag["metrics"]["n_clusters"] == 2

    # NaN/Inf/string sizes must not crash cluster_size_metrics
    m = cluster_size_metrics(pd.Series({"a": 10.0, "b": np.nan, "c": np.inf, "d": 20.0}))
    assert m["n_clusters"] == 2
    assert m["n_cells"] == 30
    assert cluster_size_metrics("abc")["imbalance"] == "unknown"

    # Invalid manual resolutions must raise
    for bad_res in (True, 0.0, -0.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="resolution"):
            resolve_cluster_resolution(resolution=bad_res)


def test_hvg_span_nbins_and_singleton_batch_validation():
    adata = _make_counts_adata(n_obs=40, n_vars=30)
    with pytest.raises(ValueError, match="span"):
        scf.pp.highly_variable_genes(
            adata,
            n_top_genes=10,
            balance_method="none",
            options=scf.pp.HVGOptions(span=0.0),
        )
    with pytest.raises(ValueError, match="n_bins"):
        scf.pp.highly_variable_genes(
            adata,
            n_top_genes=10,
            balance_method="none",
            options=scf.pp.HVGOptions(n_bins=0),
        )
    adata.obs["batch"] = ["b0"] * 39 + ["b1"]
    with pytest.raises(ValueError, match="fewer than 2 cells"):
        scf.pp.highly_variable_genes(
            adata,
            n_top_genes=10,
            balance_method="none",
            options=scf.pp.HVGOptions(batch_key="batch"),
        )


def test_injected_global_score_handles_inf_and_select_elbow_handles_nan():
    from scfair.pp._auto_n import select_n_top_elbow

    adata = _make_counts_adata(n_obs=40, n_vars=30)
    gs = pd.Series(np.arange(30, dtype=float), index=adata.var_names)
    gs.iloc[0] = np.inf
    gs.iloc[1] = -np.inf
    gs.iloc[2] = np.nan
    scf.pp.highly_variable_genes(
        adata,
        n_top_genes=10,
        balance_method="none",
        diagnose=False,
        options=scf.pp.HVGOptions(global_score=gs),
    )
    assert np.all(np.isfinite(adata.var["scfair_score"].to_numpy()))
    assert bool(adata.var.loc["g0", "highly_variable"]) is True

    # Elbow with NaN / Inf must still return a valid k in [k_min, k_max]
    scores = np.array([np.inf, 10.0, 5.0, 2.0, 1.0, np.nan, 0.5, 0.4, 0.3, 0.2])
    k = select_n_top_elbow(scores, k_min=2, k_max=8)
    assert 2 <= k <= 8
