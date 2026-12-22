"""Regression tests for the scFair audit fixes (granularity, auto_n, batch HVG, misc bugs)."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest
import scanpy as sc

import scfair as scf
from scfair.pp._auto_n import (
    estimate_structure_features,
    explain_structure_rule,
    select_n_top_from_structure,
)
from scfair.pp._granularity import (
    _knn_graph_and_density,
    default_bandwidth,
    estimate_n_populations,
    merge_peaks,
)
from scfair.pp._highly_variable_genes import _is_ribo_name


def _make_batch_counts_adata(
    *,
    n_obs: int = 180,
    n_vars: int = 120,
    n_batches: int = 3,
    seed: int = 42,
) -> ad.AnnData:
    rng = np.random.default_rng(seed)
    X = rng.poisson(1.5, size=(n_obs, n_vars)).astype(np.float32)
    # Give different subsets of genes true biological signal across 3 groups.
    for g in range(3):
        rows = slice(g * (n_obs // 3), (g + 1) * (n_obs // 3))
        c0 = min(g * 15, n_vars)
        c1 = min((g + 1) * 15, n_vars)
        if c1 > c0:
            X[rows, c0:c1] += rng.poisson(12.0, size=(n_obs // 3, c1 - c0))
    batches = np.array([f"b{i % n_batches}" for i in range(n_obs)])
    # Add batch shifts on distinct genes.
    for b in range(n_batches):
        mask = batches == f"b{b}"
        c0 = min(50 + b * 10, n_vars)
        c1 = min(50 + (b + 1) * 10, n_vars)
        if c1 > c0:
            X[mask, c0:c1] += rng.poisson(8.0, size=(int(mask.sum()), c1 - c0))
    adata = ad.AnnData(X=X)
    adata.obs_names = [f"c{i}" for i in range(n_obs)]
    adata.var_names = [f"g{i}" for i in range(n_vars)]
    adata.obs["batch"] = pd.Categorical(batches)
    return adata


# ---------------------------------------------------------------------------
# Issue 1: merge_peaks valleys — no duplicates, disconnected -> depth 1.0
# ---------------------------------------------------------------------------
def test_merge_peaks_valleys_clear_vs_moderate_and_no_duplicates():
    rng = np.random.default_rng(0)
    X_mod = np.vstack(
        [rng.normal(c, 0.5, size=(300, 3)) for c in ((0, 0, 0), (2.5, 0, 0), (0, 2.5, 0))]
    )
    X_clear = np.vstack(
        [rng.normal(c, 0.5, size=(300, 3)) for c in ((0, 0, 0), (12, 0, 0), (0, 12, 0))]
    )
    X_one = rng.normal((0, 0, 0), 1.0, size=(900, 3))

    nbrs_m, rho_m = _knn_graph_and_density(X_mod, 15, default_bandwidth(X_mod.shape[0]))
    lab_m, val_m = merge_peaks(rho_m, nbrs_m, 0.5, return_valleys=True)
    assert len(np.unique(lab_m)) == 3
    # At most C(3, 2) = 3 unique peak pairs (not hundreds of repeated boundary cells).
    assert 1 <= len(val_m) <= 3
    med_m = float(np.median(val_m))
    assert med_m >= 0.7

    nbrs_c, rho_c = _knn_graph_and_density(X_clear, 15, default_bandwidth(X_clear.shape[0]))
    lab_c, val_c = merge_peaks(rho_c, nbrs_c, 0.5, return_valleys=True)
    assert len(np.unique(lab_c)) == 3
    # Disconnected clusters must have depth 1.0 (not 0.05 from internal noise ripples).
    assert len(val_c) == 2
    assert float(np.median(val_c)) == 1.0
    assert float(np.mean(val_c < 0.5)) == 0.0
    assert float(np.median(val_c)) >= med_m

    # Well-separated 3 clusters must NOT trigger long_shallow_few_cores.
    ex = explain_structure_rule(
        valley_median=float(np.median(val_c)),
        frac_shallow=float(np.mean(val_c < 0.5)),
        n_density_pops=3,
        mean_stability=0.9,
        min_stability=0.8,
        density_confidence="high",
    )
    assert not ex["rule_branch"].startswith("long_shallow")

    # Single homogeneous blob should not report micro-noise valleys or trigger LONG.
    nbrs_1, rho_1 = _knn_graph_and_density(X_one, 15, default_bandwidth(X_one.shape[0]))
    lab_1, val_1 = merge_peaks(rho_1, nbrs_1, 0.5, return_valleys=True)
    assert len(np.unique(lab_1)) == 1
    vm_1 = float(np.median(val_1)) if val_1.size else float("nan")
    fs_1 = float(np.mean(val_1 < 0.5)) if val_1.size else float("nan")
    ex_1 = explain_structure_rule(
        valley_median=vm_1,
        frac_shallow=fs_1,
        n_density_pops=1,
        density_confidence="high",
    )
    assert not ex_1["rule_branch"].startswith("long_shallow")


def test_merge_peaks_frac_shallow_informative_on_mixed_structure():
    """Substantive shallow sub-valleys (>=0.15) keep frac_shallow informative when n_pop >= 2."""
    rng = np.random.default_rng(10)
    # Two well-separated groups, one of which has two overlapping sub-lobes.
    lobe_a = rng.normal((0.0, 0.0, 0.0), 0.5, size=(250, 3))
    lobe_b = rng.normal((1.8, 0.0, 0.0), 0.5, size=(250, 3))
    far = rng.normal((10.0, 0.0, 0.0), 0.5, size=(250, 3))
    X = np.vstack([lobe_a, lobe_b, far])
    nbrs, rho = _knn_graph_and_density(X, 15, default_bandwidth(X.shape[0]))
    labels, valleys = merge_peaks(rho, nbrs, 0.5, return_valleys=True)
    assert len(np.unique(labels)) >= 2
    assert valleys.size >= 1
    assert np.all((valleys >= 0.0) & (valleys <= 1.0))


def test_clear_clusters_k_monotonic_across_nd_and_n_obs():
    """At deep valleys (vm=0.9), k must not drop from 5->6 or stay stuck at 1000 for 30 cores."""
    for n_obs in (5_000, 50_000):
        ks = [
            select_n_top_from_structure(
                valley_median=0.9,
                frac_shallow=0.0,
                n_density_pops=nd,
                n_leiden=nd,
                n_obs=n_obs,
                density_confidence="high",
            )
            for nd in (5, 6, 11, 12, 20, 30)
        ]
        assert ks == sorted(ks), f"Non-monotonic at n_obs={n_obs}: {ks}"
        assert ks[-1] == 3000


def test_auto_balanced_does_not_apply_1500_floor():
    """Auto-resolved balanced (n_top_floor=None) must not trigger balanced_mode_floor."""
    from scfair.pp._diagnosis import resolve_hvg_mode

    auto_info = resolve_hvg_mode(mode="auto", n_density_pops=8, n_obs=10_000)
    assert auto_info["mode"] == "balanced"
    assert auto_info["n_top_floor"] is None

    for n_obs in (9_999, 10_000):
        ex = explain_structure_rule(
            valley_median=0.9,
            frac_shallow=0.0,
            n_density_pops=8,
            n_leiden=8,
            n_obs=n_obs,
            density_confidence="high",
            hvg_mode=auto_info["mode"],
            n_top_floor=auto_info["n_top_floor"],
        )
        assert ex["n_top"] == 1000
        assert "balanced_mode_floor" not in ex["rule_branch"]


def test_disjoint_batch_compositions_emit_warning():
    """Batches with non-overlapping cell-type markers should warn about underestimation."""
    rng = np.random.default_rng(19)
    n_vars = 600
    n_per = 40
    rows = []
    batch_labels = []
    for b in range(3):
        for t in range(2):
            rates = np.full(n_vars, 0.2, dtype=float)
            # Completely disjoint marker blocks per batch.
            start = (b * 2 + t) * 80
            rates[start : start + 80] = 20.0
            rows.append(rng.poisson(rates, size=(n_per, n_vars)).astype(np.float32))
            batch_labels.extend([f"tissue_{b}"] * n_per)
    X = np.vstack(rows)
    adata = ad.AnnData(X=X)
    adata.obs_names = [f"c{i}" for i in range(X.shape[0])]
    adata.var_names = [f"g{i}" for i in range(n_vars)]
    adata.obs["batch"] = pd.Categorical(batch_labels)
    adata.layers["counts"] = X.copy()

    with pytest.warns(UserWarning, match="distinct tissues or conditions|differ substantially"):
        feat = estimate_structure_features(adata, batch_key="batch", n_hvg=100, random_state=0)
    assert feat["batch_structure_mode"] == "per_batch_median"
    assert feat["batch_hvg_jaccard_median"] is not None
    assert feat["batch_hvg_jaccard_median"] < 0.25


# ---------------------------------------------------------------------------
# Issue 2: auto structure estimation respects batch_key
# ---------------------------------------------------------------------------
def test_auto_structure_batch_key_per_batch_median():
    rng = np.random.default_rng(7)
    n_types = 3
    n_batches = 3
    n_per = 60  # 180 cells per batch, 540 total
    n_vars = 200
    rows = []
    batch_labels = []
    for b in range(n_batches):
        for t in range(n_types):
            rates = np.full(n_vars, 0.5, dtype=float)
            # Strong cell-type markers
            rates[t * 20 : (t + 1) * 20] = 15.0
            # Strong batch-specific shift
            rates[80 + b * 30 : 80 + (b + 1) * 30] = 25.0
            rows.append(rng.poisson(rates, size=(n_per, n_vars)).astype(np.float32))
            batch_labels.extend([f"batch_{b}"] * n_per)
    X = np.vstack(rows)
    adata = ad.AnnData(X=X)
    adata.obs_names = [f"c{i}" for i in range(X.shape[0])]
    adata.var_names = [f"g{i}" for i in range(n_vars)]
    adata.obs["batch"] = pd.Categorical(batch_labels)
    adata.layers["counts"] = X.copy()

    feat_batch = estimate_structure_features(adata, batch_key="batch", random_state=0)
    assert feat_batch["batch_structure_mode"] == "per_batch_median"
    assert feat_batch["n_batches_estimated"] == 3
    assert feat_batch["n_obs"] == X.shape[0]
    # Should reflect ~3 cell types, not 3 x 3 = 9 type-by-batch clusters.
    assert feat_batch["n_density_pops"] is not None
    assert feat_batch["n_density_pops"] <= 5


def test_auto_structure_batch_key_tiny_batches_warns():
    adata = _make_batch_counts_adata(n_obs=45, n_vars=80, n_batches=3, seed=1)
    adata.layers["counts"] = adata.X.copy()
    with pytest.warns(UserWarning, match="too small for per-batch structure"):
        feat = estimate_structure_features(adata, batch_key="batch", random_state=0)
    assert feat["batch_structure_mode"] == "pooled_fallback"


# ---------------------------------------------------------------------------
# Issue 3: batch_key + append equals top-(k+m), and auto matches manual k
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "flavor",
    ["seurat_v3", "seurat_v3_paper", "pearson_residuals", "seurat", "cell_ranger"],
)
def test_batch_key_append_equals_top_k_plus_m(flavor):
    adata = _make_batch_counts_adata(n_obs=180, n_vars=120, n_batches=3, seed=11)
    if flavor in ("seurat", "cell_ranger"):
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)

    a_append = adata.copy()
    scf.pp.highly_variable_genes(
        a_append,
        n_top_genes=40,
        flavor=flavor,
        balance_method="append",
        diagnose=False,
        options=scf.pp.HVGOptions(append_budget=20, batch_key="batch"),
    )

    a_direct = adata.copy()
    scf.pp.highly_variable_genes(
        a_direct,
        n_top_genes=60,
        flavor=flavor,
        balance_method="none",
        diagnose=False,
        options=scf.pp.HVGOptions(batch_key="batch"),
    )

    sel_append = set(a_append.var_names[a_append.var["highly_variable"]])
    sel_direct = set(a_direct.var_names[a_direct.var["highly_variable"]])
    assert len(sel_append) == 60
    assert sel_append == sel_direct


def test_batch_key_auto_matches_manual_k(monkeypatch):
    adata = _make_batch_counts_adata(n_obs=180, n_vars=120, n_batches=3, seed=12)

    def _fake_auto(*args, **kwargs):
        return 45, {
            "strategy": "structure",
            "version": "v7",
            "n_top_selected": 45,
            "rule_branch": "nd_budget:nd3",
            "k_source": "aggregated_features",
            "features": {"n_density_pops": 3, "n_obs": 180},
        }

    monkeypatch.setattr("scfair.pp._auto_n.estimate_n_top_structure", _fake_auto)

    a_auto = adata.copy()
    scf.pp.highly_variable_genes(
        a_auto,
        n_top_genes="auto",
        flavor="seurat_v3",
        balance_method="none",
        diagnose=False,
        options=scf.pp.HVGOptions(batch_key="batch"),
    )
    a_manual = adata.copy()
    scf.pp.highly_variable_genes(
        a_manual,
        n_top_genes=45,
        flavor="seurat_v3",
        balance_method="none",
        diagnose=False,
        options=scf.pp.HVGOptions(batch_key="batch"),
    )
    sel_auto = set(a_auto.var_names[a_auto.var["highly_variable"]])
    sel_manual = set(a_manual.var_names[a_manual.var["highly_variable"]])
    assert len(sel_auto) == 45
    assert sel_auto == sel_manual


# ---------------------------------------------------------------------------
# Issue 4: pearson_residuals + batch_key matches scanpy 100%
# ---------------------------------------------------------------------------
def test_pearson_residuals_batch_key_matches_scanpy_exact():
    from scanpy.experimental.pp import highly_variable_genes as hvg_exp

    adata = _make_batch_counts_adata(n_obs=180, n_vars=120, n_batches=3, seed=21)
    a_sc = adata.copy()
    hvg_exp(a_sc, n_top_genes=50, flavor="pearson_residuals", batch_key="batch")
    expected = set(a_sc.var_names[a_sc.var["highly_variable"]])

    a_scf = adata.copy()
    scf.pp.highly_variable_genes(
        a_scf,
        n_top_genes=50,
        flavor="pearson_residuals",
        balance_method="none",
        diagnose=False,
        options=scf.pp.HVGOptions(batch_key="batch"),
    )
    got = set(a_scf.var_names[a_scf.var["highly_variable"]])
    assert len(got) == 50
    assert got == expected


# ---------------------------------------------------------------------------
# Issue 5: k monotonicity, v7_fine_atlas_band, small-gene-pool LONG cap
# ---------------------------------------------------------------------------
def test_nd_budget_is_monotonic_in_n_density_pops():
    ks = [
        select_n_top_from_structure(
            valley_median=0.4,
            frac_shallow=0.4,
            n_density_pops=nd,
            density_confidence="high",
        )
        for nd in range(1, 31)
    ]
    assert ks == sorted(ks), f"Non-monotonic nd_budget: {list(enumerate(ks, 1))}"
    # Specific cases from audit: 3->500 <= 4->600, 10->1500 <= 11->1650.
    assert ks[2] == 500
    assert ks[3] == 600
    assert ks[9] == 1500
    assert ks[10] == 1650


def test_v7_fine_atlas_band_scales_above_20_cores():
    base = dict(
        valley_median=0.85,
        frac_shallow=0.05,
        n_obs=20_000,
        density_confidence="high",
    )
    ex20 = explain_structure_rule(n_density_pops=20, n_leiden=20, **base)
    ex21 = explain_structure_rule(n_density_pops=21, n_leiden=21, **base)
    ex25 = explain_structure_rule(n_density_pops=25, n_leiden=25, **base)
    assert ex20["rule_branch"] == "v7_fine_atlas_band"
    assert ex21["rule_branch"] == "v7_fine_atlas_band"
    assert ex25["rule_branch"] == "v7_fine_atlas_band"
    assert ex20["n_top"] == 2000
    assert ex21["n_top"] == 2100
    assert ex25["n_top"] == 2500


def test_long_branch_caps_at_half_genes_for_1000_gene_panel():
    for conf in ("high", "low", None):
        ex = explain_structure_rule(
            valley_median=0.05,
            frac_shallow=1.0,
            n_density_pops=3,
            mean_stability=0.95,
            k_min=500,
            k_max=5000,
            n_genes=1000,
            density_confidence=conf,
        )
        assert ex["rule_branch"].startswith("long_shallow_few_cores")
        assert ex["n_top"] == 500


# ---------------------------------------------------------------------------
# Smaller bugs
# ---------------------------------------------------------------------------
def test_non_default_mean_disp_cutoffs_emit_warning():
    adata = _make_batch_counts_adata(n_obs=80, n_vars=60, n_batches=2, seed=3)
    with pytest.warns(UserWarning, match="min_mean.*max_mean.*min_disp.*max_disp"):
        scf.pp.highly_variable_genes(
            adata,
            n_top_genes=20,
            balance_method="none",
            diagnose=False,
            options=scf.pp.HVGOptions(min_mean=0.1),
        )


def test_mode_compact_balanced_fine_floors_differ():
    from scfair.pp._diagnosis import resolve_hvg_mode

    common = dict(
        valley_median=0.85,
        frac_shallow=0.05,
        n_density_pops=12,
        n_obs=3_000,
        density_confidence="high",
    )
    info_c = resolve_hvg_mode(mode="compact")
    info_b = resolve_hvg_mode(mode="balanced")
    info_f = resolve_hvg_mode(mode="fine")
    k_compact = select_n_top_from_structure(
        hvg_mode=info_c["mode"], n_top_floor=info_c["n_top_floor"], **common
    )
    k_balanced = select_n_top_from_structure(
        hvg_mode=info_b["mode"], n_top_floor=info_b["n_top_floor"], **common
    )
    k_fine = select_n_top_from_structure(
        hvg_mode=info_f["mode"], n_top_floor=info_f["n_top_floor"], **common
    )
    assert k_compact == 1000
    assert k_balanced == 1500
    assert k_fine == 2000


def test_inplace_false_matches_inplace_true_with_nonint_counts_and_int_raw():
    adata = _make_batch_counts_adata(n_obs=100, n_vars=80, n_batches=2, seed=4)
    adata.raw = adata.copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    # Non-integer counts layer while .raw holds true integer counts.
    adata.layers["counts"] = adata.X.copy()

    a_in = adata.copy()
    scf.pp.highly_variable_genes(
        a_in,
        n_top_genes=30,
        balance_method="none",
        inplace=True,
        diagnose=False,
    )
    df_out = scf.pp.highly_variable_genes(
        adata.copy(),
        n_top_genes=30,
        balance_method="none",
        inplace=False,
        diagnose=False,
    )
    assert df_out is not None
    sel_in = set(a_in.var_names[a_in.var["highly_variable"]])
    sel_out = set(df_out.index[df_out["highly_variable"]])
    assert sel_in == sel_out


def test_hvg_failed_flag_cleared_after_subsequent_success():
    adata = _make_batch_counts_adata(n_obs=60, n_vars=50, n_batches=2, seed=5)
    bad = adata.copy()
    bad.X = bad.X.copy()
    bad.X[0, 0] = -1.0
    with pytest.raises(ValueError, match="negative"):
        scf.pp.highly_variable_genes(bad, n_top_genes=20, balance_method="none", diagnose=False)
    assert "hvg_failed" in bad.uns.get("scfair", {})

    bad.X[0, 0] = 0.0
    scf.pp.highly_variable_genes(bad, n_top_genes=20, balance_method="none", diagnose=False)
    assert "hvg_failed" not in bad.uns.get("scfair", {})


def test_ribo_filter_matches_extended_paralogs_and_excludes_kinases():
    for g in ("RPS4Y1", "RPS4Y2", "RPL36AL", "RPL7L1", "RPL26L1", "RPL22L1", "Rps3a1", "Rps3a2"):
        assert _is_ribo_name(g), f"Expected ribosomal match for {g}"
    for g in ("RPA1", "RPS6KA1", "Rps6ka1", "RPS6KB1", "RPS6KC1", "RPS6KL1", "RPS19BP1"):
        assert not _is_ribo_name(g), f"Unexpected ribosomal match for {g}"


def test_label_key_typo_raises_value_error():
    adata = _make_batch_counts_adata(n_obs=60, n_vars=50, n_batches=2, seed=6)
    with pytest.raises(ValueError, match="label_key="):
        scf.pp.highly_variable_genes(
            adata,
            n_top_genes=20,
            balance_method="none",
            diagnose=False,
            options=scf.pp.HVGOptions(label_key="misspelled_celltype"),
        )


def test_estimate_n_populations_rejects_mismatched_embedding_rows():
    adata = _make_batch_counts_adata(n_obs=60, n_vars=20, n_batches=2, seed=8)
    wrong_emb = np.zeros((50, 3), dtype=float)
    with pytest.raises(ValueError, match="rows.*n_obs|cells"):
        estimate_n_populations(adata, embedding=wrong_emb)


def test_default_scanpy_calls_omit_deprecated_kwargs(monkeypatch):
    """Default HVG call should not pass deprecated layer=/inplace= to scanpy."""
    seen_hvg_kwargs: list[dict] = []
    orig_hvg = sc.pp.highly_variable_genes

    def _spy_hvg(adata, **kwargs):
        seen_hvg_kwargs.append(dict(kwargs))
        return orig_hvg(adata, **kwargs)

    monkeypatch.setattr(sc.pp, "highly_variable_genes", _spy_hvg)
    adata = _make_batch_counts_adata(n_obs=80, n_vars=60, n_batches=2, seed=9)
    scf.pp.highly_variable_genes(
        adata,
        n_top_genes=20,
        flavor="seurat_v3",
        balance_method="none",
        diagnose=False,
    )
    assert seen_hvg_kwargs
    for kw in seen_hvg_kwargs:
        assert "layer" not in kw
        assert "inplace" not in kw
