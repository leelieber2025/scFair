# Parameters

Main arguments of {func}`scfair.pp.highly_variable_genes` and
{func}`scfair.pp.select_coverage_genes`. Signatures: {doc}`../api/index`.

## Core arguments (`highly_variable_genes`)

| Parameter | Default | Notes |
|-----------|---------|-------|
| `n_top_genes` | `"auto"` | `"auto"` (or `"structure"`) estimates a geometry-aware base size `k` from multi-seed 3D density valleys and stability. Pass an `int` (e.g. `2000`) to fix the base size and skip structure estimation. |
| `flavor` | `"seurat_v3"` | Global ranking; same family as scanpy (`"seurat_v3"`, `"seurat_v3_paper"`, `"seurat"`, `"cell_ranger"`, `"pearson_residuals"`) |
| `layer` | `None` | Counts layer. Default uses existing `layers["counts"]` or stages counts internally (`store_raw=True` writes `layers["counts"]`) |
| `balance_method` | `"auto"` | `"auto"` (unified single-mask: base `k` + gated `round_robin` fair markers up to `200`), `"none"` (exact global `top-k`), `"deficit"` (water-filling quota), `"prune"` (decoy-calibrated Moran-Z pruning), or `"append"` (legacy same-rank `top-(k+m)` tail) |
| `mode` | `"auto"` | Preset steering structure auto-`k` floors (`"auto"`, `"compact"`, `"balanced"`, `"fine"`) |
| `marker_genes` / `marker_mode` | `None` | Optional forced markers (included in `highly_variable`, and in `highly_variable_coverage` if enabled) |
| `diagnose` | `True` | Tips in `uns`; does not change the gene list |
| `strict` | `False` | Raise instead of falling back |
| `progress` | `None` | Stage messages on stderr (`None` auto-enables on large runs and auto-`n` with `n_obs >= 1000`) |
| `random_state` | `0` | Seed for structure estimation, PCA/kNN/Leiden, and decoy permutation null |
| `inplace` | `True` | Write into `adata` |
| `subset` | `False` | Subset genes to `highly_variable` after selection (warns if optional `coverage=True` genes in `highly_variable_coverage` would be dropped) |
| `options` | `None` | An {class}`scfair.pp.HVGOptions` instance |

## `HVGOptions`

Secondary knobs live here so the top-level signature stays short.
Pass an instance, not a dict.

```python
from scfair.pp import HVGOptions
import scfair as scf

scf.pp.highly_variable_genes(
    adata,
    options=HVGOptions(batch_key="batch", coverage_max_added=250),
)
```

### Fair marker coverage & explicit pruning options

| Field | Default | Role |
|-------|---------|------|
| `coverage_method` | `"round_robin"` | Fair marker allocation rule for `"auto"` / `coverage=True`: `"round_robin"` (default), `"deficit"` (water-filling max-min quota), or `"strict"`. |
| `coverage_contrast` | `"rest"` | Marker contrast: `"rest"`, `"nearest"` (nearest sister cluster on the kNN graph), or `"both"`. |
| `coverage_quota` | `35` | Target number of specific markers per cluster when `coverage_method` is `"deficit"` or `"strict"` (from a pool of 50). |
| `coverage_max_added` | `200` | Maximum specific markers added beyond base `k` (`None` for uncapped). |
| `coverage` | `False` | Also compute a separate `highly_variable_coverage` mask when `balance_method` is `"none"`, `"prune"`, `"deficit"`, or `"append"` (under `"auto"`, fair markers are written directly into `highly_variable`). |
| `prune_min_z` | `None` | Minimum Moran's I Z-score floor for `balance_method="prune"` (default `3.0`). Effective threshold is `max(prune_min_z, empirical_null_q95)` from permuted decoy genes. |
| `prune_min_genes` | `None` | Minimum genes retained after pruning when `balance_method="prune"` (default `500`). |

### Structure auto-`k`, batch, filtering, and general options

| Field | Default | Role |
|-------|---------|------|
| `n_top_min` / `n_top_max` | `500` / `5000` | Bounds for autonomous structure `k` when `n_top_genes="auto"` (or `"structure"`). |
| `structure_n_seeds` | `None` | Number of multi-seed structure passes (`None` → `3`; set `1` for a faster exploratory pass). |
| `label_key` | `None` | Optional `obs` column providing known population count (`n_types`) to the structure estimator. |
| `batch_key` | `None` | `obs` column for scanpy per-batch HVG merge, per-batch structure estimation, cross-batch matched fair coverage, and per-batch decoy-calibrated pruning (`balance_method="prune"`). |
| `filter_mito` / `filter_ribo` | `False` | Drop MT / ribosomal structural proteins from the final HVG set (newly added fair coverage markers always exclude mito/ribo by default). |
| `gene_nomenclature` | `None` | `None` → infer `human` / `mouse` / `mixed` / `unknown` from gene names. |
| `marker_extra` | `True` | Add forced `marker_genes` on top of the selected count (`False` folds them into `n_top_genes`). |
| `store_raw` | `False` | Keep a full raw-count sidecar in `uns["scfair"]["raw_snapshot"]` (`True` = inline; `"ondisk"` needs `snapshot_path`). |
| `deficit_*` | `25 / 50 / ...` | Thresholds for `balance_method="deficit"` (`deficit_quota`, `deficit_pool`, `deficit_min_logfc`, `deficit_max_padj`, `deficit_min_in_pct`, `deficit_min_pct_diff`, `deficit_max_out_pct`, `deficit_min_cells`, `deficit_max_added`). Detection-rate gates (`deficit_min_in_pct`, `deficit_min_pct_diff`, `deficit_max_out_pct`, `deficit_pool`, `deficit_min_logfc`, `deficit_max_padj`, `deficit_min_cells`) are also shared by `"auto"` fair coverage. |
| `append_budget` | `None` | Tail length used **only** when `balance_method="append"` (warns if set under other modes). |

### `batch_key`

Forwarded to `scanpy.pp.highly_variable_genes` for global ranking, and also
used by scFair's structure and fair-coverage stages:

- **Structure base `k` (`n_top_genes="auto"`)**: estimates density structure
  per batch and takes the median across batches instead of counting
  `cell_type × batch` cores.
- **Fair marker coverage (`balance_method="auto"` / `select_coverage_genes`)**:
  matches clusters across batches by marker Jaccard (`≥ 0.20`) or HVG-centroid
  correlation (`≥ 0.50`); requires passing in both batches for 2-batch clusters
  and ≥50% of matched batches for ≥3-batch clusters; preserves 1-batch-only
  clusters with `single_batch_only=True` in `cluster_summary`.
- **Noise pruning (`balance_method="prune"`)**: computes Moran's I Z-scores
  per batch, combines them via `max(Stouffer Z, max Z)`, and calibrates the
  threshold against per-batch permuted decoy genes so donor-restricted cell
  types are preserved without letting noise accumulate as batch count grows.

This is not embedding-level integration (Harmony / scVI / BBKNN).

```python
scf.pp.highly_variable_genes(
    adata,
    options=HVGOptions(batch_key="batch"),
)
```

Resolved value: `adata.uns["scfair"]["hvg"]["batch_key"]`.

### `marker_genes`

With markers given, `marker_mode` defaults to `"force"`:

```python
scf.pp.highly_variable_genes(adata, marker_genes=["CD3D", "CD8A"])
```

Forced markers are added to `adata.var["highly_variable"]`
(`marker_extra=True`), and are preserved if a separate coverage mask is also
built. `marker_mode="none"` leaves the list alone and records how many
candidates were already selected. See {doc}`../faq`.

## Recipes

```python
# Default unified single-mask (autonomous structure k + gated fair coverage)
scf.pp.highly_variable_genes(adata)

# Fixed base k=2000 + gated fair marker coverage (skips 3-seed auto k)
scf.pp.highly_variable_genes(adata, n_top_genes=2000)

# Pure global top-2000 (exact 2000 genes, fastest)
scf.pp.highly_variable_genes(adata, n_top_genes=2000, balance_method="none")

# Batch-aware unified selection with a larger coverage cap
scf.pp.highly_variable_genes(
    adata,
    options=HVGOptions(batch_key="batch", coverage_max_added=300),
)

# Standalone coverage mask on your own clusters
scf.pp.select_coverage_genes(
    adata,
    groupby="leiden",
    batch_key="batch",
    contrast="both",
    min_markers_per_cluster=35,
)
```
