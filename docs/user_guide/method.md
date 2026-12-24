# How selection works

Global variance-stabilizing HVG rankings (such as `seurat_v3`) provide a strong
backbone for single-cell analysis, but fixing a single habitual cutoff at
`2,000` genes has two well-documented failure modes:

1. **Fixed cardinality (`n = 2,000`) is rarely optimal**: compact,
   well-separated tissues often resolve cleanly with `500–1,000` genes, whereas
   diffuse multi-lineage mixtures benefit from longer lists.
2. **Global variance rankings drop 25–50% of subpopulation markers**: closely
   related sister subtypes and high-abundance lineages lose specific markers
   under a single mean–variance cutoff, and blind same-rank `append` recovers
   them inefficiently.

**scFair 1.0.1** resolves both issues inside a **single unified
`adata.var["highly_variable"]` mask**:

## Default path (`n_top_genes="auto", balance_method="auto"`)

1. **Global ranking**: rank genes with `flavor="seurat_v3"` (or per-batch merge
   when `batch_key` is set). The global rank order is never distorted.
2. **Autonomous geometry-aware base size `k`**: estimate density-valley depth,
   core count, and multi-seed stability on an intermediate embedding
   (`estimate_n_top_structure`) so compact datasets can contract (`k = 500–1,000`)
   while diffuse mixtures expand (`k = 2,100–4,000+`). Pass an explicit integer
   `n_top_genes=2000` to fix `k` and skip structure estimation.
3. **Gated fair marker coverage (`round_robin`, cap `200`)**: build one
   lightweight PCA + kNN + Leiden pass on the base list, score 1-vs-rest
   Wilcoxon markers with detection-rate specificity gates (`in ≥ 20%`,
   `in − out ≥ 10%`, `out ≤ 50%`) and mitochondrial/ribosomal exclusion (`0`
   mito/ribo added), and add up to `200` specific markers via `round_robin`
   directly into `adata.var["highly_variable"]`.
   - With `batch_key`: clusters are matched across batches by marker Jaccard
     (`≥ 0.20`) or HVG-centroid Pearson correlation (`≥ 0.50`); markers must
     pass in `2/2` batches for 2-batch clusters and `≥ ceil(M/2)` for `M ≥ 3`;
     1-batch-only (e.g. donor/disease-specific) clusters are retained and
     flagged `single_batch_only=True` in the HDF5-safe DataFrame
     `adata.uns["scfair"]["coverage"]["cluster_summary"]`.

```python
import scfair as scf

# Default: autonomous geometry-aware k + gated fair marker coverage (single mask)
scf.pp.highly_variable_genes(adata)

# Fixed base k=2000 + gated fair marker coverage
scf.pp.highly_variable_genes(adata, n_top_genes=2000)

# Pure global top-2000 (exact 2000 genes, fastest)
scf.pp.highly_variable_genes(adata, n_top_genes=2000, balance_method="none")

# Standalone coverage mask after your own clustering
scf.pp.select_coverage_genes(adata, groupby="leiden", batch_key="donor")
```

## Explicit `balance_method` options

| `balance_method` | Behavior |
|------------------|----------|
| `"auto"` (default) | Unified single-mask: autonomous base `k` + gated `round_robin` fair markers (cap `200`, `0` mito/ribo) |
| `"none"` | Pure global `top-k` (exact length, fastest path) |
| `"deficit"` | Water-filling max-min per-cluster marker quota (`HVGOptions.deficit_quota`, default `25`) |
| `"prune"` | Decoy-null calibrated Moran-Z noise pruning (`effective_min_z = max(prune_min_z, empirical_null_q95)`) |
| `"append"` | Same-rank `top-(k+m)` tail extension (legacy compatibility) |

## Markers

`marker_genes` with `marker_mode="force"` forces user-specified genes into
`adata.var["highly_variable"]`.
