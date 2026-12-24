# Outputs

## `adata.var`

| Column | Meaning |
|--------|---------|
| `highly_variable` | Unified HVG mask (autonomous base `k` + gated fair markers; used by `sc.tl.pca`, neighbors, Leiden, UMAP, and `subset=True`) |
| `highly_variable_coverage` | Optional separate coverage mask (written only when `HVGOptions(coverage=True)` or `select_coverage_genes` is called) |
| `highly_variable_coverage_added` | Optional boolean mask of genes added by `select_coverage_genes` / `coverage=True` |
| `highly_variable_rank` | Rank among Track A selected genes; **NaN** if not selected |
| `scfair_score` | Score used for global ranking (`uns["scfair"]["hvg"]["scfair_score_note"]` names the statistic, e.g. `variances_norm` for `seurat_v3`). Not a probability. |

Scanpy flavor columns (for example `variances_norm`) may also be present.

## `adata.uns["scfair"]`

Written on every successful call:

```python
h = adata.uns["scfair"]["hvg"]
h["n_top_genes_used"]          # Track A base k
h["n_highly_variable_final"]   # |Track A|
h.get("auto_message")          # One-line summary of Track A + Track B
h.get("prune")                 # Pruning stats (n_pruned, effective_min_z, empirical_null_q95)
h.get("diagnosis")

cov = adata.uns["scfair"]["coverage"]
cov["n_added"]                 # Genes added by Track B beyond Track A
cov["n_total"]                 # |Track B|
cov["min_coverage_before"]     # Worst-cluster marker coverage before Track B
cov["min_coverage_after"]      # Worst-cluster marker coverage after Track B
cov["cluster_summary"]         # HDF5-safe DataFrame: per-cluster coverage & single_batch_only flag
```

`cluster_summary` is stored as a `pandas.DataFrame` (columns: `cluster`,
`n_cells`, `n_batches_supported`, `single_batch_only`, `n_candidates`,
`coverage_before`, `coverage_after`, `n_added`, `deficit_remaining`) so
`adata.write_h5ad(...)` succeeds even when cell-type or batch labels contain
`'/'`.

If a call fails after partial writes, HVG columns are rolled back when
possible and `uns["scfair"]["hvg_failed"]` records the error (cleared on
a subsequent successful call).

## Counts layer

For count-based flavors, scFair prepares a usable raw counts matrix
(typically `layers["counts"]`). It does not overwrite a user counts
layer that disagrees with integer `.X`; staging uses an internal layer
that is removed after the call. Pass `layer=` when you already know
where the counts live.

No second full matrix is stored under `uns["scfair"]["raw_snapshot"]`
unless you pass `options=HVGOptions(store_raw=True)` (or `"ondisk"`).
Use that when `subset=True` and you later need the pre-subset gene
universe.

## Helpers

| Function | Effect |
|----------|--------|
| {func}`scfair.pp.select_coverage_genes` | Builds or refines Track B (`highly_variable_coverage`) on top of any base HVG mask and writes `uns["scfair"]["coverage"]`. |
| {func}`scfair.pp.diagnose_from_labels` | Returns an imbalance report. Does not write to `adata`. |
| {func}`scfair.pp.estimate_n_populations` | Returns a `GranularityEstimate` and stores it under `uns["scfair"]["granularity"]` (override with `key_added=`). |
