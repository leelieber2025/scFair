# FAQ / Troubleshooting

First call: {doc}`quickstart`. Method: {doc}`user_guide/method`.

## What should I call?

| Goal | Call |
|------|------|
| Default unified fair HVG (autonomous base `k` + gated fair markers) | {func}`scfair.pp.highly_variable_genes` |
| Fixed base `k=2000` + gated fair marker coverage | same, with `n_top_genes=2000` |
| Match scanpy's exact `top-k` gene set | `n_top_genes=2000, balance_method="none"` (and the same `batch_key` if any) |
| Standalone coverage mask after your own clustering | {func}`scfair.pp.select_coverage_genes` |
| How many populations | {func}`scfair.pp.estimate_n_populations` after `sc.pp.neighbors` |
| Imbalance tips from labels | {func}`scfair.pp.diagnose_from_labels` |

## Why does scFair 1.0.1 use a single unified `highly_variable` mask by default?

Starting in **1.0.1**, default `scf.pp.highly_variable_genes(adata)` writes
**one** unified `adata.var["highly_variable"]` mask that works directly with
`sc.tl.pca`, clustering, annotation, and subsetting:

1. **Autonomous geometry-aware base `k` (`n_top_genes="auto"`)** adapts list
   length to the dataset's embedding structure (e.g., `k = 500–1,000` on
   compact, well-separated datasets, `2,000` on standard maps, or
   `2,100–4,000+` on diffuse mixtures) instead of hardcoding `2,000`.
2. **Gated fair marker coverage (`balance_method="auto"`)** adds up to `200`
   cluster-specific markers via `round_robin` directly into
   `adata.var["highly_variable"]`, gated by detection-rate specificity
   (`in ≥ 20%`, `in − out ≥ 10%`, `out ≤ 50%`), `0` mito/ribo added, and
   cross-batch matched consistency.

If you want a **separate** coverage mask (`adata.var["highly_variable_coverage"]`)
on top of a pure or pruned base mask, pass `HVGOptions(coverage=True)` with
`balance_method="none"` / `"prune"`, or call
{func}`scfair.pp.select_coverage_genes`.

## Why is the selected gene count different from 2000 under `n_top_genes="auto"`?

Under `n_top_genes="auto"`, scFair estimates the base size `k` from multi-seed
3D density valleys and cluster stability (`estimate_n_top_structure`), and then
adds up to `200` gated cluster-specific markers (`balance_method="auto"`). As a
result, compact datasets may finish well below `2,000` genes, while diffuse
multi-lineage mixtures may finish above `2,000`.

Check `adata.uns["scfair"]["hvg"]["auto_message"]` for the exact breakdown.
If your protocol requires a fixed base size or an exact total count:

```python
# Fixed base k=2000 + up to 200 gated fair markers
scf.pp.highly_variable_genes(adata, n_top_genes=2000)

# Strictly 2000 genes (exact global top-2000)
scf.pp.highly_variable_genes(adata, n_top_genes=2000, balance_method="none")
```

## What happened to `balance_method="append"` and `balance_method="prune"`?

Both remain available as explicit `balance_method` options:

- `balance_method="append"` keeps global `top-k` and appends `append_budget`
  same-rank genes (`top-(k+m)`). Benchmarks showed blind same-rank extension
  recovers dropped subpopulation markers much less efficiently than gated
  `round_robin` fair coverage.
- `balance_method="prune"` drops unstructured white-noise HVGs using analytical
  kNN Moran's I permutation-null Z-scores calibrated against permuted decoy
  genes (`effective_min_z = max(prune_min_z, empirical_null_q95)`).

## Do I need to cluster first?

No. Default `balance_method="auto"` runs one internal PCA + kNN + Leiden pass
on a temporary copy to score cluster-specific markers. If you already have
clusters (or curated cell-type labels), you can pass them to
`scf.pp.select_coverage_genes(adata, groupby="leiden")`.

## What counts matrix do I need?

Raw **integer** counts in `.X` or `layers["counts"]`. Log-normalized matrices
are the wrong input for `flavor="seurat_v3"`. If integer `.X` and
`layers["counts"]` both exist and disagree, pass `layer=` explicitly; scFair
will not overwrite your layer.

Scaled/centered matrices (containing negative values) without a raw counts
layer cannot be used for Wilcoxon marker ranking — scFair emits a
`UserWarning` and returns 0 added coverage genes instead of failing silently.

## How do I restore counts after `store_raw=True`?

```python
from scfair.pp import HVGOptions

scf.pp.highly_variable_genes(
    adata, options=HVGOptions(store_raw=True), subset=True
)
full = scf.pp.restore_raw_counts(adata, full_genes=True)
scf.pp.restore_raw_counts(adata, inplace=True)  # current genes, into .X
```

If you already stored full counts in `adata.raw` (the usual scanpy pattern)
and did not pass `store_raw=True`, `restore_raw_counts(..., full_genes=True)`
uses that `.raw` matrix. By default, `uns["scfair"]["raw_snapshot"]` is **not**
written.

## Multi-batch data

Pass `batch_key` via {class}`scfair.pp.HVGOptions` (or directly to
{func}`scfair.pp.select_coverage_genes`):

```python
from scfair.pp import HVGOptions

scf.pp.highly_variable_genes(adata, options=HVGOptions(batch_key="batch"))
```

- **Global ranking**: forwarded to scanpy's per-batch HVG merge
  (`highly_variable_nbatches` + median rank).
- **Structure base `k` (`n_top_genes="auto"`)**: estimates density structure
  per batch and takes the median across batches rather than counting
  `cell_type × batch` cores.
- **Fair marker coverage**: matches clusters across batches by marker overlap
  or HVG-centroid correlation; requires passing in both batches when
  `n_batches == 2` and in ≥50% of matched batches when `n_batches >= 3`;
  preserves 1-batch-only clusters and flags them with `single_batch_only=True`
  in `adata.uns["scfair"]["coverage"]["cluster_summary"]`.
- **Explicit pruning (`balance_method="prune"`)**: scores Moran's I per batch,
  combines via `max(Stouffer Z, max Z)`, and calibrates against per-batch
  permuted decoy genes.

This is not embedding-level integration (Harmony / scVI / BBKNN).

## Mitochondrial and ribosomal genes

- **Added fair-coverage markers** (`balance_method="auto"`,
  `select_coverage_genes`, `HVGOptions(coverage=True)`) exclude mitochondrial
  and ribosomal structural proteins by default (`0` mito/ribo added).
- **The base global ranking** leaves them in by default
  (`HVGOptions.filter_mito=False, filter_ribo=False`). Set them to `True` to
  filter the final HVG list. Forced `marker_genes` are never removed.

Naming is inferred from `var_names` (Ensembl `ENSG` / `ENSMUSG`, mito
`MT-` vs `mt-`, ribo casing). Structural proteins match `RPL*` / `RPS*` /
`Rpl*` / `Rps*`, not kinases such as `RPS6KA*`.

```python
from scfair.pp import HVGOptions

scf.pp.highly_variable_genes(
    adata,
    options=HVGOptions(filter_mito=True, filter_ribo=True),
)
```

## Forced markers

With `marker_genes` given, `marker_mode` defaults to `"force"`.
`marker_extra=True` (default) adds them on top of the selected list.

```python
scf.pp.highly_variable_genes(adata, marker_genes=["CD3D", "CD8A"])

# report only; list unchanged
scf.pp.highly_variable_genes(
    adata, marker_genes=["CD3D", "CD8A", "MS4A1"], marker_mode="none"
)
h = adata.uns["scfair"]["hvg"]
h["n_marker_genes"], h["n_marker_genes_already_selected"]
```

`options=HVGOptions(marker_extra=False)` folds markers into the selected budget
and may displace the lowest-ranked selected genes.

## `seurat_v3` failed / fell back to `seurat`

The default flavor needs `scikit-misc`. Install it, or set `strict=True` to
raise. Tiny gene panels can also trigger a fallback before loess crashes.

## `inplace=False` and `subset=True`

`inplace=False` returns a DataFrame, so `subset=True` has nowhere to land and
is ignored (a warning is emitted). When `subset=True` is combined with
`HVGOptions(coverage=True)` under a non-`"auto"` `balance_method`, scFair warns
that genes added only to `highly_variable_coverage` will be dropped by
subsetting to `highly_variable`. Under default `balance_method="auto"`, all
selected genes are already in `highly_variable`, so `subset=True` keeps them.

## How fast is the default mode?

Default `n_top_genes="auto"` runs multi-seed (default 3 seeds) 3D density
structure estimation plus one lightweight PCA + kNN + Leiden pass for fair
marker coverage. For faster exploratory runs:

- Pass `options=HVGOptions(structure_n_seeds=1)` to use a single structure seed.
- Pass a fixed base size `n_top_genes=2000` to skip structure estimation while
  keeping gated fair marker coverage (~1–5 seconds on 5k–15k cells).
- Pass `n_top_genes=2000, balance_method="none"` for pure global `top-k`.

## How many populations without a resolution sweep?

```python
sc.pp.neighbors(adata)
est = scf.pp.estimate_n_populations(adata)
# est.n_populations, est.confidence
```

Needs a neighbor graph, or pass `embedding=`. On well-separated data it tracks
the true count up to about **20 populations**. Stored under
`uns["scfair"]["granularity"]`.

## Version and citation

```python
import scfair as scf
print(scf.__version__)
```

Pin it, for example `scfair==1.0.1`. Cite the
[preprint](https://www.biorxiv.org/content/10.64898/2026.08.08.743679v1)
(doi:[10.64898/2026.08.08.743679](https://doi.org/10.64898/2026.08.08.743679))
and the software record
[10.5281/zenodo.21761251](https://doi.org/10.5281/zenodo.21761251).
BibTeX: {doc}`citation`.
