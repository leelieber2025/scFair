# How selection works

Global variance-stabilizing HVG rankings (such as `seurat_v3`) provide a strong
backbone for PCA and clustering, but suffer from two practical issues:

1. **Unstructured noise genes** inside a fixed `top-2000` list carry high
   marginal variance without local manifold structure (`Moran Z < 2`).
2. **Closely related sister subtypes and high-abundance lineages** frequently
   lose 30–50% of their specific markers under a single global mean-variance
   cutoff — yet forcing hundreds of extra marker genes directly into unscaled
   PCA can distort global clustering.

**scFair 1.0** resolves this tension with a **single-pass dual-track design**:

| Track | `adata.var` column | Role |
|-------|--------------------|------|
| **Track A** | `highly_variable` | Clean variance spectrum for `sc.tl.pca`, `sc.pp.neighbors`, Leiden, and UMAP |
| **Track B** | `highly_variable_coverage` | Superset mask targeting fair specific-marker coverage across every discovered subpopulation (for subsetting, annotation, scVI, reference mapping, or targeted gene panels) |

## Default path (`n_top_genes="auto", balance_method="auto"`)

1. Rank all genes globally (`flavor="seurat_v3"`, or per-batch merge when `batch_key` is set).
2. Build **one** lightweight PCA + kNN graph on the base candidate set (or per-batch graphs when `batch_key` is set).
3. **Track A (`highly_variable`)**:
   - When `n_top_genes="auto"`: compute analytical Cliff-Ord Moran's I permutation-null Z-scores on the kNN graph, calibrate the threshold against up to 200 permuted decoy genes (`effective_min_z = max(min_z, empirical_null_q95)`), and conservatively prune pure white-noise HVGs (capped at 30% pruned, floor 1000). With `batch_key`, combines per-batch Z-scores using `max(Stouffer Z, max Z)` for both real genes and per-batch decoys so donor-restricted cell types are preserved without multi-batch threshold loosening.
   - When `n_top_genes` is a fixed integer (e.g. `2000`): Track A strictly keeps the exact requested count (no pruning).
4. **Track B (`highly_variable_coverage`)**:
   - Reuses the exact same kNN graph to run Leiden and 1-vs-rest Wilcoxon marker scoring with detection-rate specificity gates (`in_pct >= 20%`, `in_pct - out_pct >= 10%`, `out_pct <= 50%`), mitochondrial/ribosomal exclusion, and water-filling max-min quota selection.
   - With `batch_key`: matches clusters across batches by marker overlap; requires passing in both batches for 2-batch clusters and ≥50% of matched batches for ≥3-batch clusters; preserves 1-batch-only (e.g. donor/disease-specific) clusters and flags them with `single_batch_only=True` in `adata.uns["scfair"]["coverage"]["cluster_summary"]`.

```python
import scfair as scf

# Default: single-pass dual-track (Track A + Track B)
scf.pp.highly_variable_genes(adata)

# Locked Track A length (strictly 2000 genes in highly_variable + Track B coverage)
scf.pp.highly_variable_genes(adata, n_top_genes=2000)

# Pure top-k (no pruning, no coverage track)
scf.pp.highly_variable_genes(adata, n_top_genes=2000, balance_method="none")

# Standalone Track B after your own clustering
scf.pp.select_coverage_genes(adata, groupby="leiden", batch_key="donor")
```

## Explicit `balance_method` options

| `balance_method` | Behavior |
|------------------|----------|
| `"auto"` (default) | Single-pass dual-track: conservative noise pruning on Track A (when `n_top_genes="auto"`) + fair coverage on Track B |
| `"none"` | Pure global `top-k` (fastest path) |
| `"prune"` | Explicit Moran-Z noise pruning (`HVGOptions.prune_min_z`, default `3.0`) |
| `"deficit"` | Water-filling per-cluster marker quota applied directly to Track A |
| `"append"` | Same-rank `top-(k+m)` tail extension (legacy compatibility) |

## Structure auto-`k` (`n_top_genes="structure"`)

The multi-seed 3D-density valley estimator remains available via
`n_top_genes="structure"` (with `mode` and `HVGOptions.structure_n_seeds`).
For most workflows, the default single-pass `n_top_genes="auto"` is 4–10× faster
and avoids over-shrinking or falling back to fixed `2000`.

## Markers

`marker_genes` with `marker_mode="force"` forces user-specified genes into
Track A (`highly_variable`) and Track B (`highly_variable_coverage`).
