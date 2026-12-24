# Quickstart

```bash
pip install scfair
```

```python
import scanpy as sc
import scfair as scf

scf.pp.highly_variable_genes(adata)

sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.tl.pca(adata)  # uses Track A: adata.var["highly_variable"]
sc.pp.neighbors(adata)
sc.tl.leiden(adata, flavor="igraph", n_iterations=2, directed=False)
```

The default `flavor="seurat_v3"` requires **raw integer counts** in `.X` or
`layers["counts"]`. Pass `layer=` if they live somewhere else. The
`flavor="seurat"` and `flavor="cell_ranger"` methods instead expect
log-transformed data, as they do in Scanpy. Do not subset to HVGs before PCA;
`sc.tl.pca` uses `var["highly_variable"]`. If you do subset for downstream
annotation, scVI, or targeted panels, use Track B
`adata.var["highly_variable_coverage"]`.

```python
print("Track A (PCA):", int(adata.var["highly_variable"].sum()), "genes")
print("Track B (coverage):", int(adata.var["highly_variable_coverage"].sum()), "genes")
print(adata.uns["scfair"]["hvg"].get("auto_message"))
print(adata.uns["scfair"]["coverage"]["cluster_summary"].head())
```

Default path (`n_top_genes="auto", balance_method="auto"`): ranks genes with
`flavor="seurat_v3"`, runs **one** lightweight PCA + kNN pass to conservatively
prune unstructured white-noise HVGs from Track A (calibrated against permuted
decoy genes), and reuses that same graph to build Track B
(`highly_variable_coverage`) with water-filling per-cluster marker quotas,
detection-rate specificity gates, and mito/ribo exclusion.

```python
# Protocol-fixed Track A (strictly 2000 genes) + Track B coverage
scf.pp.highly_variable_genes(adata, n_top_genes=2000)

# Exact global top-2000 (fastest; no pruning, no coverage track)
scf.pp.highly_variable_genes(adata, n_top_genes=2000, balance_method="none")

# Batch-aware dual-track (per-batch pruning + matched cross-batch coverage)
from scfair.pp import HVGOptions
scf.pp.highly_variable_genes(
    adata,
    options=HVGOptions(batch_key="batch"),
)

# Standalone Track B after your own clustering
scf.pp.select_coverage_genes(adata, groupby="leiden", batch_key="batch")
```

## Written to `adata`

| Location | Meaning |
|----------|---------|
| `var["highly_variable"]` | Track A mask (for PCA / neighbors / clustering) |
| `var["highly_variable_coverage"]` | Track B fair marker-coverage superset mask |
| `var["highly_variable_coverage_added"]` | Genes added by Track B beyond Track A |
| `var["highly_variable_rank"]` | Rank among Track A selected genes; NaN otherwise |
| `var["scfair_score"]` | Score used for global ranking |
| `uns["scfair"]["hvg"]` | Resolved options, pruning stats, diagnosis, `auto_message` |
| `uns["scfair"]["coverage"]["cluster_summary"]` | Per-cluster coverage audit `DataFrame` (HDF5-safe) |

## Optional helpers

These do not change the gene list.

```python
scf.pp.diagnose_from_labels(adata.obs["cell_type"])

sc.pp.neighbors(adata)
est = scf.pp.estimate_n_populations(adata)
est.n_populations, est.confidence
```

More knobs: {doc}`user_guide/parameters`. Worked examples: {doc}`tutorials/index`.
