# Quickstart

```bash
pip install scfair
```

```python
import scanpy as sc
import scfair as scf

scf.pp.highly_variable_genes(adata)  # writes unified adata.var["highly_variable"]

sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.tl.pca(adata)
sc.pp.neighbors(adata)
sc.tl.leiden(adata, flavor="igraph", n_iterations=2, directed=False)
```

The default `flavor="seurat_v3"` requires **raw integer counts** in `.X` or
`layers["counts"]`. Pass `layer=` if they live somewhere else. The
`flavor="seurat"` and `flavor="cell_ranger"` methods instead expect
log-transformed data, as they do in Scanpy.

```python
print("Selected HVGs:", int(adata.var["highly_variable"].sum()), "genes")
print(adata.uns["scfair"]["hvg"].get("auto_message"))
print(adata.uns["scfair"]["coverage"]["cluster_summary"].head())
```

Default path (`n_top_genes="auto", balance_method="auto"`):
1. Estimates an autonomous geometry-aware base list size `k` from multi-seed
   3D density valleys and cluster stability (instead of hardcoding `2,000`).
2. Augments that base list with up to `200` cluster-specific markers via gated
   `round_robin` (`in ≥ 20%`, `diff ≥ 10%`, `out ≤ 50%`, `0` mito/ribo added,
   cross-batch matched) directly into `adata.var["highly_variable"]`.

```python
# Fixed base k=2000 + gated fair marker coverage (faster; skips 3-seed auto k)
scf.pp.highly_variable_genes(adata, n_top_genes=2000)

# Exact global top-2000 (fastest; no fair marker additions)
scf.pp.highly_variable_genes(adata, n_top_genes=2000, balance_method="none")

# Batch-aware unified selection (per-batch structure + matched cross-batch markers)
from scfair.pp import HVGOptions
scf.pp.highly_variable_genes(
    adata,
    options=HVGOptions(batch_key="batch"),
)

# Standalone coverage mask after your own clustering
scf.pp.select_coverage_genes(adata, groupby="leiden", batch_key="batch")
```

## Written to `adata`

| Location | Meaning |
|----------|---------|
| `var["highly_variable"]` | Unified HVG mask (autonomous base `k` + gated fair markers) |
| `var["highly_variable_rank"]` | Rank among selected genes; NaN otherwise |
| `var["scfair_score"]` | Score used for global ranking |
| `uns["scfair"]["hvg"]` | Resolved options, structure `auto_n`, diagnosis, `auto_message` |
| `uns["scfair"]["coverage"]["cluster_summary"]` | Per-cluster marker coverage audit `DataFrame` (HDF5-safe) |

More knobs: {doc}`user_guide/parameters`. Worked examples: {doc}`tutorials/index`.
