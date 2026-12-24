# User Guide

```python
import scfair as scf
from scfair.pp import HVGOptions

scf.pp.highly_variable_genes(adata)
# scf.pp.highly_variable_genes(adata, n_top_genes=2000)
# scf.pp.highly_variable_genes(adata, n_top_genes=2000, balance_method="none")
# scf.pp.highly_variable_genes(adata, options=HVGOptions(batch_key="batch"))
# scf.pp.select_coverage_genes(adata, groupby="leiden", batch_key="batch")
```

Raw integer counts in `.X` or `layers["counts"]`. Default `scFair` writes a
single unified `adata.var["highly_variable"]` mask ready for `sc.tl.pca`,
clustering, annotation, and subsetting.

| Topic | Page |
|-------|------|
| Geometry-aware base `k` and gated fair marker coverage | {doc}`method` |
| Arguments and `HVGOptions` | {doc}`parameters` |
| Columns on `var` / keys in `uns` | {doc}`outputs` |

| Default | Meaning |
|---------|---------|
| `n_top_genes="auto"` | Geometry-aware multi-seed density-valley base size `k` (e.g. `500–1,000` on compact datasets, `2,000` on standard maps, `2,100–4,000+` on diffuse mixtures). Pass an integer (e.g. `2000`) to skip structure estimation. |
| `balance_method="auto"` | Unified single-mask fair selection: adds up to `200` specificity-gated, mito/ribo-free, cross-batch-matched markers via `round_robin` directly into `highly_variable`. |
| Scanpy-sized list | `n_top_genes=2000, balance_method="none"` |

```{toctree}
:maxdepth: 2

method
parameters
outputs
```
