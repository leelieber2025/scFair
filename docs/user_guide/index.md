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

Raw integer counts in `.X` or `layers["counts"]`. Keep the full gene
matrix; `sc.tl.pca` uses `var["highly_variable"]` (Track A), while
annotation, subsetting, and panel design can use
`var["highly_variable_coverage"]` (Track B).

| Topic | Page |
|-------|------|
| Dual-track design, decoy-calibrated pruning, and marker coverage | {doc}`method` |
| Arguments and `HVGOptions` | {doc}`parameters` |
| Columns on `var` / keys in `uns` | {doc}`outputs` |

| Default | Meaning |
|---------|---------|
| `n_top_genes="auto"` | Conservatively prunes unstructured noise HVGs from Track A (decoy-calibrated Moran Z, max 30% pruned, floor 1000). Pass an integer (e.g. `2000`) to lock Track A to that exact count. |
| `balance_method="auto"` | Single-pass dual-track: Track A (`highly_variable`) + Track B (`highly_variable_coverage`). |
| `HVGOptions.coverage_quota` | Target specific markers per cluster in Track B (default `35`, pool `50`, cap `500`). |
| Scanpy-sized list | `n_top_genes=2000, balance_method="none"` |

```{toctree}
:maxdepth: 2

method
parameters
outputs
```
