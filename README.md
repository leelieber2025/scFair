# scFair

[![PyPI version](https://img.shields.io/pypi/v/scfair.svg)](https://pypi.org/project/scfair/)
[![PyPI downloads](https://img.shields.io/pepy/dt/scfair.svg?label=PyPI%20downloads)](https://pepy.tech/project/scfair)
[![Bioconda](https://img.shields.io/conda/vn/bioconda/scfair.svg)](https://anaconda.org/bioconda/scfair)
[![Bioconda downloads](https://img.shields.io/conda/dn/bioconda/scfair.svg?label=Bioconda%20downloads)](https://anaconda.org/bioconda/scfair)
[![Total downloads](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/leelieber2025/scFair/badges/downloads.json)](https://github.com/leelieber2025/scFair/blob/badges/history.json)
[![Python versions](https://img.shields.io/pypi/pyversions/scfair.svg)](https://pypi.org/project/scfair/)
[![Documentation Status](https://readthedocs.org/projects/scfair/badge/?version=latest)](https://scfair.readthedocs.io/en/latest/?badge=latest)
[![CI](https://github.com/leelieber2025/scFair/actions/workflows/tests.yml/badge.svg)](https://github.com/leelieber2025/scFair/actions/workflows/tests.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21761251.svg)](https://doi.org/10.5281/zenodo.21761251)
[![bioRxiv](https://img.shields.io/badge/bioRxiv-preprint-b31b1b)](https://www.biorxiv.org/content/10.64898/2026.08.08.743679v1)

**scFair** provides **dual-track highly variable gene (HVG) selection** for
single-cell RNA-seq in a single call, separating clean PCA/clustering geometry
from fair subpopulation marker coverage:

| Track | `adata.var` column | What scFair does |
|-------|--------------------|------------------|
| **Track A: PCA / clustering HVGs** | `highly_variable` *(Scanpy default)* | Default **`n_top_genes="auto", balance_method="auto"`** runs a single lightweight PCA+kNN pass and conservatively prunes unstructured white-noise HVGs using empirical decoy-null calibrated Moran's I Z-scores (`max(2.0, null_q95)`, max 30% pruned). Pass an integer (e.g. `n_top_genes=2000`) to strictly lock the Track A count. |
| **Track B: Fair marker coverage** | `highly_variable_coverage` *(superset of Track A)* | Computed in the same pass (or standalone via `scf.pp.select_coverage_genes`). Uses water-filling max-min quotas with detection-rate (`in ≥ 20%`, `diff ≥ 10%`, `out ≤ 50%`), mito/ribo exclusion, and cross-batch matched consistency to retain specific markers for every discovered subpopulation without distorting PCA. |

Explicit `balance_method` modes remain available: `"auto"` (default dual-track),
`"none"` (pure top-`k`), `"prune"` (Moran-Z noise pruning), `"deficit"`
(per-cluster quota inside Track A), and `"append"` (same-rank `top-(k+m)`).
Use `n_top_genes="structure"` for the 3D-density structure estimator.

Optional: **`estimate_n_populations`** counts populations from a 3D density
field after `sc.pp.neighbors`. It works best on well-separated data with up to
about 20 populations.

Docs: [Read the Docs](https://scfair.readthedocs.io/en/latest/).

## What you need

- Python 3.10+ (tested 3.10–3.12)
- For the default `seurat_v3` flavor, an AnnData object with raw integer counts
  in `.X` or `layers["counts"]`

## Install

```bash
pip install scfair
# or: conda install -c conda-forge -c bioconda scfair
```

Details: [installation guide](https://scfair.readthedocs.io/en/latest/installation.html).

## First run

```python
import scanpy as sc
import scfair as scf

# the default seurat_v3 flavor expects raw integer counts
# in .X or layers["counts"]
scf.pp.highly_variable_genes(adata)
# annotates adata.var["highly_variable"]; keep the full gene matrix
# (scanpy PCA uses that mask by default — no manual subset step)

sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
sc.tl.pca(adata)
sc.pp.neighbors(adata)
sc.tl.leiden(adata, flavor="igraph", n_iterations=2, directed=False)
```

Default path: single-pass dual-track **`auto`** (writes both
`adata.var["highly_variable"]` for PCA/clustering and
`adata.var["highly_variable_coverage"]` for fair marker coverage, plus an
HDF5-safe per-cluster audit table in
`adata.uns["scfair"]["coverage"]["cluster_summary"]`). Read
`adata.uns["scfair"]["hvg"]["auto_message"]` for a one-line summary.

Locked Track A length (strictly returns 2000 genes in `highly_variable` plus
Track B coverage):

```python
scf.pp.highly_variable_genes(adata, n_top_genes=2000)
```

Pure top-`k` (no pruning, no coverage track):

```python
scf.pp.highly_variable_genes(adata, n_top_genes=2000, balance_method="none")
```

Standalone Track B coverage after your own clustering (e.g. Leiden):

```python
scf.pp.select_coverage_genes(adata, groupby="leiden", batch_key="donor")
```

Population count after neighbors:

```python
sc.pp.neighbors(adata)
est = scf.pp.estimate_n_populations(adata)
print(est.n_populations, est.confidence)
```

## Status

**1.0.0rc1.** Import as `import scfair as scf` and use names in
`scfair.__all__` and `scf.pp`. See the
[API reference](https://scfair.readthedocs.io/en/latest/api/index.html).

## Next steps

1. [Installation](https://scfair.readthedocs.io/en/latest/installation.html)
2. [Quickstart](https://scfair.readthedocs.io/en/latest/quickstart.html)
3. [Tutorials](https://scfair.readthedocs.io/en/latest/tutorials/index.html)
4. [FAQ](https://scfair.readthedocs.io/en/latest/faq.html) if something looks off

## Citation

If you use scFair in published work, please cite the preprint:

> Zhao Li, Aaron James, Shengxuan Li.  
> scFair: Geometry-Aware Gene Budgets and Same-Rank Extension for Highly Variable Gene Selection.  
> *bioRxiv* (2026). https://doi.org/10.64898/2026.08.08.743679

```bibtex
@article{li2026scfair,
  title   = {scFair: Geometry-Aware Gene Budgets and Same-Rank Extension for Highly Variable Gene Selection},
  author  = {Li, Zhao and James, Aaron and Li, Shengxuan},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.08.08.743679},
  url     = {https://www.biorxiv.org/content/10.64898/2026.08.08.743679v1},
}
```

For the software record, cite the [Zenodo DOI](https://doi.org/10.5281/zenodo.21761251).
Pin the package version used in the analysis, for example `scfair==1.0.0`.
See `CITATION.cff`.

## License

Software: [Apache License 2.0](LICENSE).

## Author

**Zhao Li (李钊)**  
Email: [leelieber@gmail.com](mailto:leelieber@gmail.com)
