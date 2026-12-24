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

**scFair** provides **geometry-aware, fair highly variable gene (HVG) selection**
for single-cell RNA-seq in a single unified `adata.var["highly_variable"]` mask:

1. **Autonomous geometry-aware base size `k` (`n_top_genes="auto"`)**: estimates
   how many genes the dataset's embedding structure actually requires from
   multi-seed 3D density valleys and cluster stability (e.g., `k = 500–1,000` on
   compact datasets, `2,000` on standard maps, or `2,100–4,000+` on diffuse
   mixtures) instead of hardcoding `2,000`.
2. **Gated fair marker coverage (`balance_method="auto"` default)**: adds up to
   `200` cluster-specific markers via `round_robin` directly into
   `adata.var["highly_variable"]`, gated by detection-rate specificity
   (`in ≥ 20%`, `diff ≥ 10%`, `out ≤ 50%`), mitochondrial/ribosomal exclusion
   (`0` mito/ribo added), and cross-batch matched consistency, with an HDF5-safe
   audit table in `adata.uns["scfair"]["coverage"]["cluster_summary"]`.

Explicit `balance_method` modes remain available: `"auto"` (default unified
fair coverage), `"none"` (pure top-`k`), `"deficit"` (water-filling per-cluster
quota), `"prune"` (decoy-calibrated Moran-Z noise pruning), and `"append"`
(same-rank `top-(k+m)`). Pass `HVGOptions(coverage=True)` or call
`scf.pp.select_coverage_genes` to build a separate `highly_variable_coverage`
mask.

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

Default path: unified **`auto`** (autonomous geometry-aware base `k` + gated
fair marker coverage written directly into `adata.var["highly_variable"]`, plus
an HDF5-safe per-cluster audit table in
`adata.uns["scfair"]["coverage"]["cluster_summary"]`). Read
`adata.uns["scfair"]["hvg"]["auto_message"]` for a one-line summary.

Locked base `k` (2000 base genes + up to 200 gated specific markers):

```python
scf.pp.highly_variable_genes(adata, n_top_genes=2000)
```

Pure top-`k` (exact 2000 genes, no fair marker additions):

```python
scf.pp.highly_variable_genes(adata, n_top_genes=2000, balance_method="none")
```

Standalone coverage mask after your own clustering (e.g. Leiden):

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

**1.0.1.** Import as `import scfair as scf` and use names in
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
