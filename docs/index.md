# scFair Documentation

[![PyPI version](https://img.shields.io/pypi/v/scfair.svg)](https://pypi.org/project/scfair/)
[![PyPI downloads](https://img.shields.io/pepy/dt/scfair.svg?label=PyPI%20downloads)](https://pepy.tech/project/scfair)
[![Bioconda](https://img.shields.io/conda/vn/bioconda/scfair.svg)](https://anaconda.org/bioconda/scfair)
[![Bioconda downloads](https://img.shields.io/conda/dn/bioconda/scfair.svg?label=Bioconda%20downloads)](https://anaconda.org/bioconda/scfair)
[![Total downloads](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/leelieber2025/scFair/badges/downloads.json)](https://github.com/leelieber2025/scFair/blob/badges/history.json)
[![Python versions](https://img.shields.io/pypi/pyversions/scfair.svg)](https://pypi.org/project/scfair/)
[![CI](https://github.com/leelieber2025/scFair/actions/workflows/tests.yml/badge.svg)](https://github.com/leelieber2025/scFair/actions/workflows/tests.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](https://github.com/leelieber2025/scFair/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21761251.svg)](https://doi.org/10.5281/zenodo.21761251)
[![bioRxiv](https://img.shields.io/badge/bioRxiv-preprint-b31b1b)](https://www.biorxiv.org/content/10.64898/2026.08.08.743679v1)

scFair selects highly variable genes for scRNA-seq using a **single-pass
dual-track architecture**:

- **Track A (`adata.var["highly_variable"]`)**: a clean variance spectrum for
  PCA, neighbors, Leiden, and UMAP (conservatively pruning unstructured
  white-noise HVGs when `n_top_genes="auto"`, or strictly preserving the exact
  count when `n_top_genes` is an integer).
- **Track B (`adata.var["highly_variable_coverage"]`)**: a fair marker-coverage
  superset targeting specific markers across every discovered subpopulation
  (for subsetting, annotation, scVI, reference mapping, or gene panels).

```python
import scfair as scf

scf.pp.highly_variable_genes(adata)
# Writes both:
#   adata.var["highly_variable"]          (Track A: PCA & clustering)
#   adata.var["highly_variable_coverage"] (Track B: fair marker coverage)
```

Raw integer counts belong in `.X` or `layers["counts"]`. Leave the gene
axis intact; `sc.tl.pca` reads `var["highly_variable"]`.

| If you need | Pass |
|-------------|------|
| Protocol-fixed Track A length + Track B coverage | `n_top_genes=2000` |
| Pure global `top-k` (no pruning, no coverage) | `n_top_genes=2000, balance_method="none"` |
| Standalone Track B after your own clustering | {func}`scfair.pp.select_coverage_genes` |
| A label-free population count | {func}`scfair.pp.estimate_n_populations` after `sc.pp.neighbors` |

Read {doc}`user_guide/method` for the dual-track design, empirical decoy-null
pruning, and water-filling marker coverage.

| Page | Contents |
|------|----------|
| {doc}`installation` · {doc}`quickstart` | Install and a first call |
| {doc}`tutorials/pbmc3k_first_analysis` | PBMC 3k: QC → HVG → Leiden / UMAP |
| {doc}`tutorials/pbmc10k_hvg_compare` | PBMC 10k: top-2000 vs scFair 1.0 dual-track |
| {doc}`user_guide/index` | Method, parameters, outputs |
| {doc}`api/index` | Signatures |
| {doc}`faq` | Troubleshooting |
| {doc}`citation` | Preprint and software DOI |

## Citation

Li, James & Li, 2026.
[bioRxiv 10.64898/2026.08.08.743679](https://doi.org/10.64898/2026.08.08.743679).
BibTeX: {doc}`citation`.

## Author

**Zhao Li (李钊)**
[leelieber@gmail.com](mailto:leelieber@gmail.com)

```{toctree}
:maxdepth: 2
:hidden:

installation
quickstart
user_guide/index
tutorials/index
api/index
faq
citation
changelog
license
```
