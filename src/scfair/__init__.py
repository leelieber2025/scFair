"""scFair: dual-track geometry-aware HVG selection and fair marker coverage.

Public API:

1. **Track A — PCA / clustering HVGs** (:func:`~scfair.pp.highly_variable_genes`):
   ``n_top_genes="auto"`` estimates a geometry-aware base size ``k`` from
   multi-seed 3D density structure. ``balance_method`` supports ``"append"``
   (same-rank ``top-(k+m)``), ``"deficit"`` (per-cluster minimum marker quota,
   topping up only under-represented clusters), and ``"none"`` (pure ``top-k``).
2. **Track B — Fair marker coverage** (:func:`~scfair.pp.select_coverage_genes`):
   builds a superset mask (``adata.var["highly_variable_coverage"]``) ensuring
   every discovered subpopulation retains at least ``N`` specific markers —
   for gene subsetting, reference mapping, scVI, or targeted gene panels —
   without distorting the PCA mask.
3. **Population count** (:func:`~scfair.pp.estimate_n_populations`): reads a 3D
   density field after ``sc.pp.neighbors``.

Usage::

    import scfair as scf
    scf.pp.highly_variable_genes(adata)  # Track A: adata.var["highly_variable"]
    scf.pp.select_coverage_genes(adata)  # Track B: adata.var["highly_variable_coverage"]
    # Or Track A with per-cluster deficit top-up:
    # scf.pp.highly_variable_genes(adata, balance_method="deficit")
"""

from . import pp
from ._version import __version__
from .pp import (
    HVGOptions,
    diagnose_from_labels,
    estimate_n_populations,
    highly_variable_genes,
    restore_raw_counts,
    select_coverage_genes,
)

__all__ = [
    "__version__",
    "pp",
    "highly_variable_genes",
    "select_coverage_genes",
    "HVGOptions",
    "diagnose_from_labels",
    "estimate_n_populations",
    "restore_raw_counts",
]
