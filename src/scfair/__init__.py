"""scFair: geometry-aware HVG selection and fair marker coverage.

Public API:

1. **Unified fair HVG selection** (:func:`~scfair.pp.highly_variable_genes`):
   ``n_top_genes="auto"`` estimates a geometry-aware base size ``k`` from
   multi-seed 3D density structure, and ``balance_method="auto"`` (default)
   augments that base list with up to ``200`` specificity-gated, mito/ribo-free,
   cross-batch-matched markers via ``round_robin`` directly into
   ``adata.var["highly_variable"]``. Explicit modes ``"none"`` (pure ``top-k``),
   ``"deficit"`` (water-filling per-cluster quota), ``"prune"`` (decoy-calibrated
   Moran-Z noise pruning), and ``"append"`` (same-rank ``top-(k+m)``) remain
   available.
2. **Standalone fair marker coverage** (:func:`~scfair.pp.select_coverage_genes`):
   builds a separate superset mask (``adata.var["highly_variable_coverage"]``)
   ensuring every discovered or user-supplied subpopulation retains at least
   ``N`` specific markers — for gene subsetting, reference mapping, scVI, or
   targeted gene panels.
3. **Population count** (:func:`~scfair.pp.estimate_n_populations`): reads a 3D
   density field after ``sc.pp.neighbors``.

Usage::

    import scfair as scf
    scf.pp.highly_variable_genes(adata)  # unified adata.var["highly_variable"]
    # Optional standalone coverage mask on your own clustering:
    # scf.pp.select_coverage_genes(adata, groupby="leiden")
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
