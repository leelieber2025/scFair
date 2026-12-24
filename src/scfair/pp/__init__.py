"""Preprocessing for scFair.

Public API
----------
- :func:`highly_variable_genes` — unified geometry-aware HVG selection with gated fair marker coverage.
- :func:`select_coverage_genes` — standalone fair per-cluster marker-coverage superset mask.
- :class:`HVGOptions` — secondary knobs (bounds, filters, coverage/deficit/prune, store_raw, …).
- :func:`diagnose_from_labels` — pre-call imbalance tips from known labels.
- :func:`estimate_n_populations` — label-free density population count.
- :func:`restore_raw_counts` — restore counts after ``store_raw=True`` / subset.

Everything else under :mod:`scfair.pp` is an implementation detail.
"""

from ._coverage import select_coverage_genes
from ._diagnosis import diagnose_from_labels
from ._granularity import estimate_n_populations
from ._highly_variable_genes import highly_variable_genes
from ._options import HVGOptions
from ._raw_counts import restore_raw_counts

__all__ = [
    "highly_variable_genes",
    "select_coverage_genes",
    "HVGOptions",
    "diagnose_from_labels",
    "estimate_n_populations",
    "restore_raw_counts",
]
