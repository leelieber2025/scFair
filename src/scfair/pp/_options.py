"""Secondary knobs for :func:`~scfair.pp.highly_variable_genes`.

The public HVG signature stays short. Bounds, filters, and related options
live here and are passed as ``options=HVGOptions(...)``.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any, Mapping

import pandas as pd

# Names removed with the cluster-aware balance methods / dead auto strategies.
_REMOVED_OPTION_NAMES: frozenset[str] = frozenset(
    {
        "auto_n_method",
        "balance_power",
        "neighbor_contrast",
        "combine",
        "cluster_pool",
        "cluster_genes",
        "consensus_resolutions",
        "allocation_method",
        "unit_merge_threshold",
        "spec_on_legitimate_units",
        "scale_clustering",
        "logfc_space",
        "n_pcs",
        "n_neighbors",
        "cap_allocation",
        "cap_ceiling",
        "cap_merge_threshold",
        "blend_global",
    }
)


@dataclass
class HVGOptions:
    """Secondary controls for HVG selection.

    Pass only fields you need to change::

        scf.pp.highly_variable_genes(
            adata,
            options=scf.pp.HVGOptions(append_budget=100, filter_mito=False),
        )
    """

    # auto bounds / structure seeds
    n_top_min: int = 500
    n_top_max: int = 5000
    # Structure auto multi-seed count. None → default 3. Use 1 for a faster
    # exploratory pass (less stable k).
    structure_n_seeds: int | None = None

    # Optional obs key for auto mode / fine detection (n_types).
    label_key: str | None = None

    # markers
    marker_extra: bool = True

    # Extra genes beyond base ``n_top_genes`` / auto-``k`` from the **same**
    # global ranking (ranks ``k+1 … k+m``). Near-miss genes kept; set equals
    # ``top-(k+m)``, not cluster quotas. None → floor 200; on
    # ``n_top_genes="auto"`` may rise with structure density cores. Explicit
    # ``0``/``N`` is never overridden.
    append_budget: int | None = None

    # Per-cluster minimum marker quota settings for ``balance_method="deficit"``
    # (Track A) — water-filling max-min top-up with detection-rate specificity gates.
    deficit_quota: int = 25
    deficit_pool: int = 50
    deficit_min_logfc: float = 0.5
    deficit_max_padj: float = 0.05
    deficit_min_in_pct: float = 0.20
    deficit_min_pct_diff: float = 0.10
    deficit_max_out_pct: float = 0.50
    deficit_min_cells: int = 10
    deficit_max_added: int | None = 500

    # Unstructured noise pruning settings for ``balance_method="prune"`` / ``"auto"``:
    # drop HVGs whose kNN Moran's I permutation-null Z-score < ``prune_min_z``.
    # ``None`` uses mode defaults (auto: Z=2.0, min_genes=1000; prune: Z=3.0, min_genes=500).
    prune_min_z: float | None = None
    prune_min_genes: int | None = None

    # Fair marker-coverage augmentation settings (used directly in unified
    # single-mask ``balance_method="auto"`` and optional ``coverage=True``).
    # Default ``round_robin`` with cap 200 (0 mito/ribo, detection-rate gated,
    # cross-batch matched). Set ``coverage=True`` to also write a separate
    # ``highly_variable_coverage`` mask when using ``balance_method="none"`` / ``"prune"``.
    coverage: bool = False
    coverage_method: str = "round_robin"
    coverage_contrast: str = "rest"
    coverage_quota: int = 35
    coverage_max_added: int | None = 200

    # Opt-in: keep a full raw-count sidecar in ``uns['scfair']['raw_snapshot']``
    # after HVG. Restore with :func:`~scfair.pp.restore_raw_counts`. Default False.
    store_raw: bool | str = False
    snapshot_path: str | None = None

    global_score: pd.Series | None = None

    # scanpy HVG knobs (global ranking only).
    # Note: min_mean/max_mean/min_disp/max_disp are ignored by scanpy whenever
    # n_top_genes is set (which scFair always passes); non-default values emit
    # a UserWarning.
    span: float = 0.3
    n_bins: int = 20
    min_mean: float = 0.0125
    max_mean: float = 3.0
    min_disp: float = 0.5
    max_disp: float = float("inf")
    # obs column for scanpy per-batch HVG merge. Selection then follows
    # scanpy's ``highly_variable_rank`` (nbatches + median rank), not the
    # mean of per-batch score columns.
    batch_key: str | None = None
    # Drop MT / ribosomal structural-protein symbols from the final HVG set
    # (refill from global rank). Markers are never filtered.
    # Default False: GOLD-style clustering metrics prefer keeping the global
    # rank as-is; set True for cleaner marker panels / QC-oriented lists.
    filter_mito: bool = False
    filter_ribo: bool = False
    # None → infer human/mouse/mixed/unknown from var_names.
    gene_nomenclature: str | None = None

    def merged(self, **overrides: Any) -> HVGOptions:
        """Return a copy with non-None overrides applied (``None`` skips)."""
        data = {f.name: getattr(self, f.name) for f in fields(self)}
        for k, v in overrides.items():
            if k not in data:
                raise TypeError(f"unknown HVGOptions field: {k!r}")
            if v is None:
                continue
            data[k] = v
        return HVGOptions(**data)


def resolve_hvg_options(options: HVGOptions | None) -> HVGOptions:
    """Return ``options`` or a default :class:`HVGOptions` instance."""
    if options is None:
        return HVGOptions()
    if isinstance(options, HVGOptions):
        return options
    if isinstance(options, Mapping):
        raise TypeError(
            "options must be an HVGOptions instance, not a dict/mapping. "
            "Use options=HVGOptions(append_budget=200) or "
            "options=HVGOptions(**your_dict)."
        )
    raise TypeError(
        f"options must be HVGOptions or None, got {type(options).__name__}. "
        "Use options=HVGOptions(...)."
    )
