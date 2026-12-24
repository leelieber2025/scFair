"""Automatic selection of n_top_genes for HVG.

All methods operate on a **descending** gene score vector (higher = more
variable / preferred) and optional cell data for downstream criteria.
"""

from __future__ import annotations

import logging
import sys
import warnings
from typing import Any, Literal, Sequence

import numpy as np

logger = logging.getLogger(__name__)


def _progress(on: bool, msg: str, *args: Any) -> None:
    """Mirrors ``_highly_variable_genes._progress`` -- kept local to avoid a
    circular import (that module already imports from this one)."""
    text = msg % args if args else msg
    logger.info(text)
    if on:
        print(f"scfair: {text}", file=sys.stderr, flush=True)


# Product auto is structure-only. Elbow retained for PC-scree tips in diagnosis.
AutoNMethod = Literal["structure"]

# Fall-through list size when no SHORT/LONG/MID rule fires: scale by density
# cores so auto actually uses the signal that is calibrated (nd). Historical
# populations estimator used ~150 genes/pop; keep the same order of magnitude.
ND_GENES_PER_CORE = 150


def _clip_k(k: int, k_min: int, k_max: int, n_genes: int) -> int:
    k_max_eff = min(k_max, n_genes)
    k_min_eff = min(k_min, k_max_eff)
    return int(max(k_min_eff, min(int(k), k_max_eff)))


def _as_density_count(value: Any) -> float:
    """Coerce a density-core count; missing/failed estimates stay NaN, not 0.

    ``int(n_populations or 0)`` turned ``too_few_cells`` (None) into a finite
    nd=0, which the LONG rule treats as a real few-core count.
    """
    if value is None:
        return float("nan")
    try:
        fv = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return fv if np.isfinite(fv) else float("nan")


def _annotate_k_bound_clamp(
    k: int,
    k_source: str,
    *,
    k_min: int,
    k_max: int,
    n_genes: int,
) -> str:
    """Tag ``k_source`` when final k sits on a hard bound (not pure structure).

    Default ``n_top_min=500`` on panel / filtered matrices often yields
    ``k == n_vars`` via clipping; recording only ``k_source='structure'`` then
    misrepresents a bound-dominated answer as data-driven.
    """
    k_max_eff = min(int(k_max), max(int(n_genes), 1))
    k_min_eff = min(int(k_min), k_max_eff)
    k_i = int(k)
    src = str(k_source or "structure")
    tags: list[str] = []
    # Upper bound: hit n_vars or user max.
    if k_i >= k_max_eff:
        if k_max_eff >= int(n_genes):
            tags.append(f"clamped_n_vars:{k_i}")
        else:
            tags.append(f"clamped_max:{k_i}")
    # Lower bound: only when min is binding and we are not already at n_vars.
    elif k_i <= k_min_eff and int(k_min) > 1 and k_min_eff == int(k_min):
        tags.append(f"clamped_min:{k_i}")
    for t in tags:
        key = t.split(":", 1)[0]
        if key not in src:
            src = f"{src}+{t}"
    return src


def select_n_top_elbow(
    scores_desc: np.ndarray,
    *,
    k_min: int = 500,
    k_max: int = 5000,
) -> int:
    """Largest-gap / max perpendicular distance from first-last chord (elbow)."""
    s = np.asarray(scores_desc, dtype=float)
    n = s.size
    if n == 0:
        return k_min
    lo = min(k_min, n) - 1  # 0-based inclusive start for search
    hi = min(k_max, n)  # exclusive end index for candidates 1..hi
    lo = max(lo, 0)
    if hi <= lo + 1:
        return _clip_k(hi, k_min, k_max, n)

    # Work on ranks 0..hi-1 of the sorted curve
    y = s[:hi].copy()
    fin = np.isfinite(y)
    if not fin.any():
        return _clip_k(k_min, k_min, k_max, n)
    if not fin.all():
        fin_min = float(np.min(y[fin]))
        fin_max = float(np.max(y[fin]))
        y = np.where(np.isposinf(y), fin_max, np.where(np.isneginf(y), fin_min, y))
        y = np.where(np.isnan(y), fin_min, y)
    # normalize to [0,1] for geometry
    x = np.linspace(0.0, 1.0, hi)
    y0, y1 = y[0], y[-1]
    y_line = y0 + (y1 - y0) * x
    # distance above the chord (elbow for decreasing curve)
    dist = y_line - y
    # only search from k_min
    start = max(lo, 1)
    idx = start + int(np.argmax(dist[start:hi]))
    k = idx + 1  # convert to count
    return _clip_k(k, k_min, k_max, n)


# Structure auto size guards (product path).
# Large n + few density cores + low confidence → do not ship a short base list.
SHORT_BLOCK_N_OBS = 10_000
SHORT_BLOCK_ND_MAX = 10  # inclusive: nd ≤ this counts as "few" on large n
SHORT_FLOOR_K = 2000

# False SHORT (label-free): large n, low density conf, very few density cores
# → floor to SHORT_FLOOR_K even after the soft buffer.
FALSE_SHORT_ND_MAX = 8
# True SHORT (optional labels): many density cores + enough types
# → skip soft buffer and keep short_hard at k=500.
# Must sit strictly above SHORT_BLOCK_ND_MAX so nd=10 cannot be both
# "few cores" and "true SHORT" on large n.
TRUE_SHORT_ND_MIN = SHORT_BLOCK_ND_MAX + 1
TRUE_SHORT_N_TYPES_MIN = 5

# Soft one-rung buffer on classical discrete picks (500→1000, …).
# Skipped for true multi-core SHORT when n_types is known.
K_BUFFER_LADDER: dict[int, int] = {
    500: 1000,
    1000: 1500,
    1500: 2000,
}


def apply_structure_k_buffer(k: int) -> tuple[int, int | None]:
    """Lift discrete structure rungs: 500→1000, 1000→1500, 1500→2000.

    Returns ``(k_out, k_raw_or_None)``. ``k_raw`` is set only when a lift applied.
    """
    raw = int(k)
    target = K_BUFFER_LADDER.get(raw)
    if target is None or int(target) <= raw:
        return raw, None
    return int(target), raw


def explain_structure_rule(
    *,
    valley_median: float,
    frac_shallow: float,
    n_density_pops: int | float | None,
    mean_stability: float | None = None,
    min_stability: float | None = None,
    n_obs: int | None = None,
    n_leiden: int | None = None,
    version: str = "v7",
    k_min: int = 500,
    k_max: int = 5000,
    n_genes: int = 50_000,
    atlas_n_obs: int = 10_000,
    atlas_n_pops: int = 15,
    atlas_k_floor: int = 2000,
    density_surplus_ratio: float = 1.0,
    fine_nd_lo: int = 12,
    fine_nd_hi: int | None = None,
    fine_vm_lo: float = 0.78,
    fine_ratio_hi: float = 1.12,
    density_confidence: str | None = None,
    density_depth_sensitivity: int | None = None,
    short_block_n_obs: int = SHORT_BLOCK_N_OBS,
    short_block_nd_max: int = SHORT_BLOCK_ND_MAX,
    short_floor_k: int = SHORT_FLOOR_K,
    hvg_mode: str | None = None,
    n_top_floor: int | None = None,
    n_types: int | None = None,
) -> dict[str, Any]:
    """Explain structure auto_n: same inputs as the selector, plus branch labels.

    ``hvg_mode="fine"`` floors SHORT soft-buffer results to ≥2000 so fine
    multi-type boards do not ship a 1000-gene compact list.

    ``n_types`` (optional, from labels) enables the **true SHORT** path: multi-core
    ``short_hard`` geometry with enough types skips the soft 500→1000 buffer.
    Without labels, the soft buffer still applies on high-nd SHORT.

    **False SHORT** (label-free): ``short_hard`` + large ``n_obs`` + low density
    confidence + ``n_density_pops ≤ FALSE_SHORT_ND_MAX`` floors to
    ``short_floor_k`` even after the soft buffer.

    **Low conf floor:** any remaining k < ``short_floor_k`` when
    ``density_confidence=="low"``, except true SHORT no_buffer (k≤500 kept).

    Returns
    -------
    dict
        ``n_top`` (chosen k), ``rule_branch`` (stable string id),
        ``ratio`` (nl/nd), band / SHORT eligibility flags for diagnostics.
        When SHORT is blocked, ``short_blocked`` / ``short_block_reason`` /
        ``short_k_raw`` are set and k is floored to ``short_floor_k``.
    """
    ver = str(version).lower().strip()
    if ver not in ("v4", "v5", "v6", "v7"):
        raise ValueError(f"Unknown structure auto_n version={version!r}; use 'v4'–'v7'.")

    vm = float(valley_median)
    fs = float(frac_shallow)
    nd = _as_density_count(n_density_pops)
    ms = float(mean_stability) if mean_stability is not None else float("nan")
    mu = float(min_stability) if min_stability is not None else float("nan")
    n_cells = int(n_obs) if n_obs is not None else None
    nl = float(n_leiden) if n_leiden is not None else float("nan")
    # A missing or non-positive Leiden count is not "Leiden << density".
    # ratio 0 used to pass the v7 upper bound (ratio <= fine_ratio_hi).
    if not (np.isfinite(nl) and nl > 0):
        nl = float("nan")
    ratio = (nl / nd) if (np.isfinite(nl) and np.isfinite(nd) and nd > 0) else float("nan")
    conf = str(density_confidence).lower() if density_confidence else None
    sens = int(density_depth_sensitivity) if density_depth_sensitivity is not None else None
    floor_k = int(short_floor_k)
    mode_l = str(hvg_mode or "").lower().strip()
    if n_top_floor is not None:
        mode_floor_k: int | None = int(n_top_floor)
    elif mode_l == "fine":
        mode_floor_k = 2000
    else:
        mode_floor_k = None
    n_types_i = int(n_types) if n_types is not None else None

    def _short_block_reasons(*, for_high_nd_short: bool = False) -> list[str]:
        """Reasons to residual-floor a raw SHORT (k≤500) to ``short_floor_k``.

        When ``for_high_nd_short`` (nd ≥ TRUE_SHORT_ND_MIN), conf/sens alone
        must not override — only ``large_n_few_density_pops`` can fire.
        """
        reasons: list[str] = []
        if not for_high_nd_short:
            if conf == "low":
                reasons.append("density_confidence_low")
            if sens is not None and sens >= 3:
                reasons.append("density_depth_sensitivity_high")
        if (
            n_cells is not None
            and n_cells >= int(short_block_n_obs)
            and np.isfinite(nd)
            and nd <= float(short_block_nd_max)
        ):
            reasons.append("large_n_few_density_pops")
        return reasons

    def _is_false_short_geometry() -> bool:
        """Large n, low conf, very few density cores."""
        return bool(
            conf == "low"
            and n_cells is not None
            and n_cells >= int(short_block_n_obs)
            and np.isfinite(nd)
            and nd <= float(FALSE_SHORT_ND_MAX)
        )

    def _is_true_short_no_buffer(base_branch: str) -> bool:
        """Multi-core short_hard + enough populations (labeled or unsupervised Leiden) → keep k=500."""
        eff_n_pops = n_types_i if n_types_i is not None else (int(nl) if np.isfinite(nl) else None)
        return bool(
            base_branch.startswith("short_hard")
            and eff_n_pops is not None
            and eff_n_pops >= int(TRUE_SHORT_N_TYPES_MIN)
            and np.isfinite(nd)
            and nd >= float(TRUE_SHORT_ND_MIN)
        )

    def _out(k: int, branch: str, **extra: Any) -> dict[str, Any]:
        d: dict[str, Any] = {
            "n_top": int(k),
            "rule_branch": branch,
            "version": ver,
            "valley_median": vm,
            "frac_shallow": fs,
            "n_density_pops": int(nd) if np.isfinite(nd) else None,
            "n_leiden": int(nl) if np.isfinite(nl) else None,
            "ratio": float(ratio) if np.isfinite(ratio) else None,
            "n_obs": n_cells,
            "n_types": n_types_i,
            "v7_band_eligible": False,
            "v7_band_miss": None,
            "density_confidence": conf,
            "density_depth_sensitivity": sens,
            "short_blocked": False,
            "short_block_reason": None,
            "short_k_raw": None,
            "k_buffer_raw": None,
            "no_buffer": False,
        }
        d.update(extra)
        return d

    def _emit(
        k: int,
        branch: str,
        *,
        apply_buffer: bool = True,
        max_k_cap: int | None = None,
        **extra: Any,
    ) -> dict[str, Any]:
        """Clip k → soft rung buffer; false-SHORT / residual / low-conf floors.

        Soft ladder (500→1000, 1000→1500, 1500→2000) is the default hedge for
        discrete rule rungs, but:

        * Continuous rules (``nd_budget``, ``long_shallow_few_cores``) pass
          ``apply_buffer=False`` so k stays monotonic in ``nd`` and respects
          relative gene-pool caps on small panels.
        * **True SHORT** (``short_hard`` + high ``nd`` + ``n_types≥5``): skip
          buffer so multi-core SHORT keeps k=500.
        * **False SHORT** (``short_hard`` + large n + low conf + low ``nd``):
          floor to 2000 even after the soft buffer.
        * Residual anti-SHORT for other k≤500 cases when density is untrusted
          and geometry is not high-nd multi-core SHORT.
        * **Low conf floor**: any remaining k < 2000 when
          ``density_confidence=="low"``, unless true SHORT kept k≤500 via
          no_buffer.
        """
        base_branch = str(branch)
        k_max_use = min(int(k_max), int(max_k_cap)) if max_k_cap is not None else int(k_max)
        k_rule = _clip_k(int(k), k_min, k_max_use, n_genes)
        skip_buffer = _is_true_short_no_buffer(base_branch)
        if skip_buffer:
            k_clip = int(k_rule)
            buf_raw = None
            _eff_nt = int(n_types_i) if n_types_i is not None else int(nl)
            branch_out = f"{base_branch}+no_buffer:nd{int(nd)}_ntypes{_eff_nt}"
        elif not apply_buffer:
            k_clip = int(k_rule)
            buf_raw = None
            branch_out = base_branch
        else:
            k_buf, buf_raw = apply_structure_k_buffer(k_rule)
            k_clip = _clip_k(int(k_buf), k_min, k_max_use, n_genes)
            branch_out = base_branch
            if buf_raw is not None and k_clip != buf_raw:
                branch_out = f"{base_branch}+k_buffer:{buf_raw}→{k_clip}"
        # Mode floor (fine → 2000, explicit balanced → 1500, compact → None).
        if mode_floor_k is not None and k_clip < mode_floor_k:
            k_pre = int(k_clip)
            k_target = _clip_k(mode_floor_k, k_min, k_max_use, n_genes)
            if k_target > k_clip:
                k_clip = k_target
                tag = mode_l if mode_l in ("fine", "balanced") else "mode"
                branch_out = f"{branch_out}+{tag}_mode_floor:{k_pre}→{k_clip}"
        # False SHORT: after soft buffer, floor under-counted density on large n.
        if base_branch.startswith("short_hard") and _is_false_short_geometry() and k_clip < floor_k:
            k_floor = _clip_k(floor_k, k_min, k_max_use, n_genes)
            why = "false_short_nd_low"
            return _out(
                k_floor,
                f"{branch_out}+antishort:{why}",
                short_blocked=True,
                short_block_reason=why,
                short_k_raw=int(k_rule),
                k_buffer_raw=buf_raw,
                no_buffer=bool(skip_buffer),
                **extra,
            )
        # Residual hard-SHORT after soft buffer (ladder miss / buffer off).
        # High-nd multi-core SHORT: conf/sens alone must not floor to 2000.
        if k_clip <= 500 and max_k_cap is None:
            high_nd = bool(np.isfinite(nd) and nd >= float(TRUE_SHORT_ND_MIN))
            reasons = _short_block_reasons(for_high_nd_short=high_nd)
            if reasons and k_clip < floor_k:
                k_floor = _clip_k(floor_k, k_min, k_max_use, n_genes)
                why = "+".join(reasons)
                return _out(
                    k_floor,
                    f"{base_branch}+anti_short:{why}",
                    short_blocked=True,
                    short_block_reason=why,
                    short_k_raw=int(k_rule),
                    k_buffer_raw=buf_raw,
                    no_buffer=bool(skip_buffer),
                    **extra,
                )
        # Low conf → classical 2000 (except true SHORT no_buffer at k≤500 or capped LONG).
        if (
            conf == "low"
            and k_clip < floor_k
            and max_k_cap is None
            and not (bool(skip_buffer) and k_clip <= 500)
        ):
            k_pre = int(k_clip)
            k_floor = _clip_k(floor_k, k_min, k_max_use, n_genes)
            return _out(
                k_floor,
                f"{branch_out}+low_conf_floor:{k_pre}→{k_floor}",
                short_blocked=True,
                short_block_reason="density_confidence_low",
                short_k_raw=int(k_rule),
                k_buffer_raw=buf_raw,
                no_buffer=bool(skip_buffer),
                **extra,
            )
        return _out(
            k_clip,
            branch_out,
            k_buffer_raw=buf_raw,
            no_buffer=bool(skip_buffer),
            **extra,
        )

    # LONG: few density cores + almost-all shallow valleys.
    # Continuous in mean_stability (was a hard 3000/4000 cliff at ms=0.8 that
    # jumped 1000 genes on tiny feature noise). Maps ms∈[0.5, 0.9] → [2500, hi].
    # Cap hi by user k_max and a relative ceiling (≤ half the gene pool) so
    # small n_vars boards never select ~100% of genes on this branch.
    if np.isfinite(fs) and fs >= 0.85 and np.isfinite(nd) and nd <= 4.5:
        lo = 2500
        hi = min(int(k_max), max(1, int(0.5 * int(n_genes))))
        if hi <= lo:
            k = hi
        elif np.isfinite(ms):
            t = float(np.clip((float(ms) - 0.5) / 0.4, 0.0, 1.0))
            k = int(round(lo + t * (hi - lo)))
        else:
            k = int(round(0.5 * (lo + hi)))
        return _emit(k, "long_shallow_few_cores", apply_buffer=False, max_k_cap=hi)

    # --- atlas / fine-structure guards (skip SHORT-hard) ---
    v5_guard = (
        ver == "v5"
        and n_cells is not None
        and n_cells >= int(atlas_n_obs)
        and np.isfinite(nd)
        and nd >= float(atlas_n_pops)
    )
    density_surplus = np.isfinite(ratio) and ratio < float(density_surplus_ratio)
    v6_guard = (
        ver == "v6"
        and density_surplus
        and n_cells is not None
        and n_cells >= int(atlas_n_obs)
        and np.isfinite(nd)
        and nd >= 12
    )
    v7_checks = {
        "n_obs_ok": (
            n_cells is not None
            and (
                n_cells >= int(atlas_n_obs)
                or (np.isfinite(nd) and nd >= 20.0 and n_cells >= 2_000)
            )
        ),
        "nd_in_band": (
            np.isfinite(nd)
            and nd >= float(fine_nd_lo)
            and (fine_nd_hi is None or nd <= float(fine_nd_hi))
        ),
        "vm_ok": np.isfinite(vm) and vm >= float(fine_vm_lo),
        "ratio_ok": np.isfinite(ratio) and ratio <= float(fine_ratio_hi),
    }
    v7_guard = ver == "v7" and all(v7_checks.values())
    v7_miss = None
    if ver == "v7" and not v7_guard:
        v7_miss = [name for name, ok in v7_checks.items() if not ok]

    if v5_guard or v6_guard or v7_guard:
        k_budget = int(round(100.0 * nd))
        k = max(int(atlas_k_floor), min(int(k_max), k_budget))
        branch = (
            "v7_fine_atlas_band"
            if v7_guard
            else ("v6_density_surplus" if v6_guard else "v5_large_atlas")
        )
        return _emit(
            k,
            branch,
            v7_band_eligible=bool(v7_guard),
            v7_band_miss=v7_miss,
        )

    # SHORT-hard: deep valleys (vm >= 0.80) start at nd >= 2 so well-separated
    # datasets do not drop from 1500 to 1000 between 5 and 6 cores.
    if np.isfinite(vm) and vm >= 0.80 and np.isfinite(nd) and nd >= 2:
        return _emit(500, "short_hard_vm0.80_nd6", v7_band_miss=v7_miss)
    if np.isfinite(vm) and vm >= 0.70 and np.isfinite(nd) and nd >= 12:
        return _emit(500, "short_hard_vm0.70_nd12", v7_band_miss=v7_miss)

    # MID
    if np.isfinite(vm) and vm >= 0.65 and np.isfinite(nd) and 6 <= nd < 12:
        k_mid = 1500
        branch = "mid_1500"
        if np.isfinite(mu) and mu < 0.1 and np.isfinite(ms) and ms < 0.55:
            k_mid = 2000
            branch = "mid_unstable_bump_2000"
        return _emit(k_mid, branch, v7_band_miss=v7_miss)

    if np.isfinite(mu) and mu < 0.25 and np.isfinite(nd) and nd <= 5:
        if not (np.isfinite(fs) and fs >= 0.85):
            return _emit(500, "short_unstable_coarse", v7_band_miss=v7_miss)
        if mu < 0.2:
            return _emit(500, "short_unstable_coarse", v7_band_miss=v7_miss)

    if np.isfinite(vm) and vm >= 0.65:
        return _emit(1000, "soft_1000_vm", v7_band_miss=v7_miss)
    if np.isfinite(ms) and ms < 0.45 and np.isfinite(vm) and vm >= 0.5:
        return _emit(1000, "soft_1000_low_stability", v7_band_miss=v7_miss)

    # Fall-through: use measured density cores. A hard 2000 here discarded the
    # only calibrated structure signal (nd) and made product auto a ~150× path
    # to the classical default. Budget ≈ nd × genes_per_core, clipped.
    if np.isfinite(nd) and float(nd) >= 1.0:
        k_nd = int(round(float(nd) * float(ND_GENES_PER_CORE)))
        return _emit(
            k_nd,
            f"nd_budget:nd{int(round(float(nd)))}",
            apply_buffer=False,
            v7_band_miss=v7_miss,
        )
    return _emit(2000, "default_2000", v7_band_miss=v7_miss)


def select_n_top_from_structure(
    *,
    valley_median: float,
    frac_shallow: float,
    n_density_pops: int | float | None,
    mean_stability: float | None = None,
    min_stability: float | None = None,
    n_obs: int | None = None,
    n_leiden: int | None = None,
    version: str = "v7",
    k_min: int = 500,
    k_max: int = 5000,
    n_genes: int = 50_000,
    # guards; exposed for experiments
    atlas_n_obs: int = 10_000,
    atlas_n_pops: int = 15,
    atlas_k_floor: int = 2000,
    density_surplus_ratio: float = 1.0,
    # v7 fine-atlas band parameters
    fine_nd_lo: int = 12,
    fine_nd_hi: int | None = None,
    fine_vm_lo: float = 0.78,
    fine_ratio_hi: float = 1.12,
    density_confidence: str | None = None,
    density_depth_sensitivity: int | None = None,
    short_block_n_obs: int = SHORT_BLOCK_N_OBS,
    short_block_nd_max: int = SHORT_BLOCK_ND_MAX,
    short_floor_k: int = SHORT_FLOOR_K,
    hvg_mode: str | None = None,
    n_top_floor: int | None = None,
    n_types: int | None = None,
) -> int:
    """Structure-aware ``n_top`` (density valleys + pop count).

    Used when ``n_top_genes="auto"`` / ``auto_n_method="structure"``
    (product default is ``n_top_genes="auto"``).
    Default rule version is v7; older versions (v4-v6) remain via ``version=``.

    Rationale
    ---------
    Global variance elbows are blind to structure. 3D density **valley
    geometry** tracks best-k better: few cores + shallow valleys → longer
    lists; many deep valleys on compact data → shorter lists.

    v7 adds a **fine-atlas band** guard: on large ``n_obs`` datasets with
    density cores in a mid band, deep valleys, and Leiden not far above
    density (``n_leiden/n_density_pops <= fine_ratio_hi``), it allocates a
    per-population budget instead of falling through to the short-k rules
    below.

    **Soft k buffer:** classical discrete picks are lifted one rung
    (500→1000, 1000→1500, 1500→2000) before use, except **true multi-core
    SHORT** when ``n_types≥5`` and ``n_density_pops≥10`` (keeps 500).

    **False-SHORT floor:** ``short_hard`` + large n + low density confidence +
    few density cores floors to ``short_floor_k`` (default 2000) after the soft
    buffer.

    **Low conf floor:** remaining k < 2000 when density confidence is low,
    except true SHORT no_buffer at k≤500.

    **Residual anti-SHORT:** if k is still ≤500 after the above and density is
    untrusted *without* high-nd multi-core geometry, floor to
    ``short_floor_k``.

    **nd budget (fall-through):** when no SHORT/LONG/MID rule fires, base k is
    ``round(n_density_pops × 150)`` (then clipped / soft-buffered). A hard
    classical 2000 is only used when ``nd`` is missing.

    Product default remains ``n_top_genes="auto"``: list length is not known
    a priori, so paying for structure estimation is preferred to guessing.
    Pass a fixed int only for locked protocols.

    Pass ``n_obs`` and ``n_leiden`` for v5+; without them behavior approximates
    v4. Pass ``n_types`` (from labels) to enable true-SHORT no-buffer.

    For a machine-readable branch label, use :func:`explain_structure_rule`.
    """
    return int(
        explain_structure_rule(
            valley_median=valley_median,
            frac_shallow=frac_shallow,
            n_density_pops=n_density_pops,
            mean_stability=mean_stability,
            min_stability=min_stability,
            n_obs=n_obs,
            n_leiden=n_leiden,
            version=version,
            k_min=k_min,
            k_max=k_max,
            n_genes=n_genes,
            atlas_n_obs=atlas_n_obs,
            atlas_n_pops=atlas_n_pops,
            atlas_k_floor=atlas_k_floor,
            density_surplus_ratio=density_surplus_ratio,
            fine_nd_lo=fine_nd_lo,
            fine_nd_hi=fine_nd_hi,
            fine_vm_lo=fine_vm_lo,
            fine_ratio_hi=fine_ratio_hi,
            density_confidence=density_confidence,
            density_depth_sensitivity=density_depth_sensitivity,
            short_block_n_obs=short_block_n_obs,
            short_block_nd_max=short_block_nd_max,
            short_floor_k=short_floor_k,
            hvg_mode=hvg_mode,
            n_top_floor=n_top_floor,
            n_types=n_types,
        )["n_top"]
    )


def _prepare_structure_embedding(
    adata: Any,
    *,
    counts_layer: str = "counts",
    random_state: int = 0,
    n_hvg: int = 2000,
    batch_key: str | None = None,
) -> tuple[Any | None, dict[str, Any]]:
    """HVG@``n_hvg`` + full-library normalization + log1p + PCA + neighbors.

    Returns ``(embedding_adata, fail_feat_or_empty)``. On failure,
    ``embedding_adata`` is None and the second value is a feature dict with
    ``reason``.
    """
    import anndata as ad
    import scanpy as sc

    # Slim object: counts matrix + names only (avoid full layers/obsm peak).
    if counts_layer in getattr(adata, "layers", {}):
        Xc = adata.layers[counts_layer]
    else:
        Xc = adata.X
    Xc = Xc.copy() if hasattr(Xc, "copy") else Xc
    ad0 = ad.AnnData(X=Xc)
    ad0.obs_names = np.asarray(adata.obs_names).astype(str)
    ad0.var_names = np.asarray(adata.var_names).astype(str)
    use_batch_key: str | None = None
    if batch_key is not None and batch_key in getattr(adata, "obs", {}):
        b_col = adata.obs[batch_key]
        if b_col.nunique(dropna=True) >= 2 and int(b_col.value_counts(dropna=True).min()) >= 2:
            ad0.obs[batch_key] = b_col.to_numpy()
            use_batch_key = batch_key

    from scfair._utils import _is_integer_counts_like
    from scfair.pp._highly_variable_genes import _loess_unsafe

    is_int = bool(_is_integer_counts_like(Xc))
    n_hvg_use = min(int(n_hvg), ad0.n_vars)
    if is_int:
        if _loess_unsafe(ad0.n_obs, ad0.n_vars) is None:
            hvg_kw: dict[str, Any] = {
                "n_top_genes": n_hvg_use,
                "flavor": "seurat_v3",
                "subset": False,
            }
            if use_batch_key is not None:
                hvg_kw["batch_key"] = use_batch_key
            sc.pp.highly_variable_genes(ad0, **hvg_kw)
        if "highly_variable" not in ad0.var.columns:
            mask = np.ones(ad0.n_vars, dtype=bool)
        else:
            mask = ad0.var["highly_variable"].to_numpy()
            if not mask.any():
                mask = np.ones(ad0.n_vars, dtype=bool)
        # Use full-library size factors independent of the selected HVG budget.
        sc.pp.normalize_total(ad0, target_sum=1e4)
        e = ad0[:, mask].copy()
        sc.pp.log1p(e)
    else:
        # Non-integer floats: if max > 50, they are linear (non-log) counts/TPMs
        # and must be log1p-normalized before flavor="seurat" (whose expm1 overflows
        # to inf on unlogged values).
        import scipy.sparse as _sp

        _d = ad0.X.data if _sp.issparse(ad0.X) else np.asarray(ad0.X).ravel()
        if _d.size and float(np.nanmax(_d)) > 50.0:
            sc.pp.normalize_total(ad0, target_sum=1e4)
            sc.pp.log1p(ad0)
        hvg_kw = {
            "n_top_genes": n_hvg_use,
            "flavor": "seurat",
            "subset": False,
        }
        if use_batch_key is not None:
            hvg_kw["batch_key"] = use_batch_key
        sc.pp.highly_variable_genes(ad0, **hvg_kw)
        if "highly_variable" not in ad0.var.columns:
            mask = np.ones(ad0.n_vars, dtype=bool)
        else:
            mask = ad0.var["highly_variable"].to_numpy()
            if not mask.any():
                mask = np.ones(ad0.n_vars, dtype=bool)
        e = ad0[:, mask].copy()
    n_pcs = min(30, e.n_vars - 1, e.n_obs - 1)
    if n_pcs < 2:
        return None, {
            "n_obs": int(adata.n_obs),
            "n_leiden": 1,
            "n_density_pops": None,
            "valley_median": float("nan"),
            "frac_shallow": float("nan"),
            "mean_stability": float("nan"),
            "min_stability": float("nan"),
            "reason": "too_few_pcs",
        }
    sc.tl.pca(e, n_comps=n_pcs, svd_solver="arpack", random_state=random_state)
    sc.pp.neighbors(
        e,
        n_neighbors=min(15, e.n_obs - 1),
        n_pcs=n_pcs,
        random_state=random_state,
    )
    return e, {}


# Bootstrap draws for structure-feature pair stability only -- lighter than
# cap-merge's default of 15, since structure only feeds coarse rule
# thresholds.
STRUCTURE_STABILITY_N_BOOT = 5

# Number of seeds the product ``n_top_genes="auto"`` / structure path uses
# for pred_k stability. ``estimate_n_top_structure`` itself still defaults
# to n_seeds=1 for fast one-shot / exploratory calls; product callers pass
# this constant explicitly.
PRODUCT_STRUCTURE_N_SEEDS = 3

# Product append budget when ``append_budget=None`` and structure auto ran.
# Floor 200 (never reduce for short/mid k); raise only when density cores
# exceed OFFSET: m = max(FLOOR, min(HI, FLOOR + max(0, n_need - OFFSET) * PER)).
# n_need = round(n_density_pops) from structure features.
APPEND_BUDGET_FLOOR = 200
APPEND_BUDGET_HI = 300
APPEND_BUDGET_OFFSET = 12
APPEND_BUDGET_PER_NEED = 12


def product_append_budget(
    n_density_pops: float | int | None = None,
    *,
    floor: int = APPEND_BUDGET_FLOOR,
    hi: int = APPEND_BUDGET_HI,
    offset: int = APPEND_BUDGET_OFFSET,
    per_need: int = APPEND_BUDGET_PER_NEED,
) -> tuple[int, dict[str, Any]]:
    """Global append size: floor 200, scale up with density cores (tight rule).

    Parameters
    ----------
    n_density_pops
        From structure auto features. ``None`` / non-finite → floor only.

    Returns
    -------
    m, info
        Budget and a small diagnostic dict for ``uns``.
    """
    floor_i = int(floor)
    hi_i = int(hi)
    offset_i = int(offset)
    per_i = int(per_need)
    n_need = 0
    need_source = "none"
    if n_density_pops is not None:
        try:
            nd = float(n_density_pops)
        except (TypeError, ValueError):
            nd = float("nan")
        if np.isfinite(nd) and nd > 0:
            n_need = int(round(nd))
            need_source = "n_density_pops"
    extra = max(0, n_need - offset_i) * per_i
    m = int(max(floor_i, min(hi_i, floor_i + extra)))
    info = {
        "append_budget_rule": "tight_density_v1",
        "append_budget_floor": floor_i,
        "append_budget_hi": hi_i,
        "append_budget_offset": offset_i,
        "append_budget_per_need": per_i,
        "n_need": n_need,
        "n_need_source": need_source,
        "append_budget": m,
        "append_budget_raised": bool(m > floor_i),
    }
    return m, info


def plain_auto_n_message(
    *,
    k: int,
    rule_branch: str | None = None,
    short_blocked: bool = False,
) -> str:
    """One plain-language line explaining the auto base list size."""
    br = str(rule_branch or "")
    kk = int(k)
    if "low_conf_floor" in br:
        return (
            f"Base list size set to {kk}: density confidence was low, "
            "so a classical ~2000 base is safer. "
            "Pass n_top_genes=... to override."
        )
    if short_blocked or "antishort:" in br or "anti_short" in br:
        return (
            f"Base list size set to {kk}: a short list was not trusted here. "
            "Pass n_top_genes=... to override."
        )
    if ("no_buffer:" in br or "no_buffer" in br) and kk <= 500:
        return (
            f"Base list size set to {kk} (short list from multi-core structure). "
            "Pass n_top_genes=2000 for a standard list."
        )
    if kk <= 500:
        return f"Base list size set to {kk} (short). Pass n_top_genes=2000 for a standard list."
    if kk >= 3000:
        return (
            f"Base list size set to {kk} (long). "
            "Pass n_top_genes=2000 for a standard list if you want a shorter budget."
        )
    return f"Base list size set to {kk} from data structure. Pass n_top_genes=... to override."


def _structure_features_from_embedding(
    e: Any,
    *,
    n_obs: int,
    random_state: int = 0,
    intermediate_resolution: float = 0.5,
    min_cluster_size: int = 30,
    stability_n_boot: int = STRUCTURE_STABILITY_N_BOOT,
) -> dict[str, Any]:
    """Leiden + stability + 3D density valleys on a prepared embedding.

    PCA/neighbors are assumed already present on ``e``. Only steps that
    depend on ``random_state`` are re-run (cheap multi-seed path).

    ``stability_n_boot`` defaults to :data:`STRUCTURE_STABILITY_N_BOOT` (5),
    lighter than cap-merge's 15 — structure only needs coarse thresholds.
    """
    import scanpy as sc

    from scfair.pp._granularity import (
        DEFAULT_DEPTH,
        _embedding_3d,
        default_bandwidth,
        population_count_from_embedding,
    )

    n_boot = max(1, int(stability_n_boot))

    sc.tl.leiden(
        e,
        resolution=float(intermediate_resolution),
        flavor="igraph",
        n_iterations=2,
        directed=False,
        random_state=random_state,
    )
    labels = e.obs["leiden"].astype(str)
    sizes = labels.value_counts()
    active = [c for c in sizes.index if sizes[c] >= int(min_cluster_size)]
    X_pca = np.asarray(e.obsm["X_pca"])

    mean_stab = float("nan")
    min_stab = float("nan")
    if len(active) >= 2:
        from scfair.pp._highly_variable_genes import (
            _nearest_cluster_map,
            _pair_bootstrap_stability,
        )

        masks = {c: (labels == c).to_numpy() for c in active}
        try:
            nn = _nearest_cluster_map(X_pca, masks)
        except (ValueError, TypeError, RuntimeError, np.linalg.LinAlgError):
            nn = {}
        scores: list[float] = []
        seen: set[tuple[str, str]] = set()
        for c, nbr in nn.items():
            key = (c, nbr) if c < nbr else (nbr, c)
            if key in seen:
                continue
            seen.add(key)
            try:
                scores.append(
                    _pair_bootstrap_stability(
                        X_pca,
                        masks[c],
                        masks[nbr],
                        n_boot=n_boot,
                        random_state=random_state,
                    )
                )
            except (ValueError, TypeError, RuntimeError, FloatingPointError, ArithmeticError):
                continue
        if scores:
            mean_stab = float(np.mean(scores))
            min_stab = float(np.min(scores))

    X3 = _embedding_3d(e, n_components=3, random_state=random_state, neighbors_key=None)
    if X3 is None:
        return {
            "n_obs": int(n_obs),
            "n_leiden": int(labels.nunique()),
            "n_density_pops": None,
            "valley_median": float("nan"),
            "valley_mean": float("nan"),
            "frac_shallow": float("nan"),
            "mean_stability": mean_stab,
            "min_stability": min_stab,
            "stability_n_boot": n_boot,
            "bandwidth": None,
            "reason": "no_embedding",
            "density_confidence": "none",
            "density_depth_sensitivity": None,
        }
    bw = default_bandwidth(X3.shape[0])
    k_graph_use = max(1, min(15, X3.shape[0] - 1))
    res = population_count_from_embedding(
        X3,
        depth=DEFAULT_DEPTH,
        bandwidth=bw,
        k_graph=k_graph_use,
        _return_valleys=True,
    )
    if isinstance(res, tuple):
        est, valleys = res
    else:
        est, valleys = res, np.empty(0, dtype=float)
    finite_valleys = valleys[np.isfinite(valleys)] if valleys.size else np.empty(0, dtype=float)
    valley_median = float(np.median(finite_valleys)) if finite_valleys.size else float("nan")
    valley_mean = float(np.mean(finite_valleys)) if finite_valleys.size else float("nan")
    return {
        "n_obs": int(n_obs),
        "n_leiden": int(len(active)),
        "n_density_pops": (int(est.n_populations) if est.n_populations is not None else None),
        "valley_median": valley_median,
        "valley_mean": valley_mean,
        "frac_shallow": (
            float(np.mean(finite_valleys < DEFAULT_DEPTH)) if finite_valleys.size else float("nan")
        ),
        "mean_stability": mean_stab,
        "min_stability": min_stab,
        "stability_n_boot": n_boot,
        "bandwidth": int(bw) if bw is not None else None,
        "reason": "ok" if est.n_populations is not None else str(est.reason),
        "density_confidence": str(est.confidence),
        "density_depth_sensitivity": est.depth_sensitivity,
    }


def estimate_structure_features(
    adata: Any,
    *,
    counts_layer: str = "counts",
    random_state: int = 0,
    intermediate_resolution: float = 0.5,
    n_hvg: int = 2000,
    min_cluster_size: int = 30,
    stability_n_boot: int = STRUCTURE_STABILITY_N_BOOT,
    batch_key: str | None = None,
) -> dict[str, Any]:
    """Label-free structure features for :func:`select_n_top_from_structure`.

    Builds an HVG@``n_hvg`` intermediate graph, Leiden clusters, bootstrap
    pair stability, and 3D density valley statistics (the same family used
    by ``resolution="auto"``).

    When ``batch_key`` is given, estimates structure per batch (up to the 8
    largest batches with enough cells) and takes the median across batches so
    density cores reflect cell types rather than ``cell_type × batch``. Falls
    back to pooled estimation with a ``UserWarning`` if batches are too small.

    For multi-seed estimation prefer :func:`estimate_n_top_structure`.

    ``stability_n_boot`` (default 5) is lighter than cap-merge's 15 boots;
    pass 15 only if you need merge-grade precision on stability.

    Returns a dict with at least:
    ``n_obs``, ``n_density_pops``, ``valley_median``, ``frac_shallow``,
    ``mean_stability``, ``min_stability``, ``n_leiden``.
    """
    if batch_key is not None and batch_key in getattr(adata, "obs", {}):
        from scfair.pp._granularity import MIN_BANDWIDTH

        min_batch_cells = int(MIN_BANDWIDTH) + 2
        b_series = adata.obs[batch_key]
        vc = b_series.value_counts(dropna=True)
        eligible = [b for b, cnt in vc.items() if int(cnt) >= min_batch_cells]
        if len(eligible) >= 2:
            max_batches = 8
            chosen = eligible[:max_batches]
            batch_feats: list[dict[str, Any]] = []
            batch_hvg_sets: list[set[str]] = []
            for b in chosen:
                mask = (b_series == b).to_numpy()
                sub = adata[mask]
                e_b, fail_b = _prepare_structure_embedding(
                    sub,
                    counts_layer=counts_layer,
                    random_state=random_state,
                    n_hvg=n_hvg,
                )
                if e_b is None:
                    continue
                f_b = _structure_features_from_embedding(
                    e_b,
                    n_obs=int(sub.n_obs),
                    random_state=random_state,
                    intermediate_resolution=intermediate_resolution,
                    min_cluster_size=min_cluster_size,
                    stability_n_boot=stability_n_boot,
                )
                if f_b.get("n_density_pops") is not None:
                    batch_feats.append(f_b)
                    batch_hvg_sets.append(set(map(str, e_b.var_names)))
            if batch_feats:
                agg = _aggregate_structure_features(batch_feats)
                agg["n_obs"] = int(adata.n_obs)
                agg["batch_key"] = str(batch_key)
                agg["batch_structure_mode"] = "per_batch_median"
                agg["n_batches_estimated"] = len(batch_feats)
                agg["n_batches_total"] = int(len(vc))
                per_batch_nd = [int(f["n_density_pops"]) for f in batch_feats]
                agg["per_batch_n_density_pops"] = per_batch_nd
                hvg_jaccards: list[float] = []
                if len(batch_hvg_sets) >= 2 and int(adata.n_vars) >= 100 and int(n_hvg) < int(0.5 * adata.n_vars):
                    for idx_a in range(len(batch_hvg_sets)):
                        for idx_b in range(idx_a + 1, len(batch_hvg_sets)):
                            sa, sb = batch_hvg_sets[idx_a], batch_hvg_sets[idx_b]
                            union = len(sa | sb)
                            if union > 0:
                                hvg_jaccards.append(len(sa & sb) / float(union))
                med_jaccard = float(np.median(hvg_jaccards)) if hvg_jaccards else None
                agg["batch_hvg_jaccard_median"] = med_jaccard
                nd_spread_high = (
                    len(per_batch_nd) >= 2
                    and max(per_batch_nd) >= 2 * max(1, min(per_batch_nd))
                    and (max(per_batch_nd) - min(per_batch_nd)) >= 3
                )
                comp_divergent = med_jaccard is not None and med_jaccard < 0.25
                if nd_spread_high or comp_divergent:
                    warnings.warn(
                        f"Per-batch structure estimates for batch_key={batch_key!r} differ "
                        f"substantially across batches (per-batch cores={per_batch_nd}"
                        + (
                            f", median HVG Jaccard={med_jaccard:.2f}"
                            if med_jaccard is not None
                            else ""
                        )
                        + "). If batches represent distinct tissues or conditions with "
                        "non-overlapping cell types, per-batch median may underestimate total "
                        "diversity; consider passing a fixed n_top_genes.",
                        UserWarning,
                        stacklevel=2,
                    )
                return agg
        warnings.warn(
            f"batch_key={batch_key!r} batches are too small for per-batch structure "
            f"estimation (need >= {min_batch_cells} cells in at least 2 batches); "
            "falling back to pooled structure estimation, which may count "
            "cell_type x batch cores. Pass a fixed n_top_genes if batch effects are strong.",
            UserWarning,
            stacklevel=2,
        )

    e, fail = _prepare_structure_embedding(
        adata,
        counts_layer=counts_layer,
        random_state=random_state,
        n_hvg=n_hvg,
        batch_key=batch_key,
    )
    if e is None:
        return fail
    out = _structure_features_from_embedding(
        e,
        n_obs=int(adata.n_obs),
        random_state=random_state,
        intermediate_resolution=intermediate_resolution,
        min_cluster_size=min_cluster_size,
        stability_n_boot=stability_n_boot,
    )
    if batch_key is not None:
        out["batch_key"] = str(batch_key)
        out["batch_structure_mode"] = "pooled_fallback"
    return out


def _aggregate_structure_features(feats: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Median-aggregate structure features across seeds (label-free)."""
    if not feats:
        return {}
    if len(feats) == 1:
        return dict(feats[0])

    def _nanmed(key: str) -> float:
        vals: list[float] = []
        for f in feats:
            v = f.get(key)
            if v is None:
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if np.isfinite(fv):
                vals.append(fv)
        return float(np.median(vals)) if vals else float("nan")

    def _nanmed_int(key: str) -> int | None:
        vals: list[float] = []
        for f in feats:
            v = f.get(key)
            if v is None:
                continue
            try:
                fv = float(v)
            except (TypeError, ValueError):
                continue
            if np.isfinite(fv):
                vals.append(fv)
        return int(round(float(np.median(vals)))) if vals else None

    # Worst confidence across seeds (low < moderate < high < none/missing).
    conf_rank = {"low": 0, "moderate": 1, "high": 2, "none": 3}
    confs = [str(f.get("density_confidence") or "none").lower() for f in feats]
    worst_conf = min(confs, key=lambda c: conf_rank.get(c, 3))
    sens_vals = [
        int(f["density_depth_sensitivity"])
        for f in feats
        if f.get("density_depth_sensitivity") is not None
    ]
    worst_sens = int(max(sens_vals)) if sens_vals else None

    fail_reasons = [
        str(f.get("reason")) for f in feats if f.get("reason") not in (None, "ok", "ok_aggregated")
    ]
    ok_any = any(f.get("reason") in (None, "ok", "ok_aggregated") for f in feats)
    nd = _nanmed_int("n_density_pops")
    out: dict[str, Any] = {
        "n_obs": int(feats[0].get("n_obs") or 0),
        "n_leiden": _nanmed_int("n_leiden"),
        "n_density_pops": nd,
        "valley_median": _nanmed("valley_median"),
        "valley_mean": _nanmed("valley_mean"),
        "frac_shallow": _nanmed("frac_shallow"),
        "mean_stability": _nanmed("mean_stability"),
        "min_stability": _nanmed("min_stability"),
        "bandwidth": feats[0].get("bandwidth"),
        "reason": "ok_aggregated"
        if ok_any
        else (fail_reasons[0] if fail_reasons else "ok_aggregated"),
        "n_seeds_aggregated": len(feats),
        "density_confidence": worst_conf,
        "density_depth_sensitivity": worst_sens,
    }
    return out


def _vote_structure_k(preds: Sequence[int]) -> int:
    """Mode of per-seed k; ties → median of all preds (integer).

    Diagnostic / optional consensus only. Final k is **not** taken from
    this alone — thin-margin guards (density surplus) can break under a
    mode vote when most seeds barely miss the guard.
    """
    if not preds:
        return 2000
    arr = [int(p) for p in preds]
    if len(arr) == 1:
        return arr[0]
    # mode
    vals, counts = np.unique(arr, return_counts=True)
    max_c = int(counts.max())
    modes = vals[counts == max_c]
    if modes.size == 1:
        return int(modes[0])
    return int(round(float(np.median(arr))))


def _combine_structure_k(
    *,
    k_from_agg: int,
    k_vote: int,
    per_seed_k: Sequence[int],
    n_obs: int | None,
) -> tuple[int, str]:
    """Choose final structure k after multi-seed extraction.

    **Primary:** rule on **median-aggregated** features (``k_from_agg``).
    That keeps density-surplus as ``median(n_leiden)/median(n_density)``
    rather than a majority of fragile per-seed branch decisions.

    **Unanimous vote:** if every seed agrees, trust that k (strong
    consensus, helps when jitter pushes all seeds to the same short
    verdict).

    **Anti-short veto (large n):** if the vote is hard-short (≤500) but the
    aggregated rule is mid/long (≥1500) on large data, keep ``k_from_agg`` —
    a large multi-core atlas should not fall to a short list just because a
    minority of seeds individually tipped short.
    """
    k_agg = int(k_from_agg)
    k_v = int(k_vote)
    preds = [int(p) for p in per_seed_k]
    n_cells = int(n_obs) if n_obs is not None else 0

    # Large-n short / buffered-short vote must not override mid/long aggregate.
    # Seeds already apply the 500→1000 soft buffer, so k_v=1000 is still SHORT.
    if n_cells >= 10_000 and k_v <= 1000 and k_agg >= 1500:
        return k_agg, "anti_short_veto_large_n"

    if preds and len(set(preds)) == 1:
        return preds[0], "unanimous_seed_vote"

    return k_agg, "aggregated_features"


def _apply_short_floor_if_needed(
    *,
    k: int,
    k_source: str,
    n_obs: int | None,
    n_density_pops: int | float | None,
    density_confidence: str | None,
    density_depth_sensitivity: int | None,
    k_min: int,
    k_max: int,
    n_genes: int,
    short_block_n_obs: int = SHORT_BLOCK_N_OBS,
    short_block_nd_max: int = SHORT_BLOCK_ND_MAX,
    short_floor_k: int = SHORT_FLOOR_K,
) -> tuple[int, str, str | None]:
    """Post-combine SHORT / false-SHORT / low-conf floor (matches rule emit).

    Soft k-buffer is not re-applied here (already applied in the rule).

    Returns ``(k, k_source, post_block_tag_or_None)``.
    """
    k_cur = int(k)
    conf = str(density_confidence).lower() if density_confidence else None
    n_cells = int(n_obs) if n_obs is not None else None
    nd = _as_density_count(n_density_pops)
    floor_k = int(short_floor_k)
    high_nd = bool(np.isfinite(nd) and nd >= float(TRUE_SHORT_ND_MIN))

    # False SHORT after soft buffer.
    if (
        k_cur < floor_k
        and conf == "low"
        and n_cells is not None
        and n_cells >= int(short_block_n_obs)
        and np.isfinite(nd)
        and nd <= float(FALSE_SHORT_ND_MAX)
    ):
        k_new = _clip_k(floor_k, k_min, k_max, n_genes)
        why = "false_short_nd_low"
        return int(k_new), f"anti_short_floor:{why}", f"antishort:{why}"

    # Low conf → classical 2000 (except true multi-core SHORT still at k≤500).
    if k_cur < floor_k and conf == "low" and not (k_cur <= 500 and high_nd):
        k_new = _clip_k(floor_k, k_min, k_max, n_genes)
        why = "density_confidence_low"
        return int(k_new), f"low_conf_floor:{why}", f"low_conf_floor:{why}"

    # Residual hard-SHORT only (≤500).
    if k_cur > 500:
        return k_cur, k_source, None
    reasons: list[str] = []
    if not high_nd:
        if conf == "low":
            reasons.append("density_confidence_low")
        if density_depth_sensitivity is not None and int(density_depth_sensitivity) >= 3:
            reasons.append("density_depth_sensitivity_high")
    if (
        n_cells is not None
        and n_cells >= int(short_block_n_obs)
        and np.isfinite(nd)
        and nd <= float(short_block_nd_max)
    ):
        reasons.append("large_n_few_density_pops")
    if not reasons:
        return k_cur, k_source, None
    k_new = _clip_k(floor_k, k_min, k_max, n_genes)
    why = "+".join(reasons)
    return int(k_new), f"anti_short_floor:{why}", f"anti_short:{why}"


def estimate_n_top_structure(
    adata: Any,
    *,
    counts_layer: str = "counts",
    random_state: int = 0,
    version: str = "v7",
    k_min: int = 500,
    k_max: int = 5000,
    n_genes: int | None = None,
    n_seeds: int = 1,
    progress: bool = False,
    hvg_mode: str | None = None,
    n_types: int | None = None,
    label_key: str | None = None,
    batch_key: str | None = None,
    **feature_kwargs: Any,
) -> tuple[int, dict[str, Any]]:
    """End-to-end structure-aware ``n_top``: features → rule v7 (default).

    The product path (``highly_variable_genes(..., n_top_genes="auto")``)
    passes ``n_seeds=``:data:`PRODUCT_STRUCTURE_N_SEEDS` (3) so pred_k is
    multi-seed stable. This function's own default remains ``n_seeds=1``
    for fast one-shot / probe calls only — do not rely on the default for
    shipped auto behavior. ``k_max`` defaults to 5000 to match
    ``n_top_max`` / HVGOptions (was 4000, which silently capped the documented
    5000 bound).

    When ``n_seeds>1``, each seed rebuilds its own HVG@2000 + PCA +
    neighbors graph from scratch, rather than sharing one graph across
    seeds and only reseeding Leiden/density: sharing narrows the sampled
    feature variance enough to flip borderline threshold decisions,
    reintroducing the pred_k instability multi-seeding is meant to
    prevent. :func:`_prepare_structure_embedding` /
    :func:`_structure_features_from_embedding` remain available
    separately for callers who explicitly want the cheaper,
    narrower-variance version. Pair-stability uses
    ``stability_n_boot=5`` by default. Final k via
    :func:`_combine_structure_k`.

    ``hvg_mode="fine"`` floors SHORT soft lists to ≥2000 after the rule.
    ``n_types`` / ``label_key`` enable true-SHORT no-buffer (multi-core SHORT
    keeps k=500 when types ≥5).

    Returns
    -------
    k, detail
        Chosen shortlist size and feature / rule diagnostics.
    """
    n_seeds = max(1, int(n_seeds))
    n_genes_eff = int(n_genes) if n_genes is not None else int(getattr(adata, "n_vars", 50_000))
    intermediate_resolution = float(feature_kwargs.pop("intermediate_resolution", 0.5))
    n_hvg = int(feature_kwargs.pop("n_hvg", 2000))
    min_cluster_size = int(feature_kwargs.pop("min_cluster_size", 30))
    stability_n_boot = int(feature_kwargs.pop("stability_n_boot", STRUCTURE_STABILITY_N_BOOT))
    # allow hvg_mode / n_types via kwargs for older call sites
    if hvg_mode is None and "hvg_mode" in feature_kwargs:
        hvg_mode = feature_kwargs.pop("hvg_mode")
    if n_types is None and "n_types" in feature_kwargs:
        n_types = feature_kwargs.pop("n_types")
    if label_key is None and "label_key" in feature_kwargs:
        label_key = feature_kwargs.pop("label_key")
    if n_types is None and label_key and adata is not None:
        if label_key not in getattr(adata, "obs", {}):
            raise ValueError(f"label_key={label_key!r} not in adata.obs")
        from scfair.pp._diagnosis import count_label_types

        n_types = count_label_types(adata.obs[label_key])
    if feature_kwargs:
        logger.debug("estimate_n_top_structure ignoring kwargs %s", feature_kwargs)

    from scfair.pp._diagnosis import resolve_hvg_mode

    mode_requested = "auto" if hvg_mode is None else str(hvg_mode).lower().strip()
    n_top_floor_use: int | None = None
    # Pre-resolve mode & floor from explicit mode or known n_types before the
    # per-seed loop so per_seed_k and k_from_agg evaluate under the same mode.
    _pre_info = resolve_hvg_mode(
        mode=mode_requested,
        n_obs=int(getattr(adata, "n_obs", 0) or 0) or None,
        n_types=n_types,
        label_key=label_key,
    )
    if mode_requested != "auto" or _pre_info["mode"] == "fine":
        hvg_mode = str(_pre_info["mode"])
        n_top_floor_use = _pre_info.get("n_top_floor")

    # Each seed rebuilds its own HVG@2000 + PCA + neighbors graph.
    # (The shared-graph variant is available via _prepare_structure_embedding
    # + _structure_features_from_embedding directly, for callers who explicitly
    # want the cheaper, narrower-variance measurement -- see docstring.)
    if n_seeds > 1:
        _progress(
            progress,
            "auto n_top: estimating list size (%d runs; may take a few minutes)...",
            n_seeds,
        )
    per_seed_feats: list[dict[str, Any]] = []
    per_seed_k: list[int] = []
    for i in range(n_seeds):
        seed_i = int(random_state) + i
        feat_i = estimate_structure_features(
            adata,
            counts_layer=counts_layer,
            random_state=seed_i,
            intermediate_resolution=intermediate_resolution,
            n_hvg=n_hvg,
            min_cluster_size=min_cluster_size,
            stability_n_boot=stability_n_boot,
            batch_key=batch_key,
        )
        if n_seeds > 1:
            _progress(
                progress,
                "auto n_top: %d/%d done...",
                i + 1,
                n_seeds,
            )
        k_i = select_n_top_from_structure(
            valley_median=feat_i.get("valley_median", float("nan")),
            frac_shallow=feat_i.get("frac_shallow", float("nan")),
            n_density_pops=_as_density_count(feat_i.get("n_density_pops")),
            mean_stability=feat_i.get("mean_stability"),
            min_stability=feat_i.get("min_stability"),
            n_obs=feat_i.get("n_obs"),
            n_leiden=feat_i.get("n_leiden"),
            version=version,
            k_min=k_min,
            k_max=k_max,
            n_genes=n_genes_eff,
            density_confidence=feat_i.get("density_confidence"),
            density_depth_sensitivity=feat_i.get("density_depth_sensitivity"),
            hvg_mode=hvg_mode,
            n_top_floor=n_top_floor_use,
            n_types=n_types,
        )
        per_seed_feats.append(feat_i)
        per_seed_k.append(int(k_i))

    feat = _aggregate_structure_features(per_seed_feats)
    if batch_key is not None:
        feat["batch_key"] = str(batch_key)
        for f0 in per_seed_feats:
            if "batch_structure_mode" in f0:
                feat["batch_structure_mode"] = f0["batch_structure_mode"]
                if "n_batches_estimated" in f0:
                    feat["n_batches_estimated"] = f0["n_batches_estimated"]
                if "n_batches_total" in f0:
                    feat["n_batches_total"] = f0["n_batches_total"]
                break
    # Refine mode with structure features when still auto/unknown
    if hvg_mode is None or str(hvg_mode).lower() == "auto":
        _mode_res = resolve_hvg_mode(
            mode="auto",
            n_obs=feat.get("n_obs"),
            n_density_pops=feat.get("n_density_pops"),
            n_types=n_types,
            label_key=label_key,
        )
        hvg_mode = str(_mode_res["mode"])
        n_top_floor_use = _mode_res.get("n_top_floor")
    k_vote = _vote_structure_k(per_seed_k)
    rule_kw = dict(
        valley_median=feat.get("valley_median", float("nan")),
        frac_shallow=feat.get("frac_shallow", float("nan")),
        n_density_pops=_as_density_count(feat.get("n_density_pops")),
        mean_stability=feat.get("mean_stability"),
        min_stability=feat.get("min_stability"),
        n_obs=feat.get("n_obs"),
        n_leiden=feat.get("n_leiden"),
        version=version,
        k_min=k_min,
        k_max=k_max,
        n_genes=n_genes_eff,
        density_confidence=feat.get("density_confidence"),
        density_depth_sensitivity=feat.get("density_depth_sensitivity"),
        hvg_mode=hvg_mode,
        n_top_floor=n_top_floor_use,
        n_types=n_types,
    )
    rule_explain = explain_structure_rule(**rule_kw)
    k_from_agg = int(rule_explain["n_top"])
    k, k_source = _combine_structure_k(
        k_from_agg=int(k_from_agg),
        k_vote=int(k_vote),
        per_seed_k=per_seed_k,
        n_obs=feat.get("n_obs"),
    )
    # Re-apply short/low-conf floors after multi-seed combine.
    k, k_source, post_block = _apply_short_floor_if_needed(
        k=int(k),
        k_source=k_source,
        n_obs=feat.get("n_obs"),
        n_density_pops=_as_density_count(feat.get("n_density_pops")),
        density_confidence=feat.get("density_confidence"),
        density_depth_sensitivity=feat.get("density_depth_sensitivity"),
        k_min=k_min,
        k_max=k_max,
        n_genes=n_genes_eff,
    )
    if n_top_floor_use is not None:
        k_floor_mode = _clip_k(int(n_top_floor_use), k_min, k_max, n_genes_eff)
        if int(k) < k_floor_mode:
            # _clip_k already respects k_max / n_genes (do not bypass user ceiling).
            k = k_floor_mode
            tag = str(hvg_mode).lower() if str(hvg_mode).lower() in ("fine", "balanced") else "mode"
            k_source = f"{k_source}+{tag}_mode_floor:{int(k)}"
    k_source = _annotate_k_bound_clamp(
        int(k),
        str(k_source),
        k_min=int(k_min),
        k_max=int(k_max),
        n_genes=int(n_genes_eff),
    )
    # Final k may differ from aggregated rule (unanimous vote / anti-short).
    # Re-attach branch for the *effective* k when combine overrode agg.
    rule_branch = str(rule_explain.get("rule_branch") or "unknown")
    if int(k) != int(k_from_agg):
        rule_branch = f"{rule_branch}+combine:{k_source}"
    if post_block:
        rule_branch = f"{rule_branch}+{post_block}"
    detail = {
        "strategy": "structure",
        "version": version,
        "n_top_selected": int(k),
        "hvg_mode": hvg_mode,
        "features": feat,
        "n_seeds": n_seeds,
        "per_seed_k": list(per_seed_k),
        "k_from_aggregated_features": int(k_from_agg),
        "k_vote": int(k_vote),
        "k_source": k_source,
        "rule_branch": rule_branch,
        "short_blocked": bool(rule_explain.get("short_blocked") or post_block),
        "short_block_reason": rule_explain.get("short_block_reason")
        or (post_block.split(":", 1)[-1] if post_block else None),
        "short_k_raw": rule_explain.get("short_k_raw"),
        "k_buffer_raw": rule_explain.get("k_buffer_raw"),
        "rule_explain": {
            "rule_branch": rule_explain.get("rule_branch"),
            "ratio": rule_explain.get("ratio"),
            "v7_band_eligible": rule_explain.get("v7_band_eligible"),
            "v7_band_miss": rule_explain.get("v7_band_miss"),
            "n_density_pops": rule_explain.get("n_density_pops"),
            "n_leiden": rule_explain.get("n_leiden"),
            "valley_median": rule_explain.get("valley_median"),
            "n_obs": rule_explain.get("n_obs"),
            "n_types": rule_explain.get("n_types"),
            "density_confidence": rule_explain.get("density_confidence"),
            "density_depth_sensitivity": rule_explain.get("density_depth_sensitivity"),
            "short_blocked": rule_explain.get("short_blocked"),
            "short_block_reason": rule_explain.get("short_block_reason"),
            "short_k_raw": rule_explain.get("short_k_raw"),
            "k_buffer_raw": rule_explain.get("k_buffer_raw"),
            "no_buffer": rule_explain.get("no_buffer"),
        },
        "shared_embedding": False,
        "stability_n_boot": int(stability_n_boot),
    }
    return int(k), detail
