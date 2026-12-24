# Changelog

All notable changes to this project are documented in this file.

## [1.0.1] - 2026-12-24

### Changed

- **Unified single-mask default (`n_top_genes="auto", balance_method="auto"`)**:
  `scf.pp.highly_variable_genes(adata)` now writes ONE unified mask directly
  into `adata.var["highly_variable"]` (no Track A / Track B split in the
  default path), combining two complementary mechanisms:
  1. **Autonomous geometry-aware base size `k`** (`estimate_n_top_structure`):
     restores multi-seed density-valley structure estimation as the default
     for `n_top_genes="auto"` instead of hardcoding 2,000, with unsupervised
     Leiden cluster count (`n_leiden >= 5`) enabling the true short-list
     branch (`k = 500`) on well-separated multi-core datasets without needing
     ground-truth labels.
  2. **Gated fair marker coverage (`round_robin`, cap `200`)**: replaces blind
     same-rank `append` with detection-rate specificity gates (`in >= 20%`,
     `diff >= 10%`, `out <= 50%`), mitochondrial/ribosomal exclusion (`0`
     mito/ribo added), and cross-batch matched consistency directly inside
     `adata.var["highly_variable"]`, while recording the HDF5-safe per-cluster
     audit table in `adata.uns["scfair"]["coverage"]["cluster_summary"]`.
- **Standalone / explicit modes retained**: `scf.pp.select_coverage_genes`,
  `HVGOptions(coverage=True)`, `balance_method="none"`, `"prune"` (with
  empirical decoy-null calibration), `"deficit"`, and `"append"` remain
  available.

### Fixed

- Fixed a `ValueError` (`cannot specify integer bins when input data contains
  infinity`) in `estimate_n_top_structure` on non-integer linear float count
  matrices by automatically applying `normalize_total` + `log1p` before
  `flavor="seurat"` when `max(X) > 50`.

## [1.0.0] - 2026-12-24

### Added

- **Dual-track architecture (`balance_method="auto"` default)**:
  `scf.pp.highly_variable_genes(adata)` now runs a single lightweight PCA+kNN
  pass to produce two complementary masks:
  - **Track A (`adata.var["highly_variable"]`)**: conservatively prunes
    unstructured white-noise HVGs using empirical decoy-null calibrated
    Moran's I Z-scores (`effective_min_z = max(2.0, null_q95)`, capped at
    30% pruned, floor 1000) when `n_top_genes="auto"`, and strictly preserves
    the exact requested count when `n_top_genes` is a fixed integer.
  - **Track B (`adata.var["highly_variable_coverage"]` +
    `highly_variable_coverage_added`)**: reuses the same graph to build a
    fair marker-coverage superset using water-filling max-min quotas,
    detection-rate specificity gates (`min_in_pct=0.20`, `min_pct_diff=0.10`,
    `max_out_pct=0.50`), mitochondrial/ribosomal exclusion, and cross-batch
    matched consistency.
- **Standalone Track B API (`scf.pp.select_coverage_genes`)**: builds or
  refines fair marker-coverage sets on top of any base HVG mask, supporting
  `method` (`"deficit"`, `"strict"`, `"round_robin"`), `contrast` (`"rest"`,
  `"nearest"`, `"both"`), user-supplied `groupby`, and `batch_key`.
- **Track A `balance_method="prune"` and `balance_method="deficit"`**:
  explicit noise-pruning and water-filling per-cluster quota modes.
- **Cross-batch cluster matching & Stouffer+Max batch pruning**:
  - Unsupervised `batch_key` matches clusters across batches by marker Jaccard
    overlap, preserves donor/disease-restricted cell types (flagging
    `single_batch_only=True` in `cluster_summary` with a warning), requires
    both batches (2/2) when `n_batches == 2`, and requires ≥50% of matched
    batches when `n_batches >= 3`.
  - Batch-aware pruning combines per-batch Z-scores with `max(Stouffer Z, max Z)`
    and calibrates the cutoff against per-batch permuted decoy genes
    (`empirical_null_q95`) so donor-restricted populations are preserved while
    noise does not accumulate with batch count.
- **HDF5-safe audit table**: `uns["scfair"]["coverage"]["cluster_summary"]`
  stores per-cluster coverage as a `DataFrame` instead of a dict keyed by
  cluster names, preventing `write_h5ad` errors when labels contain `'/'`.
- **Explicit safety warnings**: warns on scaled/negative input without counts,
  unmet per-cluster quotas, `subset=True` dropping Track B genes, and ignored
  mode-specific options (`append_budget`, `structure_n_seeds`, `mode`).

### Fixed

- Repeated `highly_variable_genes` calls with non-coverage modes now clear
  stale `highly_variable_coverage` columns and `uns["scfair"]["coverage"]`.
- `filter_mito` / `filter_ribo` now run before noise pruning so pruned noise
  genes are never refilled from the global ranking.
- `groupby` + `batch_key` now honors `contrast` and scores absent batches as 0
  instead of ignoring them.



## [0.10.7] - 2026-12-21

### Fixed

- **Density valley calculation (`merge_peaks`)**: record only the first-meeting
  saddle point per pair of surviving density peaks instead of repeating every
  boundary cell, record disconnected surviving components as depth `1.0`, and
  filter out micro-noise ripples (`< 0.15`) while keeping substantive shallow
  sub-valleys (`>= 0.15`). Well-separated clusters and homogeneous single
  blobs no longer fall into `long_shallow_few_cores`, and `frac_shallow`
  remains informative when `n_populations >= 2`.
- **Batch-aware structure estimation (`n_top_genes="auto"` + `batch_key`)**:
  `estimate_structure_features` and `estimate_n_top_structure` now estimate
  density structure per batch and take the median across batches instead of
  counting `cell_type × batch` cores; tiny batches fall back to pooled
  estimation with a `UserWarning`, and batches with strongly divergent
  per-batch core counts or low HVG overlap (`Jaccard < 0.25`) emit a
  `UserWarning` about possible underestimation across distinct tissues or
  conditions.
- **Batch-aware `append` and `auto` ranking**: with `batch_key`, global batch
  HVG ranking now runs at the final target size (`k + m` for `append`, final
  `k` for `auto`) so `append` matches `top-(k+m)` exactly across all flavors
  and `auto` matches a manual call at the same `k`.
- **`pearson_residuals` + `batch_key` ranking**: sort by
  `highly_variable_nbatches` descending then `highly_variable_rank` ascending,
  matching scanpy's selection exactly.
- **Structure auto-n monotonicity and caps**:
  - `nd_budget` and `long_shallow_few_cores` no longer pass through the
    discrete `K_BUFFER_LADDER` (`500→1000`, `1000→1500`, `1500→2000`), fixing
    non-monotonic jumps (e.g. 3→1000 vs 4→600, 10→2000 vs 11→1650) and ensuring
    the `long_shallow_few_cores` half-gene-pool cap holds on small gene sets
    (e.g. 1000 genes → 500).
  - Removed the artificial `fine_nd_hi=20` cliff on `v7_fine_atlas_band`,
    enabled it for `nd >= 20` on datasets with `n_obs >= 2000`, and lowered
    the `short_hard_vm0.80` minimum core count to `nd >= 2`, keeping `k`
    monotonically non-decreasing across `nd` for well-separated datasets.
- **`mode` floors**: `resolve_hvg_mode`'s `n_top_floor` is now enforced
  (`compact`: no floor, explicit `balanced`: 1500, `fine`: 2000; auto-resolved
  `balanced` leaves `n_top_floor=None`).
- **Mean/dispersion cutoffs**: emit a `UserWarning` when non-default
  `min_mean`, `max_mean`, `min_disp`, or `max_disp` values are passed, since
  scanpy ignores them whenever `n_top_genes` is set.
- **`inplace=False` parity**: `_slim_copy_for_non_inplace` now retains
  `adata.raw` when `layers["counts"]` is non-integer, matching `inplace=True`.
- **Failure flag cleanup**: successful `highly_variable_genes` calls now clear
  any stale `adata.uns["scfair"]["hvg_failed"]` entry.
- **Ribosomal gene filter**: extended `_RIBO_RE` to match structural paralogs
  such as `RPS4Y1`, `RPL36AL`, `RPL7L1`, `RPL26L1`, `RPL22L1`, and `Rps3a1`
  while continuing to exclude non-structural kinases (`RPS6KA1`, etc.).
- **Gene-reordered `restore_raw_counts(..., prefer_snapshot=False)`**: no
  longer falsely errors when `adata.layers["counts"]` was reordered along with
  `adata` (AnnData keeps layers column-aligned).
- **Input validation**: misspelled `label_key` now raises `ValueError`
  (matching `batch_key`), and `estimate_n_populations(embedding=...)` validates
  that `embedding.shape[0] == adata.n_obs`.
- **Scanpy 1.13 compatibility**: default calls no longer pass deprecated
  `layer`, `inplace`, `key_added`, or `neighbors_key=None` kwargs to scanpy.

## [0.10.6] - 2026-12-01

### Fixed

- Log-based flavors (`flavor="seurat"`, `flavor="cell_ranger"`) no longer emit
  non-integer count warnings or raise under `strict=True` when given
  log-transformed data.
- `n_top_genes="auto"` no longer runs `seurat_v3` or double-applies
  `normalize_total` / `log1p` when the input is already log-transformed.
- Repeated calls to `highly_variable_genes` on the same `AnnData` no longer
  leak a stale `rule_branch` from `adata.uns["scfair"]["hvg"]` into the new
  call's `mode` resolution, and an explicit `mode="balanced"` is no longer
  overridden by auto-mode detection.
- Structure auto-n fallback (`n_top_genes="auto"` when structure estimation
  fails) now clamps the fallback size to `n_vars` when `n_vars < n_top_min`.
- `estimate_n_populations` with a missing custom `neighbors_key` now warns and
  returns `n_populations=None` even when a default `obsp["connectivities"]`
  exists; `population_count_from_embedding` validates `depth`, `bandwidth`,
  `k_graph`, 0D inputs, and `NaN`/`Inf`, and keeps `depth_lo <= depth <= depth_hi`.
- Small inputs (`n_obs < 32`) in structure feature extraction now report
  `reason="too_few_cells"` with `valley_median=NaN` instead of computing
  clamped valley statistics and reporting `"ok"`.
- Per-batch score merging (`_batch_merge_scores`), injected `global_score`, and
  `select_n_top_elbow` now handle `±inf` / `NaN` safely without producing `NaN`
  ranks.
- `highly_variable_genes` now rejects invalid `span` / `n_bins` values and
  `batch_key` groups with fewer than 2 cells, and no longer treats `MemoryError`
  as a recoverable fallback error.
- Raw-count resolution now supports column-aligned `adata.raw` gene supersets,
  raises a clear `ValueError` when `adata.X is None`, rejects complex-valued
  arrays as integer counts, and preserves `uns`, `obsp`, and matching `var`
  columns in `restore_raw_counts(..., full_genes=True)`.
- `diagnose_from_labels`, `cluster_size_metrics`, and
  `resolve_cluster_resolution` now strip whitespace-padded missing tokens,
  ignore non-finite sizes, and reject `bool` / non-positive / non-finite
  resolutions.

### Performance

- Deduplicated kNN index construction in `population_count_from_embedding` and
  structure feature extraction (1 `NearestNeighbors` build per seed instead of
  4) and removed a redundant full `AnnData.copy()` in structure extraction.
- `highly_variable_genes(..., inplace=False)` now operates on a slim copy
  rather than copying `obsm`, `obsp`, and unrelated `layers`.
- Avoided deep-copying `HVGOptions.global_score` via `dataclasses.asdict` and
  optimized sparse matrix equality checks in `_count_matrices_equal`.

## [0.10.5] - 2026-11-11

### Fixed

- `batch_key` with missing values, a missing column, or fewer than two
  non-empty batches now raises `ValueError` before Scanpy runs. Unused
  categorical levels are dropped. These inputs no longer fall back from
  `seurat_v3` to `seurat`, and no longer crash inside `pd.cut`.
- A successful call no longer deletes `_scfair_counts` or `_scfair_log`
  when those layers already existed. Their contents are restored.
- Multi-seed structure aggregation no longer turns a missing `n_leiden`
  into `0`. Non-positive Leiden counts are treated as missing in the v7
  ratio, so they do not take the fine-atlas branch.
- `diagnose_from_labels` no longer suggests cluster-based rebalancing,
  which was removed. A single label group tells you to pass a fixed
  `n_top_genes` or `balance_method='none'`.
- MT/ribo filters now warn when gene names are Ensembl ids. Those ids
  were inferred as human or mouse, so the filters matched nothing and
  stayed silent.
- `store_raw=True` no longer leaves a `raw_snapshot` when count
  validation fails (for example on NaN). A snapshot is kept only after
  the counts check succeeds.
- Clearing previous Scanpy HVG columns no longer uses
  `DataFrame.drop(..., inplace=True)`, which pandas 4 will remove.

## [0.10.3] - 2026-09-07

### Fixed

- Count sources and snapshots are compared by actual matrix values rather than
  column-sum fingerprints, detecting changes that preserve gene totals.
- NumPy arrays and pandas indexes are accepted as marker sequences; repeated
  marker names are counted once. Bare strings are rejected.
- Structure auto-n normalizes by full input library totals before subsetting
  HVGs, matching the downstream full-library workflow. This can change
  inferred geometry and selected gene budgets.
- Internal structure HVG fitting errors propagate to the caller instead of
  silently constructing an embedding with all genes.

### Changed

- Gene budgets must be positive integers or `"auto"` / `"structure"`.
  Floats, numeric strings, and NumPy booleans are rejected before modifying
  the input, closing a validation bypass for zero and negative budgets.

### Packaging

- Require setuptools >=77.0.0 for the SPDX license expression and
  `project.license-files` metadata used by the build.

## [0.10.2] - 2026-08-29

### Fixed

- Failed density-core estimates (`n_populations is None`, e.g. too few cells)
  are no longer stored as `n_density_pops=0`. A finite zero looked like a real
  few-core count and could take the `long_shallow_few_cores` branch instead of
  falling through to the existing `default_2000` rule. Product default remains
  `n_top_genes="auto"`.
- Marker presence metadata (`n_marker_genes`) now stringifies names the same
  way `_merge_markers` does, so RangeIndex `var_names` with string
  `marker_genes` no longer reports 0 present markers while still selecting them.

### Changed

- Default HVG no longer writes a public `layers["counts"]` unless
  `store_raw=True`. Counts needed for the call are staged on the internal
  `_scfair_counts` layer (already popped after the run).
- `HVGOptions` is re-exported from the top-level `scfair` package.
- Source distribution no longer ships executed tutorial notebooks.

### Documentation

- README: `append` is a longer same-rank `top-(k+m)` list, not GiniClust-style
  rare-marker recovery (matches the FAQ).
- Version pins in the docs and `CITATION.cff` updated to 0.10.2. Tutorials
  were last re-executed on 0.9.0.

## [0.10.1] - 2026-08-23

### Fixed

- Auto-n no longer emits NumPy empty-slice runtime warnings when a seed has no
  finite valley or gap measurements.

### Documentation

- Corrected the description of the internal Leiden step used by auto-n.
- Clarified the expected input scale for each Scanpy HVG flavor and qualified
  final gene-count guarantees when filters or marker constraints apply.
- Standardized public documentation on professional American English.

### Packaging

- Updated license metadata to the current SPDX form.

## [0.10.0] - 2026-08-15

### Fixed

- **Integer / RangeIndex gene names** with `balance_method="none"` wrote
  `n_highly_variable_final=k` but left `var["highly_variable"]` all False.
  Ranking helpers now stringify names, matching the append path.
- **`flavor="seurat"` / `"cell_ranger"` + `batch_key`**: mixed-sign
  `dispersions_norm` could invert scanpy's nbatches-primary merge order.
- **Log flavors no longer re-log** a staged non-integer matrix (already-log
  `.X` without `layers["counts"]`, or `seurat_v3` fallback to seurat).
- **Non-integer leftover `layers["counts"]` + integer `.X`** no longer feeds
  the log layer into HVG; `.X` is staged on an internal layer.
- **`store_raw` snapshots** refresh when counts change. On-disk files with the
  same path are rewritten unless shape, names, and fingerprint still match.
- **`store_raw=True` + `inplace=False`** no longer writes a snapshot on a
  discarded copy (warns and skips).
- **`restore_raw_counts(full_genes=True)`** does not let a same-size snapshot
  hide a larger `adata.raw`. Missing on-disk files fall back to the counts
  layer instead of raising. `prefer_snapshot` is honored on the full-gene path.
- Failed HVG calls now drop a scanpy `uns["hvg"]` they created.
- **`pearson_residuals`** forwards `batch_key`.
- Auto-n: `TRUE_SHORT_ND_MIN` is 11 so nd=10 cannot be both "few cores" and
  true-SHORT. Unanimous buffered-SHORT (k=1000) no longer overrides an
  aggregate mid/long list on large n. Failed structure seeds no longer inject
  fake `n_density_pops` into the median.
- `n_leiden` for the v7 ratio uses size-filtered clusters, not Leiden dust.
- Missing-label tokens (`NA`, `n/a`, `unknown`) no longer inflate `n_types`
  into fine mode.
- Fine mode floors every k&lt;2000, not only the SHORT rungs.
- Density merge no longer divides by a zero-height peak. User `uns["umap"]`
  is copied before the 3D UMAP used for population count.

### Documentation

- Cite the bioRxiv preprint (doi:10.64898/2026.08.08.743679) in the README,
  docs, and `CITATION.cff`.
- Recut the published docs and tutorials against the current API: drop leftover
  allocation / product wording, match current `uns` keys, and shorten the
  notebooks to a scanpy-style analysis path. Re-executed both tutorials on
  0.9.0 (stored outputs had been 0.5.0 / 0.7.0).

## [0.9.0] - 2026-08-12

### Fixed

- **seurat_v3 loess guard** now also checks `n_obs` (1-cell matrices SIGSEGV).
  Structure auto no longer calls `seurat_v3` on unsafe shapes.
- **`label_key` type count** drops missing / empty / `"nan"` labels, matching
  `diagnose_from_labels` (missing values no longer flip fine mode or true-SHORT).
- **`restore_raw_counts`** aligns `adata.raw` by gene name after HVG subset;
  `full_genes=True` uses `.raw` as the full universe when no snapshot exists.
- Failed HVG no longer leaves a newly created `layers["counts"]`.
- Missing `marker_genes` emit `UserWarning`. `inplace=False, subset=True`
  warns that subset is ignored.

### Removed

- Dead leftover from cluster-aware HVG: Leiden resolution bisection
  (`resolution_from_density_field`, `resolution_for_n_clusters`), PC-elbow
  diagnosis, no-op `_discard_raw_snapshot`, and `scfair_hvg_clusters` writes.
- Deprecated top-level HVG option kwargs. Secondary knobs only via
  `options=HVGOptions(...)`. Removed names still raise `TypeError`.

### Documentation

- Tighten published docs and source comments: American English, drop leftover
  hybrid/fairness wording, and remove claims that do not match the code
  (`uns` timings; default `raw_snapshot` discard).
- Quickstart and FAQ rewritten around copy-paste recipes (`HVGOptions`,
  restore from `.raw`, `inplace=False` + `subset=True`).

## [0.8.0] - 2026-08-08

### Changed

- **Default remains `n_top_genes="auto"`.** Structure fall-through no longer
  hard-codes 2000: when no SHORT/LONG/MID rule fires, base k scales as
  `round(n_density_pops × 150)` (`nd_budget`). Classical 2000 only when `nd`
  is missing; low-confidence floors still apply. Pass a fixed int for locked
  protocols.
- **`append` documented as same-rank list buffer** (`top-(k+m)`), not
  population-aware reallocation. Density population count
  (`estimate_n_populations`) documented as a first-class feature (scope
  ~≤20 well-separated populations).
- **Public `restore_raw_counts`** for `store_raw=True` snapshots.
- **`pp.__all__`** is the documented surface only.
- **Removed dead auto-n strategies** (elbow/knee/cumfrac/… dispatcher);
  `auto_n_method` option removed.
- Dropped `py.typed` (no mypy CI / type guarantee). Gitignore root
  `PKG-INFO` / `setup.cfg` egg_info noise.
- Structure embedding prep uses a slim AnnData; stable gene ranking;
  `n_top_genes=True` rejected; `mode=None` → `"auto"`;
  diagnose_from_labels reports `n_labels_dropped`.

### Fixed

- **Counts fingerprint no longer treats dense vs sparse as different content.**
  Format-only changes (e.g. ``layers['counts'] = X.copy()`` then densify
  ``.X``) no longer bypass the user's counts layer via a false mismatch.
- **Backed AnnData** raises a clear ``NotImplementedError`` (use
  ``to_memory()``) instead of a numpy ``isfinite`` TypeError.
- **Integer-counts check** full-scan threshold raised to 1e8 nnz; above that,
  strided sampling always pins first/mid/last entries (docstring no longer
  overclaims full coverage when subsampled).
- **`batch_key` selection matches scanpy.** After the per-batch HVG merge,
  ranking now follows scanpy's criteria (`highly_variable_rank` /
  `highly_variable_nbatches` / `dispersions_norm` as appropriate), not the
  cross-batch mean of ``variances_norm``. Previously up to ~36% of selected
  genes could differ, including genes with ``nbatches==0``.
- **No fake `layers['counts']` from log `.X`.** When there is no integer counts
  layer and `.X` is non-integer, HVG stages data on internal `_scfair_counts`
  (popped after the call) instead of permanently writing log values as
  `layers['counts']`. Emits `UserWarning`.
- **`store_raw=True` snapshots survive later default calls.** A subsequent
  `store_raw=False` HVG no longer deletes `uns['scfair']['raw_snapshot']`.
- **Structure auto LONG branch** caps `hi` at `min(k_max, ⌊0.5 · n_genes⌋)` so
  small gene pools no longer return `k = n_vars` via `long_shallow_few_cores`.
- **`estimate_n_populations` without neighbors** uses `warnings.warn` (visible
  by default) and documents the `sc.pp.neighbors` precondition.
- Auto progress threshold lowered to `n_obs >= 1000`; docs note auto cost
  (~10–100× vs fixed `n_top_genes`).
- `HVGOptions.merged` applies only non-`None` overrides; options/legacy mix
  error text matches “do not mix” policy; counts validation can record multiple
  warning codes; log-flavor materialization uses a minimal AnnData (lower peak
  memory); ruff `extend-exclude` for `docs/`.

## [0.7.0] - 2026-08-04

### Removed

- Cluster-aware `balance_method` values **`hybrid`**, **`score`**, and
  **`reweight`** (and aliases). Product surface is **`append`** (default) and
  **`none`** only.
- Related knobs: `blend_global`, `neighbor_contrast`, `combine`,
  `cluster_pool` / `cluster_genes`, `allocation_method`,
  `spec_on_legitimate_units`, intermediate `resolution` /
  `min_cluster_size` on the HVG call, and ensemble auto strategies
  (`elbow` / `knee` / `cumfrac` / … as `n_top_genes` or `auto_n_method`).
  Product auto is **structure only**.

### Changed

- HVG implementation and tests slimmed to the product path (global ranking +
  append / none + structure auto + MT/ribo filters).
- Structure auto keeps pair-stability helpers used by density rules; if
  structure still fails, fall back to base `2000` with an explicit
  `auto_message` (not a silent “from data structure” line).
- **Default append budget (tight density rule):** floor **200** (never
  reduced). When `n_top_genes="auto"` and `append_budget` is left `None`,
  budget may rise with structure `n_density_pops`:
  `m = max(200, min(300, 200 + max(0, n_need − 12) × 12))`. Fixed-k calls
  without a user budget stay at 200. Override with
  `options=HVGOptions(append_budget=N)`.
- **Default `n_top_genes="auto"`** — structure-aware base list size, then
  default `append`. Pass `n_top_genes=2000` for a fixed budget; use
  `n_top_genes=2000, balance_method="none"` to match a single global scanpy
  HVG pass.
- Structure auto: when density confidence is low, prefer a classical base of
  **2000** over short lists (except multi-core short geometry with enough
  labeled types, which may keep a shorter base).
- Write an inline `uns["scfair"]["raw_snapshot"]` only when
  `options=HVGOptions(store_raw=True)` (or `"ondisk"`); later default calls do
  not delete a snapshot the user kept.
- Document `batch_key` on `HVGOptions` (forwarded to scanpy on the global HVG
  pass only).
- **Default `filter_mito=False` and `filter_ribo=False`** on `HVGOptions`:
  keep the global HVG ranking as-is. Opt in with
  `options=HVGOptions(filter_mito=True, filter_ribo=True)` to drop MT /
  ribosomal structural-protein symbols and refill (markers kept;
  auto-detects human/mouse naming via `gene_nomenclature`).
- Progress is on by default for auto once `n_obs >= 1000`, and for large
  fixed-k runs. After auto, stderr and
  `uns["scfair"]["hvg"]["auto_message"]` carry one plain-language line for the
  chosen base size.
- Optional faster auto pass: `options=HVGOptions(structure_n_seeds=1)` (product
  default remains multi-seed).

### Documentation

- User guide, README, quickstart, and FAQ describe structure-aware auto-`n`
  and an optional same-ranking list buffer (not population-aware
  reallocation).
- Quickstart and README show a full downstream scanpy path without subsetting
  the gene matrix.

## [0.6.0] - 2026-08-02

### Fixed

- Structure auto: large datasets with few density cores and low density
  confidence floor short base lists to 2000 after the soft size buffer.
- Structure auto: with labels (`n_types ≥ 5`) and multi-core short geometry,
  keep base k=500 (skip the 500→1000 soft buffer). Boards with fewer labeled
  types still use the soft buffer.
- `n_top_genes="auto"` passes `label_key` / `n_types` into structure estimation
  when provided via `HVGOptions`.

### Changed

- Progress and diagnosis tips stay short and user-facing (no internal feature
  dumps on stderr). At most two tips per call.
- Default `append_budget` is **200** (absolute, not scaled with base). Override
  with `HVGOptions(append_budget=…)`.

### Documentation

- Product tables for auto base size and append vs HVG@2000 (see docs).

## [0.5.0] - 2026-08-02

First public release prepared for PyPI and Read the Docs.

### Added

- `scfair.pp.highly_variable_genes` — fair / balanced HVG selection with a short
  product surface and optional research knobs via `HVGOptions`.
  - Default `balance_method="append"`: freeze the global top-`k` list, then
    append the next `append_budget` genes from the same ranking (default 200).
  - `balance_method="none"` reproduces a single global scanpy-style pass.
  - Opt-in cluster-aware methods: `hybrid`, `score`, `reweight`.
  - `n_top_genes="auto"` (structure-aware) and product `mode` presets
    (`compact` / `balanced` / `fine`, or `mode="auto"`).
- `scfair.pp.HVGOptions` — secondary controls (append budget, clustering pool,
  neighbor contrast, raw-count snapshot policy, and related fields).
- `scfair.pp.diagnose_from_labels` — pre-call imbalance tips from known labels
  (does not run HVG).
- `scfair.pp.estimate_n_populations` — label-free estimate of how many
  populations a density field supports (advisory).
- Downstream helpers: `recommend_cluster_resolution`,
  `resolve_cluster_resolution`, `resolve_hvg_mode`, and structure-based auto-`k`
  utilities under `scfair.pp`.
- Sphinx documentation (installation, quickstart, user guide, API, FAQ,
  changelog) and a PBMC 10k tutorial comparing standard HVG with scFair.
- CI matrix for Python 3.10–3.12, a min-versions job for declared dependency
  floors, and a manual PyPI publish workflow (Trusted Publishing).

### Changed

- Default path is append-on-global-rank (no intermediate clustering). Final
  list size is `n_top_genes + append_budget`, capped at `n_vars`.
- Intermediate clustering (when used) scales genes before PCA by default
  (`HVGOptions.scale_clustering=True`).
- Structure auto-`k` applies a soft buffer and floors short lists when density
  confidence is low, so under-powered short lists are less common on large
  multi-type datasets.
- Non-selected genes use `NaN` in `var["highly_variable_rank"]` (scanpy
  seurat_v3 convention).

### Fixed

- Count-layer handling no longer overwrites a user `layers["counts"]` when it
  disagrees with integer `.X`; staging uses an internal layer and is cleaned up
  after the call.
- Repeated HVG calls on the same object do not leak scanpy score columns or
  redirect later default calls to a previous `layer=`.
- Explicit `append_budget` (including `0`) is never replaced by mode defaults.
- seurat_v3 loess path falls back on tiny gene sets before a hard crash.
- Empty or all-zero counts raise a clear error before PCA.
- Ribosomal filter no longer matches kinase names such as `RPS6KA*`.
- Failed HVG runs roll back partial `var` HVG columns and record
  `uns["scfair"]["hvg_failed"]`.

### Documentation

- README oriented for PyPI / GitHub (install, first run, status).
- User-facing docs in American English; research notes stay out of the
  published documentation tree.

## [0.3.0] - 2026-08-01

Internal pre-release: API hygiene, structure auto-`k` anti-SHORT floor, scaled
intermediate PCA, and reliability fixes for empty counts and filter rules.

## [0.2.0] - 2026-08-01

Internal pre-release: product default moved to append, `HVGOptions` introduced,
and the experimental `cap` allocation path removed.

## [0.1.0] - 2026-07-29

Initial private package scaffold and core HVG entry point.
