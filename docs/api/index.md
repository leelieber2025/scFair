# API Reference

```python
import scfair as scf
```

Public surface: the names below, plus `scfair.__version__`. Everything else
in `scfair.pp` is an implementation detail.

Signatures come from the source docstrings. Defaults are
`n_top_genes="auto"` (geometry-aware density-peak base `k`) and
`balance_method="auto"` (unified single-mask `highly_variable` with gated
`round_robin` fair marker coverage, cap 200). Usage:
{doc}`../quickstart`, {doc}`../user_guide/method`.

## Preprocessing (`scfair.pp`)

```{eval-rst}
.. currentmodule:: scfair.pp

.. autosummary::
   :toctree: generated/
   :nosignatures:

   highly_variable_genes
   select_coverage_genes
   HVGOptions
   diagnose_from_labels
   estimate_n_populations
   restore_raw_counts
```

## Package

```{eval-rst}
.. currentmodule:: scfair

.. autosummary::
   :toctree: generated/
   :nosignatures:

   __version__
```
