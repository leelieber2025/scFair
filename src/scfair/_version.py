"""Package version (single source of truth for setuptools dynamic version).

Bump ``__version__`` here when preparing a release. Packaging
(``pyproject.toml`` dynamic version), ``scfair.__version__``, and the docs
``release`` string all read this module.
"""

from __future__ import annotations

__all__ = ["__version__", "version", "version_tuple"]

__version__ = "1.0.0rc1"
version = __version__

_parts: list[int | str] = []
for _seg in __version__.split("."):
    try:
        _parts.append(int(_seg))
    except ValueError:
        _parts.append(_seg)
version_tuple: tuple[int | str, ...] = tuple(_parts)
