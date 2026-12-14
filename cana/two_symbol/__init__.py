# -*- coding: utf-8 -*-
"""Two-symbol schemata construction and coverage.

Builds two-symbol redesignations from one-symbol prime implicants
(full free-orbit shortcut, else schematodes ``schemer``).

Representation convert/export for :class:`~cana.function_outputs.BooleanFunction`
lives in :mod:`cana.function_outputs.two_symbol`.

Public symbols are loaded lazily so importing a single helper does not
force construction of the full dependency graph during package init.
"""
from __future__ import annotations

__all__ = [
    "shared_stem",
    "multinomial_orbit_size",
    "same_symbols_groups",
    "try_full_orbit_two_symbol",
    "find_two_symbols",
    "find_two_symbols_v2",
    "computes_ts_coverage",
]

_LAZY_EXPORTS = {
    "shared_stem": ("cana.two_symbol.construct", "shared_stem"),
    "multinomial_orbit_size": (
        "cana.two_symbol.construct",
        "multinomial_orbit_size",
    ),
    "same_symbols_groups": ("cana.two_symbol.construct", "same_symbols_groups"),
    "try_full_orbit_two_symbol": (
        "cana.two_symbol.construct",
        "try_full_orbit_two_symbol",
    ),
    "find_two_symbols": ("cana.two_symbol.construct", "find_two_symbols"),
    "find_two_symbols_v2": ("cana.two_symbol.construct", "find_two_symbols_v2"),
    "computes_ts_coverage": ("cana.two_symbol.construct", "computes_ts_coverage"),
}


def __getattr__(name: str):
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr = target
    import importlib

    value = getattr(importlib.import_module(mod_name), attr)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
