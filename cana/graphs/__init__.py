# -*- coding: utf-8 -*-
"""NetworkX graph builders derived from Boolean networks.

Submodules:

- :mod:`~cana.graphs.interaction_graph` — wiring / interaction topology
  (optionally signed)
- :mod:`~cana.graphs.effective_graph` — edge-effectiveness weighted digraphs
  and conditioned variants
- :mod:`~cana.graphs.activity_graph` — activity-weighted digraphs
  (optionally signed)
- :mod:`~cana.graphs.canalizing_map` — canalizing map (CM/DCM) build,
  simplify, and LUT round-trip

Network digraph builders are loaded lazily so importing
:mod:`cana.graphs.canalizing_map` (used by :mod:`cana.boolean_node`) does
not create an import cycle through the effective/activity graphs.
"""
from __future__ import annotations

__all__ = [
    "build_interaction_graph",
    "fill_wiring_signs",
    "build_effective_graph",
    "build_conditional_effective_graph",
    "build_activity_graph",
]

_LAZY_EXPORTS = {
    "build_interaction_graph": (
        "cana.graphs.interaction_graph",
        "build_interaction_graph",
    ),
    "fill_wiring_signs": (
        "cana.graphs.interaction_graph",
        "fill_wiring_signs",
    ),
    "build_effective_graph": (
        "cana.graphs.effective_graph",
        "build_effective_graph",
    ),
    "build_conditional_effective_graph": (
        "cana.graphs.effective_graph",
        "build_conditional_effective_graph",
    ),
    "build_activity_graph": (
        "cana.graphs.activity_graph",
        "build_activity_graph",
    ),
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
