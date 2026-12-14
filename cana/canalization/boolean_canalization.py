# -*- coding: utf-8 -*-
"""Deprecated alias of :mod:`cana.one_symbol.quine_mccluskey`.

Also lazily re-exports two-symbol helpers for import compatibility.

.. deprecated::
    Import Quine–McCluskey helpers from :mod:`cana.one_symbol.quine_mccluskey`
    and two-symbol helpers from :mod:`cana.two_symbol`.
"""
import warnings

warnings.warn(
    "cana.canalization.boolean_canalization is deprecated; "
    "use cana.one_symbol.quine_mccluskey (and cana.two_symbol for TS helpers)",
    DeprecationWarning,
    stacklevel=2,
)

from cana.one_symbol.quine_mccluskey import (  # noqa: F401
    __pi_covers,
    computes_pi_coverage,
    find_implicants_qmOLD,
    make_transition_density_tables,
)

__all__ = [
    "make_transition_density_tables",
    "find_implicants_qmOLD",
    "computes_pi_coverage",
    "find_two_symbols",
    "find_two_symbols_v2",
    "computes_ts_coverage",
]

_TS_REEXPORTS = frozenset(
    ("computes_ts_coverage", "find_two_symbols", "find_two_symbols_v2")
)


def __getattr__(name):
    if name in _TS_REEXPORTS:
        from cana import two_symbol as _ts

        return getattr(_ts, name)
    raise AttributeError(
        "module {0!r} has no attribute {1!r}".format(__name__, name)
    )


def __dir__():
    return sorted(set(globals()) | _TS_REEXPORTS)
