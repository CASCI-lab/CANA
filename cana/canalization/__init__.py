# -*- coding: utf-8 -*-
"""Deprecated grab-bag package; split across one_symbol, two_symbol, and graphs.

.. deprecated::
    - Quine–McCluskey / primes → :mod:`cana.one_symbol`
    - Two-symbol construction → :mod:`cana.two_symbol`
    - Canalizing maps → :mod:`cana.graphs.canalizing_map`
"""
import warnings

warnings.warn(
    "cana.canalization is deprecated; use cana.one_symbol, cana.two_symbol, "
    "or cana.graphs.canalizing_map",
    DeprecationWarning,
    stacklevel=2,
)
