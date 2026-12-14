# -*- coding: utf-8 -*-
"""Deprecated alias of :mod:`cana.one_symbol.rof_primes`.

.. deprecated::
    Import from :mod:`cana.one_symbol.rof_primes` instead.
"""
import warnings

warnings.warn(
    "cana.primes.rof_primes is deprecated; use cana.one_symbol.rof_primes instead",
    DeprecationWarning,
    stacklevel=2,
)

from cana.one_symbol.rof_primes import *  # noqa: F401,F403
from cana.one_symbol.rof_primes import __all__  # noqa: F401
