# -*- coding: utf-8 -*-
"""Deprecated alias of :mod:`cana.one_symbol.cascade`.

.. deprecated::
    Import from :mod:`cana.one_symbol.cascade` instead.
"""
import warnings

warnings.warn(
    "cana.primes.cascade is deprecated; use cana.one_symbol.cascade instead",
    DeprecationWarning,
    stacklevel=2,
)

from cana.one_symbol.cascade import *  # noqa: F401,F403
from cana.one_symbol.cascade import __all__  # noqa: F401
