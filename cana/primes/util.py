# -*- coding: utf-8 -*-
"""Deprecated alias of :mod:`cana.one_symbol.util`.

.. deprecated::
    Import from :mod:`cana.one_symbol.util` instead.
"""
import warnings

warnings.warn(
    "cana.primes.util is deprecated; use cana.one_symbol.util instead",
    DeprecationWarning,
    stacklevel=2,
)

from cana.one_symbol.util import *  # noqa: F401,F403
from cana.one_symbol.util import __all__  # noqa: F401
