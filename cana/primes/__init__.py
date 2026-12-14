# -*- coding: utf-8 -*-
"""Deprecated alias of :mod:`cana.one_symbol`.

.. deprecated::
    Import from :mod:`cana.one_symbol` instead.
"""
import warnings

warnings.warn(
    "cana.primes is deprecated; use cana.one_symbol instead",
    DeprecationWarning,
    stacklevel=2,
)

from cana.one_symbol import *  # noqa: F401,F403
from cana.one_symbol import __all__  # noqa: F401
