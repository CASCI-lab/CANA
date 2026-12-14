# -*- coding: utf-8 -*-
"""Deprecated alias of :mod:`cana.one_symbol.primer`.

.. deprecated::
    Import from :mod:`cana.one_symbol.primer` instead.
"""
import warnings

warnings.warn(
    "cana.primes.primer is deprecated; use cana.one_symbol.primer instead",
    DeprecationWarning,
    stacklevel=2,
)

from cana.one_symbol.primer import *  # noqa: F401,F403
from cana.one_symbol.primer import __all__  # noqa: F401
