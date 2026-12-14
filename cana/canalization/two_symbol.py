# -*- coding: utf-8 -*-
"""Deprecated alias of :mod:`cana.two_symbol`.

.. deprecated::
    Import from :mod:`cana.two_symbol` instead.
"""
import warnings

warnings.warn(
    "cana.canalization.two_symbol is deprecated; use cana.two_symbol instead",
    DeprecationWarning,
    stacklevel=2,
)

from cana.two_symbol import *  # noqa: F401,F403
from cana.two_symbol import __all__  # noqa: F401
