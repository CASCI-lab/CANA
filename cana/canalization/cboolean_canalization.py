# -*- coding: utf-8 -*-
"""Deprecated alias of :mod:`cana.one_symbol.cquine_mccluskey`.

.. deprecated::
    Import from :mod:`cana.one_symbol.cquine_mccluskey` instead.
"""
import warnings

warnings.warn(
    "cana.canalization.cboolean_canalization is deprecated; "
    "use cana.one_symbol.cquine_mccluskey instead",
    DeprecationWarning,
    stacklevel=2,
)

from cana.one_symbol.cquine_mccluskey import *  # noqa: F401,F403
