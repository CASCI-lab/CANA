# -*- coding: utf-8 -*-
"""Deprecated alias of :mod:`cana.graphs.canalizing_map.simplify`.

.. deprecated::
    Import from :mod:`cana.graphs.canalizing_map.simplify` instead.
"""
import warnings

warnings.warn(
    "cana.canalization.cm_simplify is deprecated; "
    "use cana.graphs.canalizing_map.simplify instead",
    DeprecationWarning,
    stacklevel=2,
)

from cana.graphs.canalizing_map.simplify import *  # noqa: F401,F403
