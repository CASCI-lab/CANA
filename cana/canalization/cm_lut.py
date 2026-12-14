# -*- coding: utf-8 -*-
"""Deprecated alias of :mod:`cana.graphs.canalizing_map.lut`.

.. deprecated::
    Import from :mod:`cana.graphs.canalizing_map.lut` instead.
"""
import warnings

warnings.warn(
    "cana.canalization.cm_lut is deprecated; "
    "use cana.graphs.canalizing_map.lut instead",
    DeprecationWarning,
    stacklevel=2,
)

from cana.graphs.canalizing_map.lut import *  # noqa: F401,F403
