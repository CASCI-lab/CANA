# -*- coding: utf-8 -*-
"""Deprecated alias of :mod:`cana.graphs.canalizing_map`.

.. deprecated::
    Import from :mod:`cana.graphs.canalizing_map` instead.
"""
import warnings

warnings.warn(
    "cana.canalization.canalizing_map is deprecated; "
    "use cana.graphs.canalizing_map instead",
    DeprecationWarning,
    stacklevel=2,
)

from cana.graphs.canalizing_map import *  # noqa: F401,F403
from cana.graphs.canalizing_map import __all__  # noqa: F401
