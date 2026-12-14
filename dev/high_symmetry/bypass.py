# -*- coding: utf-8 -*-
"""Polarity-aware wrapper around the full free-orbit two-symbol shortcut."""
from __future__ import annotations

from typing import Any, Dict, Iterable, Optional, Sequence, Tuple, Union

from high_symmetry.full_orbit import TwoSymbolList, try_full_orbit_two_symbol

PiLike = Union[str, Sequence[int]]

__all__ = ["try_two_symbols_bypass"]


def try_two_symbols_bypass(
    pi0: Optional[Iterable[PiLike]] = None,
    pi1: Optional[Iterable[PiLike]] = None,
) -> Tuple[Optional[TwoSymbolList], Optional[TwoSymbolList], Dict[str, Any]]:
    """Apply the full-orbit bypass independently to OFF (``pi0``) and ON (``pi1``).

    Returns:
        ``(ts0, ts1, meta)`` where each ``ts*`` is either a two-symbol list
        (including ``[]`` for an empty cover), or ``None`` when that polarity
        is not a full-orbit case. ``meta`` records per-polarity hit flags::

            {"off_hit": bool, "on_hit": bool, "both_hit": bool}
    """
    raw0 = list(pi0) if pi0 is not None else []
    raw1 = list(pi1) if pi1 is not None else []

    # Empty cover is a successful trivial bypass ([]), not a miss.
    if not raw0:
        ts0: Optional[TwoSymbolList] = []
        off_hit = True
    else:
        ts0 = try_full_orbit_two_symbol(raw0)
        off_hit = ts0 is not None

    if not raw1:
        ts1: Optional[TwoSymbolList] = []
        on_hit = True
    else:
        ts1 = try_full_orbit_two_symbol(raw1)
        on_hit = ts1 is not None

    meta = {
        "off_hit": off_hit,
        "on_hit": on_hit,
        "both_hit": off_hit and on_hit,
    }
    return ts0, ts1, meta
