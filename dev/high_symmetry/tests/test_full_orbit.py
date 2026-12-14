# -*- coding: utf-8 -*-
"""Unit tests for the full free-orbit two-symbol shortcut."""
from __future__ import annotations

import pytest

from high_symmetry.bypass import try_two_symbols_bypass
from high_symmetry.full_orbit import (
    multinomial_orbit_size,
    shared_stem,
    try_full_orbit_two_symbol,
)
from high_symmetry.paths import ensure_cana_on_path

ensure_cana_on_path()

from cana.canalization.two_symbol import find_two_symbols_v2  # noqa: E402


def _pure_or_pis(k: int) -> list[str]:
    pis = []
    for i in range(k):
        s = ["2"] * k
        s[i] = "1"
        pis.append("".join(s))
    return pis


def _normalize_ts(ts):
    """Canonicalize TS list for set-equality comparison."""
    out = []
    for rep, bubbles, same in ts:
        bub = frozenset(tuple(b) for b in bubbles)
        sm = frozenset(tuple(g) for g in same)
        out.append((rep, bub, sm))
    return sorted(out)


def test_multinomial_orbit_size():
    from collections import Counter

    assert multinomial_orbit_size(Counter("122")) == 3
    assert multinomial_orbit_size(Counter("1122")) == 6  # 4!/(2!2!)
    assert multinomial_orbit_size(Counter("1" + "2" * 6)) == 7


def test_shared_stem_example():
    pis = ["122000", "212000", "221000"]
    assert shared_stem(pis) == [3, 4, 5]


def test_shared_suffix_full_orbit():
    pis = ["122000", "212000", "221000"]
    ts = try_full_orbit_two_symbol(pis)
    assert ts is not None
    assert len(ts) == 1
    rep, bubbles, same = ts[0]
    assert rep == "122000"
    assert bubbles == [[0, 1, 2]]
    assert [3, 4, 5] in same
    assert [1, 2] in same


def test_pure_or_hits():
    for k in range(2, 9):
        ts = try_full_orbit_two_symbol(_pure_or_pis(k))
        assert ts is not None, k
        rep, bubbles, _same = ts[0]
        assert bubbles == [list(range(k))]
        assert rep == "1" + "2" * (k - 1)


def test_incomplete_orbit_misses():
    # 5 of 6 distinct perms of multiset {1,1,2,2} → not a full orbit
    almost = ["1122", "1212", "1221", "2112", "2121"]
    assert try_full_orbit_two_symbol(almost) is None
    # Dropping from a small OR can shrink the free set into a smaller full
    # orbit (valid hit): e.g. {122,212} shares a trailing 2 → swap on [0,1].
    assert try_full_orbit_two_symbol(["122", "212"]) is not None


def test_unrelated_pis_miss():
    assert try_full_orbit_two_symbol(["1100", "0011"]) is None


def test_duplicate_pis_collapse_to_singleton():
    # set() collapses duplicates before the free-orbit guards
    ts = try_full_orbit_two_symbol(["111", "111"])
    assert ts == [["111", [], [[0, 1, 2]]]]


def test_empty_and_singleton():
    assert try_full_orbit_two_symbol([]) == []
    assert try_full_orbit_two_symbol(None) == []
    ts = try_full_orbit_two_symbol(["101"])
    assert ts == [["101", [], [[0, 2]]]]


def test_or_with_shared_not():
    # (x0|x1|x2) & ~x3 → ON primes 1220, 2120, 2210
    pis = ["1220", "2120", "2210"]
    ts = try_full_orbit_two_symbol(pis)
    assert ts is not None
    rep, bubbles, same = ts[0]
    assert rep == "1220"
    assert bubbles == [[0, 1, 2]]
    assert [1, 2] in same  # the two '2's in rep


@pytest.mark.parametrize("k", list(range(2, 7)))
def test_matches_find_two_symbols_v2_pure_or(k):
    pis = _pure_or_pis(k)
    bypass = try_full_orbit_two_symbol(pis)
    # Schemer-only path (bypass disabled) for equality with the shortcut
    legacy = find_two_symbols_v2(k=k, prime_implicants=pis, use_full_orbit=False)
    assert bypass is not None
    assert _normalize_ts(bypass) == _normalize_ts(legacy)


def test_matches_find_two_symbols_v2_shared_suffix():
    pis = ["122000", "212000", "221000"]
    bypass = try_full_orbit_two_symbol(pis)
    legacy = find_two_symbols_v2(k=6, prime_implicants=pis, use_full_orbit=False)
    assert _normalize_ts(bypass) == _normalize_ts(legacy)


def test_bypass_polarities_independent():
    on = _pure_or_pis(3)
    off = ["000"]  # singleton OFF
    ts0, ts1, meta = try_two_symbols_bypass(off, on)
    assert meta["both_hit"] is True
    assert ts0 == [["000", [], [[0, 1, 2]]]]
    assert ts1 is not None and ts1[0][1] == [[0, 1, 2]]


def test_bypass_miss_on_one_side():
    on = ["1100", "0011"]  # not full orbit
    off = ["0000"]
    ts0, ts1, meta = try_two_symbols_bypass(off, on)
    assert meta["off_hit"] is True
    assert meta["on_hit"] is False
    assert ts1 is None
