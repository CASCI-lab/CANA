# -*- coding: utf-8 -*-
"""Full free-orbit two-symbol shortcut (no schematodes).

Detects the shared-stem + complete permutation orbit case on one polarity of
one-symbol primes and builds a two-symbol schema matching the
``find_two_symbols_v2`` return shape::

    [[representative_str, bubble_indices, same_symbols], ...]

Returns ``None`` when the shortcut does not apply (caller may fall through to
schematodes).
"""
from __future__ import annotations

from collections import Counter
from math import factorial
from typing import Iterable, List, Optional, Sequence, Tuple, Union

PiStr = str
TwoSymbolEntry = List  # [rep_str, bubble_indices, same_symbols]
TwoSymbolList = List[TwoSymbolEntry]

__all__ = [
    "shared_stem",
    "multinomial_orbit_size",
    "same_symbols_groups",
    "try_full_orbit_two_symbol",
]


def shared_stem(pis: Sequence[PiStr]) -> List[int]:
    """Return positions where every PI carries the same symbol."""
    if not pis:
        return []
    k = len(pis[0])
    if any(len(p) != k for p in pis):
        raise ValueError("all prime implicants must share the same length")
    shared: List[int] = []
    for i in range(k):
        sym = pis[0][i]
        if all(p[i] == sym for p in pis):
            shared.append(i)
    return shared


def multinomial_orbit_size(counts: Counter) -> int:
    """``n! / (c0! c1! c2! …)`` for symbol counts in a free substring."""
    n = sum(counts.values())
    if n == 0:
        return 1
    denom = 1
    for c in counts.values():
        denom *= factorial(c)
    return factorial(n) // denom


def same_symbols_groups(representative: Union[PiStr, Sequence[int]]) -> List[List[int]]:
    """Groups of indices sharing a symbol in *representative* with size ``> 1``.

    Matches the recipe in ``find_two_symbols_v2`` (symbols ``0, 1, 2``).
    """
    if isinstance(representative, str):
        reps = [int(c) for c in representative]
    else:
        reps = [int(c) for c in representative]
    same_symbols_all = [
        [i for i, _ in enumerate(reps) if reps[i] == x] for x in (0, 1, 2)
    ]
    return [x for x in same_symbols_all if len(x) > 1]


def _normalize_pis(prime_implicants: Iterable[Union[PiStr, Sequence[int]]]) -> List[PiStr]:
    out: List[PiStr] = []
    for pi in prime_implicants:
        if isinstance(pi, str):
            s = pi
        else:
            s = "".join(str(int(c)) for c in pi)
        if not s or any(c not in "012" for c in s):
            raise ValueError(
                "prime implicants must be non-empty strings over {{0,1,2}}; got {0!r}".format(
                    pi
                )
            )
        out.append(s)
    return out


def try_full_orbit_two_symbol(
    prime_implicants: Optional[Iterable[Union[PiStr, Sequence[int]]]] = None,
) -> Optional[TwoSymbolList]:
    """Try the shared-stem + full free-orbit two-symbol shortcut.

    Args:
        prime_implicants: One polarity of one-symbol primes (strings or int seqs).

    Returns:
        A ``find_two_symbols_v2``-shaped list on success; ``None`` if the
        shortcut does not apply. Empty input yields ``[]``. A single PI yields
        a trivial one-entry TS (empty bubbles).
    """
    if not prime_implicants:
        return []

    pis = sorted(set(_normalize_pis(prime_implicants)))
    if not pis:
        return []

    k = len(pis[0])
    if any(len(p) != k for p in pis):
        return None

    if len(pis) == 1:
        rep = pis[0]
        return [[rep, [], same_symbols_groups(rep)]]

    shared = shared_stem(pis)
    free = [i for i in range(k) if i not in set(shared)]
    if not free:
        # All positions identical across PIs, but multiple distinct strings —
        # inconsistent with uniqueness of full strings; refuse.
        return None

    free_parts = ["".join(p[i] for i in free) for p in pis]
    if len(set(free_parts)) != len(free_parts):
        return None  # free substrings not pairwise unique

    # Same symbol multiset across free parts.
    multisets = [Counter(part) for part in free_parts]
    ref = multisets[0]
    if any(m != ref for m in multisets[1:]):
        return None

    # Free block must use ≥ 2 distinct symbols.
    if len(ref) < 2:
        return None

    if len(pis) != multinomial_orbit_size(ref):
        return None

    rep = pis[0]  # lex-smallest after sorted(set(...))
    bubble_indices = [list(free)]  # free already ascending
    return [[rep, bubble_indices, same_symbols_groups(rep)]]
