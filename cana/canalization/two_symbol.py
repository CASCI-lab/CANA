# -*- coding: utf-8 -*-
"""Two-symbol schemata construction and coverage.

Builds two-symbol redesignations from one-symbol prime implicants:

1. Full free-orbit shortcut (shared stem + complete permutation orbit)
2. Else schematodes ``schemer``

Coverage helpers expand two-symbol entries back over the state space.
Representation convert/export for :class:`~cana.function_outputs.BooleanFunction`
lives in :mod:`cana.function_outputs.two_symbol`.
"""
from __future__ import annotations

import itertools
from collections import Counter, deque
from math import factorial
from typing import Iterable, List, Optional, Sequence, Union

import numpy as np
import schematodes as sc

from cana.canalization.boolean_canalization import __pi_covers
from cana.cutils import statenum_to_binstate

__all__ = [
    "shared_stem",
    "multinomial_orbit_size",
    "same_symbols_groups",
    "try_full_orbit_two_symbol",
    "find_two_symbols",
    "find_two_symbols_v2",
    "computes_ts_coverage",
]

PiStr = str
TwoSymbolEntry = List  # [rep_str, bubble_indices, same_symbols]
TwoSymbolList = List[TwoSymbolEntry]


# ---------------------------------------------------------------------------
# Full free-orbit bypass
# ---------------------------------------------------------------------------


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


def same_symbols_groups(
    representative: Union[PiStr, Sequence[int]],
) -> List[List[int]]:
    """Groups of indices sharing a symbol in *representative* with size ``> 1``.

    Symbols considered are ``0``, ``1``, and ``2`` (``#``).
    """
    if isinstance(representative, str):
        reps = [int(c) for c in representative]
    else:
        reps = [int(c) for c in representative]
    same_symbols_all = [
        [i for i, _ in enumerate(reps) if reps[i] == x] for x in (0, 1, 2)
    ]
    return [x for x in same_symbols_all if len(x) > 1]


def _normalize_pis(
    prime_implicants: Iterable[Union[PiStr, Sequence[int]]],
) -> List[PiStr]:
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
        A ``find_two_symbols``-shaped list on success; ``None`` if the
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
        return None

    free_parts = ["".join(p[i] for i in free) for p in pis]
    if len(set(free_parts)) != len(free_parts):
        return None

    multisets = [Counter(part) for part in free_parts]
    ref = multisets[0]
    if any(m != ref for m in multisets[1:]):
        return None

    if len(ref) < 2:
        return None

    if len(pis) != multinomial_orbit_size(ref):
        return None

    rep = pis[0]
    bubble_indices = [list(free)]
    return [[rep, bubble_indices, same_symbols_groups(rep)]]


# ---------------------------------------------------------------------------
# Construction (bypass then schematodes)
# ---------------------------------------------------------------------------


def find_two_symbols(
    k=1,
    prime_implicants=None,
    verbose=False,
    verbose_level=0,
    *,
    use_full_orbit=True,
):
    """Build two-symbol schematas from one-symbol prime implicants.

    Tries the full free-orbit shortcut first (when ``use_full_orbit``), then
    falls back to schematodes ``schemer``. Considers ``00`` / ``11`` as
    permutable symbols (Marques-Pita & Rocha [2013] redesignation).

    Args:
        k (int): Number of inputs.
        prime_implicants: One polarity of prime implicants (strings / seqs).
        verbose, verbose_level: Legacy verbosity flags (print only if verbose).
        use_full_orbit (bool): If ``True`` (default), try the full-orbit bypass
            before schematodes.

    Returns:
        list: ``[[representative_str, bubble_indices, same_symbols], ...]``.
    """
    if verbose or verbose_level > 0:
        print("Finding TS schematas...")

    if not prime_implicants:
        return []

    # Canonical order across processes (set iteration depends on PYTHONHASHSEED)
    prime_implicants = sorted(prime_implicants)

    if k == 0:
        return [[pi if isinstance(pi, str) else "".join(map(str, pi)), [], []]
                for pi in prime_implicants]

    if use_full_orbit:
        hit = try_full_orbit_two_symbol(prime_implicants)
        if hit is not None:
            return hit

    pi_rows = [[int(c) for c in pi] for pi in prime_implicants]
    tss = sc.schemer(pi_rows, max_symbol=2)
    TSf = []
    for c in tss:
        representative = c.redescribed_schemata[0]
        bubble_indices = c.bubble_indices
        representative_str = "".join(map(str, representative))
        TSf.append(
            [representative_str, bubble_indices, same_symbols_groups(representative)]
        )
    TSf.sort(key=lambda ts: (ts[0], repr(ts[1]), repr(ts[2])))
    return TSf


find_two_symbols_v2 = find_two_symbols


# ---------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------


def _expand_ts_logic(two_symbols, permut_indexes):
    """Expand a two-symbol schema to all covered one-symbol variations."""
    if isinstance(two_symbols, str):
        two_symbols = [list(two_symbols)]
    Q = deque()
    Q.extend(two_symbols)
    logics = []
    while Q:
        implicant = np.array(Q.pop())
        for idxs in permut_indexes:
            for vals in itertools.permutations(implicant[idxs], len(idxs)):
                _implicant = np.copy(implicant)
                _implicant[idxs] = vals
                if not (_implicant.tolist() in logics):
                    logics.append(_implicant.tolist())
                    Q.append(_implicant.tolist())
    return logics


def _ts_covers(two_symbol, permut_indexes, input, verbose=False):
    """True if *input* is covered by a two-symbol implicant (with permutations)."""
    if verbose:
        print("Evaluating permutation coverage")
    if not len(permut_indexes):
        if __pi_covers(two_symbol, input):
            return True
    else:
        for gen_implicant in _expand_ts_logic(two_symbol, permut_indexes):
            if __pi_covers(gen_implicant, input):
                return True
    return False


def computes_ts_coverage(k, outputs, two_symbols):
    """Compute input coverage by two-symbol schematas.

    Args:
        k (int): Number of inputs.
        outputs (list): LUT outputs.
        two_symbols: Per-polarity TS lists as returned by :func:`find_two_symbols`
            (indexable as ``two_symbols[0]`` / ``two_symbols[1]``).

    Returns:
        dict: Maps input binstates to lists of covering two-symbol entries.
    """
    ts_coverage = {}
    for statenum in range(2**k):
        binstate = statenum_to_binstate(statenum, base=k)
        ts_coverage[binstate] = covering_twosymbols = []
        output = int(outputs[statenum])
        if output == 2:
            output = [0, 1]
        else:
            output = [int(outputs[statenum])]
        for t in output:
            for implicant, permut_indxs, same_symbols_indxs in two_symbols[t]:
                if _ts_covers(implicant, permut_indxs, binstate):
                    covering_twosymbols.append(
                        (implicant, permut_indxs, same_symbols_indxs)
                    )
    return ts_coverage
