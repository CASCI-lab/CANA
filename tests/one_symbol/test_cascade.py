# -*- coding: utf-8 -*-
"""Tests for expression cascade and BooleanFunction prime priority."""
from __future__ import annotations

import pytest

from cana.function_outputs.bit_lut import BitLut, MAX_DENSE_LUT_K
from cana.function_outputs import BooleanFunction
from cana.one_symbol.cascade import on_off_primes_from_expression
from cana.one_symbol.util import MAX_PRIMES


def test_cascade_rof_ok():
    result = on_off_primes_from_expression("a & !b")
    assert result.ok
    assert result.method == "rof"
    assert result.on_primes == [{"a": True, "b": False}]
    assert result.n_on == 1
    assert result.n_off == 2


def test_cascade_rof_too_many():
    # Product of 21 pairwise ORs → 2**21 ON primes.
    pairs = [f"(a{i} | b{i})" for i in range(21)]
    expr = " & ".join(pairs)
    result = on_off_primes_from_expression(expr, max_primes=1000)
    assert result.status == "too_many"
    assert result.method == "rof"
    assert result.n_on == 2**21
    assert result.on_primes is None


def test_cascade_non_rof_primer_or_unsuccessful():
    expr = "a & b | !a & c"
    try:
        import pysat  # noqa: F401
    except ImportError:
        pysat_ok = False
    else:
        pysat_ok = True

    if pysat_ok:
        result = on_off_primes_from_expression(expr)
        assert result.ok
        assert result.method == "primer"
        assert result.n_on == 3
    else:
        # Missing pysat: soft-fail, but must warn (not silent).
        with pytest.warns(UserWarning, match=r"Primer-B path skipped.*pysat"):
            result = on_off_primes_from_expression(expr)
        assert result.status == "unsuccessful"
        assert result.method == "primer"
        assert "pysat" in result.message.lower()


def test_cascade_warns_when_primer_raises_import_error(monkeypatch):
    from cana.one_symbol import cascade as cascade_mod

    def _boom(_expr, **_kwargs):
        raise ImportError("No module named 'pysat'")

    monkeypatch.setattr(
        "cana.one_symbol.primer.primer_on_off_primes", _boom
    )
    with pytest.warns(UserWarning, match=r"Primer-B path skipped.*pysat"):
        result = cascade_mod.on_off_primes_from_expression(
            "a & b | !a & c"
        )
    assert result.status == "unsuccessful"
    assert result.method == "primer"
    assert "pysat not installed" in result.message


def test_fo_rof_stores_schemata_without_lut():
    fo = BooleanFunction(positional_expression="x0 and not x1", k=2)
    assert fo.bit_lut is None
    schemata = fo.get_one_symbol_schemata()
    assert fo.bit_lut is None
    assert fo.one_symbol_is_prime_implicant is True
    # ON: x0 & !x1 → "10"; OFF: !x0 → "02", x1 → "21"
    assert schemata[1] == {"10"}
    assert schemata[0] == {"02", "21"}


def test_fo_cascade_miss_existing_bit_lut_uses_qm():
    # LUT-only FO skips the expression cascade and uses QM.
    src = BooleanFunction(
        positional_expression="(x0 and x1) or ((not x0) and x2)", k=3
    )
    lut = BitLut.from_sequence(src.get_bit_lut())
    fo = BooleanFunction(bit_lut=lut)
    assert fo.positional_expression is None
    schemata = fo.get_one_symbol_schemata()
    assert fo.one_symbol_is_prime_implicant is True
    assert len(schemata[1]) == 3


def test_fo_cascade_miss_builds_lut_when_k_small(monkeypatch):
    from cana.one_symbol.cascade import PrimesResult

    def _fail(_expr, **_kwargs):
        return PrimesResult(status="unsuccessful", message="forced")

    monkeypatch.setattr(
        "cana.one_symbol.cascade.on_off_primes_from_expression", _fail
    )

    fo = BooleanFunction(
        positional_expression="(x0 and x1) or ((not x0) and x2)", k=3
    )
    assert fo.bit_lut is None
    schemata = fo.get_one_symbol_schemata()
    assert fo.bit_lut is not None
    assert fo.one_symbol_is_prime_implicant is True
    assert len(schemata[1]) == 3


def test_fo_refuses_huge_k_after_cascade_miss(monkeypatch):
    from cana.one_symbol.cascade import PrimesResult

    def _fail(_expr, **_kwargs):
        return PrimesResult(status="unsuccessful", message="forced")

    monkeypatch.setattr(
        "cana.one_symbol.cascade.on_off_primes_from_expression", _fail
    )

    k = MAX_DENSE_LUT_K + 1
    names = " and ".join(f"x{i}" for i in range(k))
    fo = BooleanFunction(positional_expression=names, k=k)
    with pytest.raises(ValueError, match="MAX_DENSE_LUT_K"):
        fo.get_one_symbol_schemata()
    assert fo.bit_lut is None


def test_max_primes_constant():
    assert MAX_PRIMES == 1_000_000
