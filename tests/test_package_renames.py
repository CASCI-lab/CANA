# -*- coding: utf-8 -*-
"""Old package paths still import and resolve to the new modules."""
import warnings

import pytest


def test_primes_shim_points_at_one_symbol():
    with pytest.warns(DeprecationWarning, match=r"cana\.primes"):
        import cana.primes as old
    import cana.one_symbol as new

    assert old.on_off_primes_from_expression is new.on_off_primes_from_expression
    assert old.MAX_PRIMES == new.MAX_PRIMES


def test_primes_cascade_shim():
    with pytest.warns(DeprecationWarning, match=r"cana\.primes\.cascade"):
        from cana.primes.cascade import on_off_primes_from_expression as old_fn
    from cana.one_symbol.cascade import on_off_primes_from_expression as new_fn

    assert old_fn is new_fn


def test_cboolean_shim_points_at_cquine():
    with pytest.warns(DeprecationWarning, match=r"cboolean_canalization"):
        import cana.canalization.cboolean_canalization as old
    import cana.one_symbol.cquine_mccluskey as new

    assert old.find_implicants_qm is new.find_implicants_qm


def test_boolean_canalization_shim_and_ts_reexport():
    with pytest.warns(DeprecationWarning, match=r"boolean_canalization"):
        import cana.canalization.boolean_canalization as old
    from cana.one_symbol.quine_mccluskey import find_implicants_qmOLD
    from cana.two_symbol import find_two_symbols_v2

    assert old.find_implicants_qmOLD is find_implicants_qmOLD
    assert old.find_two_symbols_v2 is find_two_symbols_v2


def test_two_symbol_shim():
    with pytest.warns(DeprecationWarning, match=r"cana\.canalization\.two_symbol"):
        from cana.canalization.two_symbol import find_two_symbols
    from cana.two_symbol import find_two_symbols as new_fn

    assert find_two_symbols is new_fn


def test_canalizing_map_shims():
    with pytest.warns(DeprecationWarning, match=r"canalizing_map"):
        from cana.canalization.canalizing_map import build_canalizing_map as old_build
    from cana.graphs.canalizing_map import build_canalizing_map as new_build

    assert old_build is new_build

    with pytest.warns(DeprecationWarning, match=r"cm_simplify"):
        from cana.canalization.cm_simplify import simplify_canalizing_map as old_simp
    from cana.graphs.canalizing_map.simplify import (
        simplify_canalizing_map as new_simp,
    )

    assert old_simp is new_simp

    with pytest.warns(DeprecationWarning, match=r"cm_lut"):
        from cana.canalization.cm_lut import lut_from_canalizing_map as old_lut
    from cana.graphs.canalizing_map.lut import lut_from_canalizing_map as new_lut

    assert old_lut is new_lut


def test_canalization_package_warns():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        import importlib
        import cana.canalization as pkg

        importlib.reload(pkg)
    assert any(
        issubclass(w.category, DeprecationWarning)
        and "cana.canalization is deprecated" in str(w.message)
        for w in caught
    )
