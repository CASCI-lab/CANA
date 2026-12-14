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


def _import_canalization_shim(module_name: str):
    """Import a deprecated canalization submodule; return (module, warning texts).

    Importing any ``cana.canalization.*`` submodule also runs the package
    ``__init__`` once, which emits its own DeprecationWarning. Capture both.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        module = __import__(module_name, fromlist=["*"])
    texts = [
        str(w.message)
        for w in caught
        if issubclass(w.category, DeprecationWarning)
    ]
    return module, texts


def test_cboolean_shim_points_at_cquine():
    old, texts = _import_canalization_shim(
        "cana.canalization.cboolean_canalization"
    )
    assert any("cboolean_canalization" in t for t in texts)
    import cana.one_symbol.cquine_mccluskey as new

    assert old.find_implicants_qm is new.find_implicants_qm


def test_boolean_canalization_shim_and_ts_reexport():
    old, texts = _import_canalization_shim(
        "cana.canalization.boolean_canalization"
    )
    assert any("boolean_canalization" in t for t in texts)
    from cana.one_symbol.quine_mccluskey import find_implicants_qmOLD
    from cana.two_symbol import find_two_symbols_v2

    assert old.find_implicants_qmOLD is find_implicants_qmOLD
    assert old.find_two_symbols_v2 is find_two_symbols_v2


def test_two_symbol_shim():
    old, texts = _import_canalization_shim("cana.canalization.two_symbol")
    assert any("cana.canalization.two_symbol" in t for t in texts)
    from cana.two_symbol import find_two_symbols as new_fn

    assert old.find_two_symbols is new_fn


def test_canalizing_map_shims():
    old_build_mod, texts = _import_canalization_shim(
        "cana.canalization.canalizing_map"
    )
    assert any("canalizing_map" in t for t in texts)
    from cana.graphs.canalizing_map import build_canalizing_map as new_build

    assert old_build_mod.build_canalizing_map is new_build

    old_simp_mod, texts = _import_canalization_shim(
        "cana.canalization.cm_simplify"
    )
    assert any("cm_simplify" in t for t in texts)
    from cana.graphs.canalizing_map.simplify import (
        simplify_canalizing_map as new_simp,
    )

    assert old_simp_mod.simplify_canalizing_map is new_simp

    old_lut_mod, texts = _import_canalization_shim("cana.canalization.cm_lut")
    assert any("cm_lut" in t for t in texts)
    from cana.graphs.canalizing_map.lut import lut_from_canalizing_map as new_lut

    assert old_lut_mod.lut_from_canalizing_map is new_lut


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
