# -*- coding: utf-8 -*-
"""Old package paths still import and resolve to the new modules."""
import warnings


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
    assert not hasattr(old, "find_two_symbols")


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
