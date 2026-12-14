# -*- coding: utf-8 -*-
"""One-symbol schemata: expression primes and LUT Quine–McCluskey.

Expression → prime implicants via syntactic ROF, Primer-B, and cascade
(:mod:`~cana.one_symbol.cascade`).  Dense-LUT Quine–McCluskey lives in
:mod:`~cana.one_symbol.quine_mccluskey` (Python) and
:mod:`~cana.one_symbol.cquine_mccluskey` (Cython).

Representation convert/export for :class:`~cana.function_outputs.BooleanFunction`
stays in :mod:`cana.function_outputs.one_symbol`.

Wall-clock timeouts are not part of this package; see ``dev/high_k.timing``.

Public symbols are loaded lazily so importing
:mod:`~cana.one_symbol.quine_mccluskey` / :mod:`~cana.one_symbol.cquine_mccluskey`
does not pull expression/IO dependencies (avoids import cycles with
:mod:`cana.boolean_node` and :mod:`cana.two_symbol`).
"""
from __future__ import annotations

__all__ = [
    "LogicNode",
    "ast_leaf_polarities",
    "ast_variable_names",
    "invert_ast",
    "expression_to_ast",
    "CascadeMethod",
    "CascadeStatus",
    "PrimesResult",
    "on_off_primes_from_expression",
    "primer_on_off_primes",
    "SafeNetworkPrimes",
    "check_syntactic_rof",
    "check_syntactic_rof_ast",
    "count_on_off_primes",
    "count_rof_primes",
    "generate_rof_primes",
    "iter_on_off_primes",
    "require_syntactic_rof_ast",
    "MAX_PRIMES",
    "MAX_PRIMER_PRIMES",
    "MAX_PRIMER_PAREN_DEPTH",
    "MAX_SAFE_PAREN_DEPTH",
    "OnOffPrimes",
    "PrimeDict",
    "expr_to_pysat_formula",
    "one_symbol_to_primes",
    "paren_nesting_depth",
    "primes_to_one_symbol",
    "refuse_extreme_nesting",
]

_LAZY_EXPORTS = {
    "LogicNode": ("cana.function_outputs.ast", "LogicNode"),
    "ast_leaf_polarities": ("cana.function_outputs.ast", "ast_leaf_polarities"),
    "ast_variable_names": ("cana.function_outputs.ast", "ast_variable_names"),
    "invert_ast": ("cana.function_outputs.ast", "invert_ast"),
    "expression_to_ast": ("cana.function_outputs.ast", "expression_to_ast"),
    "check_syntactic_rof": ("cana.function_properties.rof", "check_syntactic_rof"),
    "check_syntactic_rof_ast": (
        "cana.function_properties.rof",
        "check_syntactic_rof_ast",
    ),
    "require_syntactic_rof_ast": (
        "cana.function_properties.rof",
        "require_syntactic_rof_ast",
    ),
    "CascadeMethod": ("cana.one_symbol.cascade", "CascadeMethod"),
    "CascadeStatus": ("cana.one_symbol.cascade", "CascadeStatus"),
    "PrimesResult": ("cana.one_symbol.cascade", "PrimesResult"),
    "on_off_primes_from_expression": (
        "cana.one_symbol.cascade",
        "on_off_primes_from_expression",
    ),
    "primer_on_off_primes": ("cana.one_symbol.primer", "primer_on_off_primes"),
    "SafeNetworkPrimes": ("cana.one_symbol.rof_primes", "SafeNetworkPrimes"),
    "count_on_off_primes": ("cana.one_symbol.rof_primes", "count_on_off_primes"),
    "count_rof_primes": ("cana.one_symbol.rof_primes", "count_rof_primes"),
    "generate_rof_primes": ("cana.one_symbol.rof_primes", "generate_rof_primes"),
    "iter_on_off_primes": ("cana.one_symbol.rof_primes", "iter_on_off_primes"),
    "MAX_PRIMES": ("cana.one_symbol.util", "MAX_PRIMES"),
    "MAX_PRIMER_PAREN_DEPTH": ("cana.one_symbol.util", "MAX_PRIMER_PAREN_DEPTH"),
    "MAX_SAFE_PAREN_DEPTH": ("cana.one_symbol.util", "MAX_SAFE_PAREN_DEPTH"),
    "OnOffPrimes": ("cana.one_symbol.util", "OnOffPrimes"),
    "PrimeDict": ("cana.one_symbol.util", "PrimeDict"),
    "expr_to_pysat_formula": ("cana.one_symbol.util", "expr_to_pysat_formula"),
    "one_symbol_to_primes": ("cana.one_symbol.util", "one_symbol_to_primes"),
    "paren_nesting_depth": ("cana.one_symbol.util", "paren_nesting_depth"),
    "primes_to_one_symbol": ("cana.one_symbol.util", "primes_to_one_symbol"),
    "refuse_extreme_nesting": ("cana.one_symbol.util", "refuse_extreme_nesting"),
}


def __getattr__(name: str):
    if name == "MAX_PRIMER_PRIMES":
        value = __getattr__("MAX_PRIMES")
        globals()[name] = value
        return value
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr = target
    import importlib

    value = getattr(importlib.import_module(mod_name), attr)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
