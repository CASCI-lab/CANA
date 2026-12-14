# -*- coding: utf-8 -*-
"""Deprecation-contract tests for aliases that still warn and forward."""
import pytest

from cana.boolean_network import BooleanNetwork
from cana.boolean_node import BooleanNode
from cana.function_outputs.bit_lut import BitLut
from cana.function_properties import SIGN_POSITIVE


def test_deprecated_utils_aliases():
    with pytest.warns(DeprecationWarning):
        from cana.utils import function_monotone

        assert function_monotone([0, 0, 0, 1]) is True
    with pytest.warns(DeprecationWarning):
        from cana.utils import input_monotone

        assert input_monotone([0, 1, 0, 0], 0, activation=-1) is True
    with pytest.warns(DeprecationWarning):
        from cana.utils import negate_LUT_input

        assert negate_LUT_input([1, 1, 0, 1], 0) == list(
            BitLut.from_sequence([1, 1, 0, 1]).negate_input(0)
        )


def test_check_compute_canalization_variables_deprecated():
    n = BooleanNode.from_bit_lut([0, 0, 0, 1], name="AND")
    with pytest.warns(DeprecationWarning, match="_check_compute_canalization_variables"):
        n._check_compute_canalization_variables(prime_implicants=True)
    assert n.function.one_symbol_schemata is not None
    with pytest.warns(DeprecationWarning, match="_check_compute_canalization_variables"):
        n._check_compute_canalization_variables(two_symbols=True)
    assert n.function.two_symbol_schemata is not None
    with pytest.warns(DeprecationWarning, match="_check_compute_canalization_variables"):
        n._check_compute_canalization_variables(pi_coverage=True)
    assert n._pi_coverage is not None
    with pytest.warns(DeprecationWarning, match="_check_compute_canalization_variables"):
        n._check_compute_canalization_variables(ts_coverage=True)
    assert n._ts_coverage is not None


def test_structural_graph_deprecated_alias():
    rules = "A *= A\nB *= A"
    network = BooleanNetwork.from_string_booleannet(rules, keep_constants=True)
    with pytest.warns(DeprecationWarning, match="structural_graph"):
        sg = network.structural_graph()
    assert sg.graph["signs_computed"] is False
    with pytest.warns(DeprecationWarning, match="signed_interaction_graph"):
        sig = network.signed_interaction_graph()
    assert sig.graph["signs_computed"] is True
    assert sig[0][1]["sign"] == SIGN_POSITIVE
