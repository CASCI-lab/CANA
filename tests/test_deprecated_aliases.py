"""Deprecated PyPI 1.0.0 aliases that funnel into the modern hub API."""
import warnings

import pytest

from cana.boolean_network import BooleanNetwork
from cana.boolean_node import BooleanNode
from cana.io import normalize_format

RULES = "\n".join(
    [
        "A *= A",
        "B *= A and B",
    ]
)

LOGIC = {
    0: {"name": "A", "in": [0], "out": [0, 1]},
    1: {"name": "B", "in": [0, 1], "out": [0, 0, 0, 1]},
}


def test_normalize_format_logical_and_boolean_aliases():
    assert normalize_format("logical") == "booleannet"
    assert normalize_format("boolean") == "booleannet"
    assert normalize_format("booleannet") == "booleannet"


def test_from_string_boolean_alias():
    modern = BooleanNetwork.from_string_booleannet(RULES, keep_constants=True)
    with pytest.warns(DeprecationWarning, match="from_string_boolean"):
        legacy = BooleanNetwork.from_string_boolean(RULES, keep_constants=True)
    assert legacy.Nnodes == modern.Nnodes
    for a, b in zip(legacy.nodes, modern.nodes):
        assert a.name == b.name
        assert list(a.function) == list(b.function)
        assert a.inputs == b.inputs


def test_from_string_type_logical():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        bn = BooleanNetwork.from_string(RULES, type="logical", keep_constants=True)
    assert bn.Nnodes == 2
    assert list(bn.nodes[1].function) == [0, 0, 0, 1]


def test_from_dict_and_logic_kwarg():
    modern = BooleanNetwork.from_nodes(
        [
            BooleanNode(id=0, name="A", k=1, inputs=[0], outputs=[0, 1]),
            BooleanNode(id=1, name="B", k=2, inputs=[0, 1], outputs=[0, 0, 0, 1]),
        ],
        name="and",
        keep_constants=True,
    )
    with pytest.warns(DeprecationWarning, match="from_dict"):
        from_dict = BooleanNetwork.from_dict(LOGIC, name="and", keep_constants=True)
    with pytest.warns(DeprecationWarning, match="logic="):
        from_logic = BooleanNetwork(name="and", logic=LOGIC, keep_constants=True)

    for legacy in (from_dict, from_logic):
        assert legacy.Nnodes == modern.Nnodes
        assert legacy.name == "and"
        for a, b in zip(legacy.nodes, modern.nodes):
            assert a.name == b.name
            assert a.inputs == b.inputs
            assert list(a.function) == list(b.function)


def test_logic_and_nodes_mutually_exclusive():
    nodes = [BooleanNode(id=0, name="A", k=0, inputs=[], outputs=[0])]
    with pytest.warns(DeprecationWarning, match="logic="):
        with pytest.raises(ValueError, match="only one of nodes= or logic="):
            BooleanNetwork(nodes=nodes, logic=LOGIC)


def test_logic_property():
    bn = BooleanNetwork.from_nodes(
        [
            BooleanNode(id=0, name="A", k=1, inputs=[0], outputs=[0, 1]),
            BooleanNode(id=1, name="B", k=2, inputs=[0, 1], outputs=[0, 0, 0, 1]),
        ]
    )
    with pytest.warns(DeprecationWarning, match="BooleanNetwork.logic"):
        logic = bn.logic
    assert logic[0]["name"] == "A"
    assert logic[0]["in"] == [0]
    assert logic[0]["out"] == [0, 1]
    assert logic[1]["name"] == "B"
    assert logic[1]["in"] == [0, 1]
    assert logic[1]["out"] == [0, 0, 0, 1]


def test_from_output_list_alias():
    modern = BooleanNode.from_bit_lut([0, 0, 0, 1], name="AND", inputs=[0, 1])
    with pytest.warns(DeprecationWarning, match="from_output_list"):
        legacy = BooleanNode.from_output_list(
            outputs=[0, 0, 0, 1], name="AND", inputs=[0, 1]
        )
    assert legacy.name == modern.name
    assert legacy.k == modern.k
    assert legacy.inputs == modern.inputs
    assert list(legacy.function) == list(modern.function)
