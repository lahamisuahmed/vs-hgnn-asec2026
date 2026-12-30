from __future__ import annotations

import torch

from vsagnn.data.graph_builder import GraphBuilder
from vsagnn.data.semantic_graph import EDGE_TYPES, decode_src_span
from vsagnn.data.types import ContractRecord, VULNERABILITY_TYPES


SOURCE = """
pragma solidity ^0.8.19;
contract Base {}
contract C is Base {
  uint x;
  modifier onlyOwner() { _; }
  function g() internal {}
  function f(address a) public onlyOwner {
    uint y = 1;
    y = y + 1;
    if (y > 1) { g(); } else { a.call(""); }
    while (y < 4) { y = y + 1; }
    x = y;
    a.delegatecall("");
  }
}
"""


def _src(fragment: str) -> str:
    start = SOURCE.index(fragment)
    return f"{start}:{len(fragment)}:0"


def _identifier(name: str, fragment: str | None = None):
    return {"nodeType": "Identifier", "name": name, "src": _src(fragment or name)}


def _member(expr, member: str, fragment: str):
    return {"nodeType": "MemberAccess", "expression": expr, "memberName": member, "src": _src(fragment)}


def _call(expression, fragment: str):
    return {"nodeType": "FunctionCall", "expression": expression, "arguments": [], "src": _src(fragment)}


def _assignment(name: str, fragment: str):
    return {
        "nodeType": "ExpressionStatement",
        "src": _src(fragment),
        "expression": {
            "nodeType": "Assignment",
            "operator": "=",
            "leftHandSide": _identifier(name, fragment.split("=")[0].strip()),
            "rightHandSide": _identifier("y", "y"),
            "src": _src(fragment),
        },
    }


def _ast():
    y_decl = {
        "nodeType": "VariableDeclarationStatement",
        "src": _src("uint y = 1;"),
        "declarations": [{"nodeType": "VariableDeclaration", "name": "y", "src": _src("y = 1")}],
        "initialValue": {"nodeType": "Literal", "kind": "number", "value": "1", "src": _src("1")},
    }
    y_assign = {
        "nodeType": "ExpressionStatement",
        "src": _src("y = y + 1;"),
        "expression": {
            "nodeType": "Assignment",
            "operator": "=",
            "leftHandSide": _identifier("y", "y ="),
            "rightHandSide": _identifier("y", "y + 1"),
            "src": _src("y = y + 1"),
        },
    }
    true_call = {"nodeType": "ExpressionStatement", "src": _src("g();"), "expression": _call(_identifier("g", "g"), "g()")}
    false_call = {
        "nodeType": "ExpressionStatement",
        "src": _src('a.call("");'),
        "expression": _call(_member(_identifier("a", "a.call"), "call", "a.call"), 'a.call("")'),
    }
    if_stmt = {
        "nodeType": "IfStatement",
        "src": _src('if (y > 1) { g(); } else { a.call(""); }'),
        "condition": _identifier("y", "y > 1"),
        "trueBody": {"nodeType": "Block", "src": _src("{ g(); }"), "statements": [true_call]},
        "falseBody": {"nodeType": "Block", "src": _src('{ a.call(""); }'), "statements": [false_call]},
    }
    loop_body_stmt = {
        "nodeType": "ExpressionStatement",
        "src": _src("y = y + 1;"),
        "expression": {
            "nodeType": "Assignment",
            "operator": "=",
            "leftHandSide": _identifier("y", "y ="),
            "rightHandSide": _identifier("y", "y + 1"),
            "src": _src("y = y + 1"),
        },
    }
    while_stmt = {
        "nodeType": "WhileStatement",
        "src": _src("while (y < 4) { y = y + 1; }"),
        "condition": _identifier("y", "y < 4"),
        "body": {"nodeType": "Block", "src": _src("{ y = y + 1; }"), "statements": [loop_body_stmt]},
    }
    state_update = _assignment("x", "x = y;")
    delegate_call = {
        "nodeType": "ExpressionStatement",
        "src": _src('a.delegatecall("");'),
        "expression": _call(_member(_identifier("a", "a.delegatecall"), "delegatecall", "a.delegatecall"), 'a.delegatecall("")'),
    }
    return {
        "nodeType": "SourceUnit",
        "src": f"0:{len(SOURCE)}:0",
        "nodes": [
            {"nodeType": "ContractDefinition", "name": "Base", "src": _src("contract Base {}"), "nodes": []},
            {
                "nodeType": "ContractDefinition",
                "name": "C",
                "src": _src("contract C is Base"),
                "baseContracts": [{"nodeType": "InheritanceSpecifier", "src": _src("Base"), "baseName": {"nodeType": "IdentifierPath", "name": "Base", "src": _src("Base")}}],
                "nodes": [
                    {"nodeType": "VariableDeclaration", "name": "x", "stateVariable": True, "src": _src("uint x")},
                    {"nodeType": "ModifierDefinition", "name": "onlyOwner", "src": _src("modifier onlyOwner()"), "body": {"nodeType": "Block", "src": _src("{ _; }"), "statements": []}},
                    {"nodeType": "FunctionDefinition", "name": "g", "src": _src("function g() internal"), "body": {"nodeType": "Block", "src": _src("{}"), "statements": []}},
                    {
                        "nodeType": "FunctionDefinition",
                        "name": "f",
                        "visibility": "public",
                        "src": _src("function f(address a) public onlyOwner"),
                        "modifiers": [{"nodeType": "ModifierInvocation", "src": _src("onlyOwner"), "modifierName": {"nodeType": "Identifier", "name": "onlyOwner", "src": _src("onlyOwner")}}],
                        "body": {"nodeType": "Block", "src": _src("{\n    uint y = 1;"), "statements": [y_decl, y_assign, if_stmt, while_stmt, state_update, delegate_call]},
                    },
                ],
            },
        ],
    }


def _build(monkeypatch):
    from vsagnn.data import graph_builder as gb

    monkeypatch.setattr(gb, "choose_compiler_version", lambda source_code, default="0.8.19": "0.8.19")
    monkeypatch.setattr(gb, "compile_ast", lambda source_code, version: _ast())
    record = ContractRecord("fixture", SOURCE, {v: 0 for v in VULNERABILITY_TYPES})
    return GraphBuilder().build(record)


def _edge_counts(data):
    names = [EDGE_TYPES[int(i)] for i in data.edge_type.tolist()]
    return {name: names.count(name) for name in set(names)}


def test_source_fragment_extraction():
    span, fragment = decode_src_span(_src("uint y = 1;"), SOURCE)
    assert span.endswith(":0")
    assert fragment == "uint y = 1;"


def test_semantic_edges_for_solidity_fixture(monkeypatch):
    data = _build(monkeypatch)
    counts = _edge_counts(data)
    assert counts["AST_parent"] > 0
    assert counts["CFG_next"] >= 5
    assert counts["CFG_branch"] >= 3
    assert counts["CFG_loop_back"] >= 1
    assert counts["CALL_internal"] >= 1
    assert counts["CALL_external"] >= 1
    assert counts["CALL_delegate"] >= 1
    assert counts["DFG_def_use"] >= 1
    assert counts["DFG_state_read"] >= 1
    assert counts["DFG_state_update"] >= 1
    assert counts["MODIFIER_APPLIES"] >= 1
    assert counts["INHERITS"] >= 1
    assert any(node["nodeType"] == "VariableDeclarationStatement" for node in data.node_metadata)
    assert not any(src == dst and EDGE_TYPES[int(t)] in {"CALL_external", "CALL_delegate", "CALL_static"} for (src, dst), t in zip(data.edge_index.t().tolist(), data.edge_type.tolist()))


def test_node_features_are_deterministic(monkeypatch):
    first = _build(monkeypatch)
    second = _build(monkeypatch)
    assert torch.equal(first.x, second.x)
