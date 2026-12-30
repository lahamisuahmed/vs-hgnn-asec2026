from __future__ import annotations

import functools
import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable


NODE_TYPES = ["Contract", "Function", "Modifier", "Statement", "Expression", "Variable"]

EDGE_TYPES = [
    "AST_parent",
    "CFG_next",
    "CFG_branch",
    "CFG_loop_back",
    "CALL_internal",
    "CALL_external",
    "CALL_delegate",
    "CALL_static",
    "DFG_def_use",
    "DFG_state_read",
    "DFG_state_update",
    "MODIFIER_APPLIES",
    "INHERITS",
]

EXECUTABLE_STATEMENTS = {
    "DoWhileStatement",
    "EmitStatement",
    "ExpressionStatement",
    "ForStatement",
    "IfStatement",
    "InlineAssembly",
    "PlaceholderStatement",
    "Return",
    "RevertStatement",
    "TryStatement",
    "UncheckedBlock",
    "VariableDeclarationStatement",
    "WhileStatement",
}

STRUCTURED_FIELDS = (
    "nodeType",
    "name",
    "visibility",
    "stateMutability",
    "operator",
    "kind",
    "typeDescriptions",
)


@dataclass
class SemanticNode:
    idx: int
    category: str
    ast: dict[str, Any]
    parent: int | None
    src_span: str
    source_fragment: str
    fields: dict[str, str] = field(default_factory=dict)


@dataclass
class SemanticGraph:
    nodes: list[SemanticNode]
    edges: list[tuple[int, int, str]]
    metadata: dict[str, Any]


def decode_src_span(src: str | None, source_code: str, source_units: dict[int, str] | None = None) -> tuple[str, str]:
    """Decode Solidity AST src spans of the form start:length:fileIndex."""
    if not src:
        return "", ""
    parts = str(src).split(":")
    if len(parts) < 2:
        return str(src), ""
    try:
        start = int(parts[0])
        length = int(parts[1])
        file_index = int(parts[2]) if len(parts) > 2 and parts[2] else 0
    except ValueError:
        return str(src), ""
    source = (source_units or {}).get(file_index, source_code)
    if start < 0 or length < 0:
        return str(src), ""
    return str(src), source[start : start + length]


@functools.lru_cache(maxsize=1_000_000)
def _hash_token(token: str, width: int) -> tuple[int, float]:
    # Cached: identical output, but tokens/n-grams repeat massively across a corpus and
    # sha256 dominated graph-building time (≈90%) before caching.
    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % width
    sign = 1.0 if int(digest[8:10], 16) % 2 == 0 else -1.0
    return bucket, sign


def hashed_token_features(text: str, width: int) -> list[float]:
    """Return deterministic signed hashing features over source tokens and character n-grams."""
    values = [0.0] * width
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|0x[0-9A-Fa-f]+|\d+|==|!=|<=|>=|&&|\|\||[{}()[\].,;:+\-*/%<>=!]", text)
    grams: list[str] = []
    lowered = text.lower()
    for n in (3, 4, 5):
        grams.extend(lowered[i : i + n] for i in range(max(0, len(lowered) - n + 1)))
    for token in [f"tok:{t.lower()}" for t in tokens] + [f"ng:{g}" for g in grams]:
        bucket, sign = _hash_token(token, width)
        values[bucket] += sign
    norm = math.sqrt(sum(v * v for v in values))
    if norm:
        values = [v / norm for v in values]
    return values


def _iter_child_items(node: dict[str, Any]) -> Iterable[tuple[str, dict[str, Any]]]:
    for key, value in node.items():
        if key in {"typeDescriptions"}:
            continue
        if isinstance(value, dict) and "nodeType" in value:
            yield key, value
        elif isinstance(value, list):
            for item in value:
                if isinstance(item, dict) and "nodeType" in item:
                    yield key, item


def _category(node_type: str) -> str:
    mapping = {
        "ContractDefinition": "Contract",
        "FunctionDefinition": "Function",
        "ModifierDefinition": "Modifier",
        "VariableDeclaration": "Variable",
    }
    if node_type in mapping:
        return mapping[node_type]
    if node_type in EXECUTABLE_STATEMENTS or node_type == "Block":
        return "Statement"
    return "Expression"


def _structured_fields(node: dict[str, Any]) -> dict[str, str]:
    fields: dict[str, str] = {}
    for key in STRUCTURED_FIELDS:
        value = node.get(key)
        if key == "typeDescriptions" and isinstance(value, dict):
            value = value.get("typeString") or value.get("typeIdentifier") or ""
        if value is not None:
            fields[key] = str(value)
    return fields


def _start(node: dict[str, Any]) -> int:
    try:
        return int(str(node.get("src", "")).split(":")[0])
    except (TypeError, ValueError):
        return 10**12


def _name_from_identifier_like(node: dict[str, Any]) -> str:
    node_type = node.get("nodeType")
    if node_type == "Identifier":
        return str(node.get("name") or "")
    if node_type == "MemberAccess":
        return str(node.get("memberName") or "")
    if node_type == "VariableDeclaration":
        return str(node.get("name") or "")
    if node_type == "IdentifierPath":
        return str(node.get("name") or "")
    return ""


def _first_executable(idx: int, nodes: list[SemanticNode], children: dict[int, list[int]]) -> int | None:
    node = nodes[idx].ast
    if node.get("nodeType") in EXECUTABLE_STATEMENTS:
        return idx
    for child in sorted(children.get(idx, []), key=lambda i: _start(nodes[i].ast)):
        found = _first_executable(child, nodes, children)
        if found is not None:
            return found
    return None


def _last_executable(idx: int, nodes: list[SemanticNode], children: dict[int, list[int]]) -> int | None:
    node = nodes[idx].ast
    result = idx if node.get("nodeType") in EXECUTABLE_STATEMENTS else None
    for child in sorted(children.get(idx, []), key=lambda i: _start(nodes[i].ast)):
        found = _last_executable(child, nodes, children)
        if found is not None:
            result = found
    return result


class SemanticGraphExtractor:
    """Extract a typed homogeneous relational graph from Solidity compiler ASTs."""

    def __init__(self, source_code: str):
        self.source_code = source_code
        self.nodes: list[SemanticNode] = []
        self.edges: list[tuple[int, int, str]] = []
        self.children: dict[int, list[int]] = {}
        self.function_defs: dict[str, int] = {}
        self.modifier_defs: dict[str, int] = {}
        self.contract_defs: dict[str, int] = {}
        self.state_vars: dict[str, int] = {}
        self.external_call_limitations: list[dict[str, Any]] = []

    def extract(self, ast: dict[str, Any]) -> SemanticGraph:
        root = ast if ast else {"nodeType": "SourceUnit", "src": "0:0:0", "nodes": []}
        self._walk(root, None)
        self._index_definitions()
        self._add_cfg_edges()
        self._add_call_edges()
        self._add_dataflow_edges()
        self._add_modifier_and_inheritance_edges()
        metadata = {
            "edge_types": EDGE_TYPES,
            "node_types": NODE_TYPES,
            "external_call_limitations": self.external_call_limitations,
        }
        return SemanticGraph(self.nodes, self._dedupe_edges(self.edges), metadata)

    def _walk(self, node: dict[str, Any], parent: int | None) -> int:
        idx = len(self.nodes)
        span, fragment = decode_src_span(node.get("src"), self.source_code)
        semantic_node = SemanticNode(
            idx=idx,
            category=_category(str(node.get("nodeType", ""))),
            ast=node,
            parent=parent,
            src_span=span,
            source_fragment=fragment,
            fields=_structured_fields(node),
        )
        self.nodes.append(semantic_node)
        if parent is not None:
            self.edges.append((parent, idx, "AST_parent"))
            self.children.setdefault(parent, []).append(idx)
        for _, child in _iter_child_items(node):
            self._walk(child, idx)
        return idx

    def _index_definitions(self) -> None:
        function_stack: list[int] = []
        for node in self.nodes:
            ast = node.ast
            node_type = ast.get("nodeType")
            name = str(ast.get("name") or "")
            if node_type == "FunctionDefinition" and name:
                self.function_defs[name] = node.idx
            elif node_type == "ModifierDefinition" and name:
                self.modifier_defs[name] = node.idx
            elif node_type == "ContractDefinition" and name:
                self.contract_defs[name] = node.idx

        for idx in range(len(self.nodes)):
            ast = self.nodes[idx].ast
            if ast.get("nodeType") == "VariableDeclaration" and ast.get("stateVariable"):
                name = str(ast.get("name") or "")
                if name:
                    self.state_vars[name] = idx

    def _add_cfg_edges(self) -> None:
        for node in self.nodes:
            ast = node.ast
            statements = ast.get("statements")
            if isinstance(statements, list):
                statement_indices = [
                    child
                    for child in self.children.get(node.idx, [])
                    if self.nodes[child].ast.get("nodeType") in EXECUTABLE_STATEMENTS
                ]
                statement_indices = sorted(statement_indices, key=lambda i: _start(self.nodes[i].ast))
                for left, right in zip(statement_indices, statement_indices[1:]):
                    self.edges.append((left, right, "CFG_next"))

        for node in self.nodes:
            ast = node.ast
            node_type = ast.get("nodeType")
            if node_type == "IfStatement":
                for key in ("trueBody", "falseBody"):
                    child = self._child_by_identity(node.idx, ast.get(key))
                    if child is not None:
                        target = _first_executable(child, self.nodes, self.children) or child
                        self.edges.append((node.idx, target, "CFG_branch"))
            elif node_type in {"ForStatement", "WhileStatement", "DoWhileStatement"}:
                body = self._child_by_identity(node.idx, ast.get("body"))
                if body is not None:
                    first = _first_executable(body, self.nodes, self.children) or body
                    last = _last_executable(body, self.nodes, self.children) or body
                    self.edges.append((node.idx, first, "CFG_branch"))
                    self.edges.append((last, node.idx, "CFG_loop_back"))

    def _add_call_edges(self) -> None:
        for node in self.nodes:
            ast = node.ast
            if ast.get("nodeType") != "FunctionCall":
                continue
            expression = ast.get("expression")
            expr_idx = self._child_by_identity(node.idx, expression)
            callee_name = self._call_name(expression)
            if callee_name and callee_name in self.function_defs:
                self.edges.append((node.idx, self.function_defs[callee_name], "CALL_internal"))
                continue
            relation = self._external_call_relation(expression)
            if relation:
                if expr_idx is not None:
                    self.edges.append((node.idx, expr_idx, relation))
                else:
                    self.external_call_limitations.append(
                        {"node_idx": node.idx, "relation": relation, "reason": "callee expression unavailable"}
                    )

    def _add_dataflow_edges(self) -> None:
        for function_idx in [node.idx for node in self.nodes if node.ast.get("nodeType") == "FunctionDefinition"]:
            descendants = sorted(self._descendants(function_idx), key=lambda i: _start(self.nodes[i].ast))
            definitions: dict[str, list[int]] = {}
            for idx in descendants:
                ast = self.nodes[idx].ast
                node_type = ast.get("nodeType")
                if node_type == "VariableDeclaration":
                    name = _name_from_identifier_like(ast)
                    if name:
                        definitions.setdefault(name, []).append(idx)
                elif node_type == "Assignment":
                    left = ast.get("leftHandSide")
                    name = self._assignment_target_name(left)
                    if name:
                        definitions.setdefault(name, []).append(idx)
                        if name in self.state_vars:
                            self.edges.append((idx, self.state_vars[name], "DFG_state_update"))
                elif node_type == "Identifier":
                    name = _name_from_identifier_like(ast)
                    if name in definitions:
                        for def_idx in definitions[name]:
                            if def_idx != idx and _start(self.nodes[def_idx].ast) <= _start(ast):
                                self.edges.append((def_idx, idx, "DFG_def_use"))
                    if name in self.state_vars:
                        self.edges.append((self.state_vars[name], idx, "DFG_state_read"))
                elif node_type == "MemberAccess":
                    name = _name_from_identifier_like(ast)
                    if name in self.state_vars:
                        self.edges.append((self.state_vars[name], idx, "DFG_state_read"))

    def _add_modifier_and_inheritance_edges(self) -> None:
        for node in self.nodes:
            ast = node.ast
            if ast.get("nodeType") == "FunctionDefinition":
                for modifier in ast.get("modifiers") or []:
                    name = self._modifier_name(modifier)
                    if name and name in self.modifier_defs:
                        self.edges.append((node.idx, self.modifier_defs[name], "MODIFIER_APPLIES"))
            elif ast.get("nodeType") == "ContractDefinition":
                for base in ast.get("baseContracts") or []:
                    name = self._base_contract_name(base)
                    if name and name in self.contract_defs:
                        self.edges.append((node.idx, self.contract_defs[name], "INHERITS"))

    def _descendants(self, idx: int) -> list[int]:
        result: list[int] = []
        stack = list(self.children.get(idx, []))
        while stack:
            child = stack.pop()
            result.append(child)
            stack.extend(self.children.get(child, []))
        return result

    def _child_by_identity(self, parent_idx: int, child_ast: Any) -> int | None:
        if not isinstance(child_ast, dict):
            return None
        for child_idx in self.children.get(parent_idx, []):
            if self.nodes[child_idx].ast is child_ast:
                return child_idx
        return None

    def _call_name(self, expression: Any) -> str:
        if not isinstance(expression, dict):
            return ""
        if expression.get("nodeType") == "Identifier":
            return str(expression.get("name") or "")
        if expression.get("nodeType") == "MemberAccess":
            return str(expression.get("memberName") or "")
        return ""

    def _external_call_relation(self, expression: Any) -> str | None:
        if not isinstance(expression, dict):
            return None
        if expression.get("nodeType") != "MemberAccess":
            return None
        member = str(expression.get("memberName") or "").lower()
        if member == "delegatecall":
            return "CALL_delegate"
        if member == "staticcall":
            return "CALL_static"
        if member in {"call", "send", "transfer"}:
            return "CALL_external"
        type_string = ""
        type_desc = expression.get("typeDescriptions")
        if isinstance(type_desc, dict):
            type_string = str(type_desc.get("typeString") or "").lower()
        if "external" in type_string or "contract" in type_string:
            return "CALL_external"
        return None

    def _assignment_target_name(self, left: Any) -> str:
        if not isinstance(left, dict):
            return ""
        if left.get("nodeType") in {"Identifier", "MemberAccess"}:
            return _name_from_identifier_like(left)
        for _, child in _iter_child_items(left):
            name = self._assignment_target_name(child)
            if name:
                return name
        return ""

    def _modifier_name(self, modifier: dict[str, Any]) -> str:
        name = modifier.get("modifierName")
        if isinstance(name, dict):
            return str(name.get("name") or name.get("referencedDeclaration") or "")
        return str(name or modifier.get("name") or "")

    def _base_contract_name(self, base: dict[str, Any]) -> str:
        base_name = base.get("baseName")
        if isinstance(base_name, dict):
            return str(base_name.get("name") or base_name.get("pathNode", {}).get("name") or "")
        return str(base_name or "")

    def _dedupe_edges(self, edges: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
        seen: set[tuple[int, int, str]] = set()
        deduped: list[tuple[int, int, str]] = []
        for edge in edges:
            if edge not in seen:
                seen.add(edge)
                deduped.append(edge)
        return deduped
