from __future__ import annotations

import hashlib
import json
import logging
from typing import List, Optional

import torch
from torch_geometric.data import Data
import solcx

from .parser import choose_compiler_version, compile_ast

log = logging.getLogger(__name__)

# Fallback version ladder: try in order when primary version fails
_FALLBACK_VERSIONS = ["0.4.26", "0.4.25", "0.4.24", "0.4.23", "0.4.22", "0.5.17", "0.6.12", "0.7.6", "0.8.19", "0.8.24"]
from .semantic_graph import EDGE_TYPES, NODE_TYPES, STRUCTURED_FIELDS, SemanticGraphExtractor, hashed_token_features
from .types import ContractRecord, VULNERABILITY_TYPES

STRUCTURED_HASH_DIM = 32
NUMERIC_FEATURES = [
    "is_public",
    "is_private",
    "is_external",
    "is_internal",
    "is_payable",
    "is_view",
    "is_pure",
    "has_call",
    "has_delegatecall",
    "has_staticcall",
    "uses_timestamp",
    "is_state_variable",
]


class GraphBuilder:
    schema_version = "3"

    def __init__(self, feature_dim: int = 64):
        self.feature_dim = feature_dim
        self.node_type_to_idx = {t: i for i, t in enumerate(NODE_TYPES)}
        self.edge_type_to_idx = {t: i for i, t in enumerate(EDGE_TYPES)}
        self.output_dim = len(NODE_TYPES) + feature_dim + STRUCTURED_HASH_DIM + len(NUMERIC_FEATURES)
        self.num_relations = len(EDGE_TYPES)

    def fingerprint(self) -> dict:
        return {
            "schema_version": self.schema_version,
            "feature_dim": self.feature_dim,
            "structured_hash_dim": STRUCTURED_HASH_DIM,
            "node_types": NODE_TYPES,
            "edge_types": EDGE_TYPES,
            "numeric_features": NUMERIC_FEATURES,
        }

    def build(self, record: ContractRecord) -> Optional[Data]:
        """Return None and log a warning if the contract cannot be compiled."""
        version = choose_compiler_version(record.source_code, record.compiler_version)
        ast = self._compile_with_fallback(record.source_code, version, record.contract_id)
        if ast is None:
            return None
        graph = SemanticGraphExtractor(record.source_code).extract(ast)
        x = self._node_features(graph.nodes)
        edge_index, edge_type = self._edge_tensors(graph.edges)
        y = torch.tensor([[record.labels.get(v, 0) for v in VULNERABILITY_TYPES]], dtype=torch.float)
        mask_src = record.metadata.get("label_mask") if isinstance(record.metadata, dict) else None
        y_mask = torch.tensor(
            [[float((mask_src or {}).get(v, 1)) for v in VULNERABILITY_TYPES]], dtype=torch.float
        )

        # float16 halves on-disk size (features are small counts / flags); cast back in the model.
        data = Data(x=x.to(torch.float16), edge_index=edge_index, edge_type=edge_type, y=y, y_mask=y_mask)
        data.contract_id = record.contract_id
        data.compiler_version = version
        data.source_code = record.source_code
        data.source_hash = record.source_hash or hashlib.sha256(record.source_code.encode("utf-8")).hexdigest()
        data.dataset_name = record.dataset_name
        data.split = record.split or ""
        data.source_path = record.source_path or ""
        data.chain = record.chain
        data.labels = record.labels
        # Stored as JSON: PyG collate requires identical dict keys across a batch,
        # and SmartBugs / SolidiFI records carry different metadata keys (e.g. label_source).
        data.record_metadata = json.dumps(record.metadata, default=str, sort_keys=True)
        data.is_clean = int(not any(record.labels.values()))
        data.is_buggy = int(any(record.labels.values()))
        data.graph_schema_version = self.schema_version
        data.graph_schema = self.fingerprint()
        # Slim per-node metadata: enough for attention-to-line localisation (src_span),
        # without the full field dicts / source fragments that dominated file size.
        data.node_metadata = [
            {
                "idx": node.idx,
                "type": node.category,
                "nodeType": node.fields.get("nodeType", ""),
                "name": node.fields.get("name", ""),
                "src_span": node.src_span,
            }
            for node in graph.nodes
        ]
        data.edge_type_names = EDGE_TYPES
        data.graph_metadata = json.dumps(graph.metadata, default=str, sort_keys=True)
        return data

    def _compile_with_fallback(self, source: str, primary: str, contract_id: str) -> Optional[dict]:
        import subprocess
        _compile_errors = (
            solcx.exceptions.SolcError,
            OSError,
            ValueError,
            subprocess.CalledProcessError,
        )
        for version in [primary] + [v for v in _FALLBACK_VERSIONS if v != primary]:
            try:
                return compile_ast(source, version)
            except _compile_errors:
                continue
        log.warning("Skipping %s: failed to compile with all candidate versions", contract_id)
        return None

    def _node_features(self, nodes: List[object]) -> torch.Tensor:
        feats = []
        for node in nodes:
            type_onehot = torch.zeros(len(NODE_TYPES), dtype=torch.float)
            type_onehot[self.node_type_to_idx.get(node.category, self.node_type_to_idx["Statement"])] = 1.0

            fragment = node.source_fragment or " ".join(str(v) for v in node.fields.values())
            text_vec = torch.tensor(hashed_token_features(fragment, self.feature_dim), dtype=torch.float)

            structured_text = json.dumps({key: node.fields.get(key, "") for key in STRUCTURED_FIELDS}, sort_keys=True)
            structured_vec = torch.tensor(hashed_token_features(structured_text, STRUCTURED_HASH_DIM), dtype=torch.float)

            combined = f"{fragment} {structured_text}".lower()
            flags = torch.tensor(
                [
                    float(node.fields.get("visibility") == "public"),
                    float(node.fields.get("visibility") == "private"),
                    float(node.fields.get("visibility") == "external"),
                    float(node.fields.get("visibility") == "internal"),
                    float(node.fields.get("stateMutability") == "payable"),
                    float(node.fields.get("stateMutability") == "view"),
                    float(node.fields.get("stateMutability") == "pure"),
                    float(".call" in combined or " call" in combined),
                    float("delegatecall" in combined),
                    float("staticcall" in combined),
                    float("block.timestamp" in combined or " timestamp" in combined),
                    float(bool(node.ast.get("stateVariable"))),
                ],
                dtype=torch.float,
            )
            feats.append(torch.cat([type_onehot, text_vec, structured_vec, flags]))
        if not feats:
            return torch.zeros((1, self.output_dim), dtype=torch.float)
        return torch.stack(feats)

    def _edge_tensors(self, edges: List[tuple[int, int, str]]):
        if not edges:
            return torch.zeros((2, 0), dtype=torch.long), torch.zeros((0,), dtype=torch.long)
        src = torch.tensor([e[0] for e in edges], dtype=torch.long)
        dst = torch.tensor([e[1] for e in edges], dtype=torch.long)
        etype = torch.tensor([self.edge_type_to_idx.get(e[2], 0) for e in edges], dtype=torch.long)
        return torch.stack([src, dst], dim=0), etype
