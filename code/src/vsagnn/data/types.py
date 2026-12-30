from dataclasses import dataclass, field
from typing import Dict, Optional

import torch

# DASP-10-aligned taxonomy. No benchmark labels underflow or delegatecall misuse
# separately from overflow and access control (both would have zero positives
# everywhere), so overflow and underflow form one "arithmetic" class, and
# delegatecall misuse is folded into "access_control" as DASP does. "denial_of_service" and "bad_randomness" are added
# because SmartBugs-Curated, SmartBugs-Wild tool results, DIVE and DAppSCAN all
# label them.
VULNERABILITY_TYPES = [
    "reentrancy",
    "arithmetic",
    "unchecked_call",
    "timestamp",
    "access_control",
    "front_running",
    "denial_of_service",
    "bad_randomness",
]

# Old label names -> new (used by every loader so legacy manifests keep working).
LEGACY_LABEL_MAP = {
    "overflow": "arithmetic",
    "underflow": "arithmetic",
    "delegatecall": "access_control",
}


def canonical_labels(labels):
    """Map a label dict with legacy or alias keys onto VULNERABILITY_TYPES (OR-merge)."""
    out = {vt: 0 for vt in VULNERABILITY_TYPES}
    for key, value in (labels or {}).items():
        target = LEGACY_LABEL_MAP.get(key, key)
        if target in out:
            out[target] = int(bool(out[target]) or bool(value))
    return out


@dataclass
class ContractRecord:
    contract_id: str
    source_code: str
    labels: Dict[str, int]
    compiler_version: str = "0.8.19"
    source_path: Optional[str] = None
    chain: str = "ethereum"
    dataset_name: str = "benchmark"
    split: Optional[str] = None
    source_hash: Optional[str] = None
    metadata: Dict[str, object] = field(default_factory=dict)


@dataclass
class GraphRecord:
    x: torch.Tensor
    edge_index: torch.Tensor
    edge_type: torch.Tensor
    y: torch.Tensor
    contract_id: str
    metadata: Dict[str, str]
