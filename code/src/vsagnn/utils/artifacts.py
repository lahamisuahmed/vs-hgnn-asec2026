from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

from ..data.graph_builder import GraphBuilder


def _hash_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_file(path: str | Path) -> str | None:
    p = Path(path)
    if not p.exists() or not p.is_file():
        return None
    return _hash_bytes(p.read_bytes())


def hash_payload(payload: object) -> str:
    return _hash_bytes(json.dumps(payload, sort_keys=True, default=str).encode("utf-8"))


def dataset_manifest_hashes(paths: Iterable[str | Path]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for path in paths:
        p = Path(path)
        candidates = [p] if p.is_file() else [p / "manifest.json", p / "manifest.jsonl", p / "manifest.csv", p / "labels.json"]
        for candidate in candidates:
            digest = hash_file(candidate)
            if digest:
                hashes[str(candidate)] = digest
    return hashes


def write_artifact_manifest(
    output_dir: str | Path,
    *,
    config: dict,
    seed: int,
    dataset_paths: Iterable[str | Path] = (),
    extra: dict | None = None,
) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    lock_path = Path("requirements-lock.txt")
    manifest = {
        "config_hash": hash_payload(config),
        "dataset_manifest_hashes": dataset_manifest_hashes(dataset_paths),
        "graph_schema_hash": hash_payload(GraphBuilder().fingerprint()),
        "graph_schema": GraphBuilder().fingerprint(),
        "dependency_lock_hash": hash_file(lock_path),
        "random_seed": seed,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "extra": extra or {},
    }
    path = out / "artifact_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return path
