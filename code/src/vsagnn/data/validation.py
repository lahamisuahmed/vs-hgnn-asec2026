from __future__ import annotations

from collections import Counter
import hashlib
import json
import re
from pathlib import Path
from typing import Sequence

from .dataset import DatasetManager
from .types import ContractRecord, VULNERABILITY_TYPES


def _record_identity(record: ContractRecord) -> str:
    return record.source_hash or hashlib.sha256(record.source_code.encode("utf-8")).hexdigest()


def summarize_records(records: Sequence[ContractRecord]) -> dict:
    label_counts = Counter()
    clean_count = 0
    for record in records:
        active = [name for name, value in record.labels.items() if value]
        if active:
            label_counts.update(active)
        else:
            clean_count += 1
    return {
        "record_count": len(records),
        "clean_count": clean_count,
        "vulnerable_count": len(records) - clean_count,
        "label_counts": {name: int(label_counts.get(name, 0)) for name in VULNERABILITY_TYPES},
    }


def audit_labels(records: Sequence[ContractRecord], dataset_name: str) -> dict:
    canonical = set(VULNERABILITY_TYPES)
    unknown_labels: list[dict[str, object]] = []
    original_to_canonical: list[dict[str, object]] = []
    dataset_mapping_warnings: list[str] = []
    heuristic_warnings: list[str] = []
    duplicate_hash_labels: dict[str, set[tuple[tuple[str, int], ...]]] = {}
    duplicate_conflicts: list[dict[str, object]] = []

    keyword_map = {
        "reentrancy": [r"\bcall\.value\b", r"\.call\{", r"\.call\("],
        "timestamp": [r"block\.timestamp", r"\bnow\b"],
        "unchecked_call": [r"\.send\(", r"\.call\("],
        "access_control": [r"\bonlyowner\b", r"\bowner\b", r"\brequire\(", r"delegatecall", r"tx\.origin"],
        "arithmetic": [r"\+\+", r"\+\s*=", r"\+\s*[A-Za-z0-9_]", r"--", r"-\s*="],
        "front_running": [r"tx\.gasprice", r"block\.number"],
        "denial_of_service": [r"\bfor\s*\(", r"\bwhile\s*\(", r"\.send\(", r"\.transfer\("],
        "bad_randomness": [r"blockhash", r"block\.difficulty", r"block\.prevrandao", r"block\.timestamp", r"\bnow\b"],
    }

    for record in records:
        label_keys = set(record.labels)
        unknown = sorted(label_keys - canonical)
        if unknown:
            unknown_labels.append({"contract_id": record.contract_id, "unknown_labels": unknown})
        source_hash = _record_identity(record)
        duplicate_hash_labels.setdefault(source_hash, set()).add(tuple(sorted((k, int(v)) for k, v in record.labels.items())))

        raw = record.metadata.get("vulnerability_type_raw") or record.metadata.get("label_source") or record.metadata.get("label_kind")
        mapped = [name for name, value in record.labels.items() if value]
        original_to_canonical.append(
            {
                "contract_id": record.contract_id,
                "original_label": raw,
                "mapped_canonical_labels": mapped,
                "label_kind": record.metadata.get("label_kind", "unknown"),
            }
        )

        if dataset_name in {"smartbugs", "solidifi"} and record.metadata.get("label_kind") in {"unknown", "unmapped"}:
            dataset_mapping_warnings.append(
                f"{record.contract_id}: {dataset_name} label mapping is {record.metadata.get('label_kind')}"
            )

        lower_source = record.source_code.lower()
        for vuln, patterns in keyword_map.items():
            has_keyword = any(re.search(pattern, lower_source) for pattern in patterns)
            is_labeled = bool(record.labels.get(vuln, 0))
            if has_keyword and not is_labeled:
                heuristic_warnings.append(f"{record.contract_id}: source contains {vuln}-like pattern but label is negative")
            if is_labeled and not has_keyword and vuln in {"timestamp"}:
                heuristic_warnings.append(f"{record.contract_id}: label {vuln}=1 but no obvious source keyword was found")

    for source_hash, label_sets in duplicate_hash_labels.items():
        if len(label_sets) > 1:
            duplicate_conflicts.append({"source_hash": source_hash, "label_sets": [dict(item) for item in label_sets]})

    return {
        "canonical_taxonomy": VULNERABILITY_TYPES,
        "unknown_labels": unknown_labels,
        "original_to_canonical": original_to_canonical,
        "dataset_mapping_warnings": dataset_mapping_warnings,
        "heuristic_warnings": heuristic_warnings,
        "duplicate_hash_conflicting_labels": duplicate_conflicts,
    }


def validate_deterministic_split(
    manager: DatasetManager,
    records: Sequence[ContractRecord],
    *,
    test_ratio: float,
    val_ratio: float,
    seed: int,
) -> dict:
    first = manager.split_records(records, test_ratio=test_ratio, val_ratio=val_ratio, seed=seed)
    second = manager.split_records(records, test_ratio=test_ratio, val_ratio=val_ratio, seed=seed)
    first_ids = [[record.contract_id for record in split] for split in first]
    second_ids = [[record.contract_id for record in split] for split in second]
    if first_ids != second_ids:
        raise AssertionError("Deterministic split check failed")
    manager.validate_split_integrity(*first)
    return {
        "train": len(first[0]),
        "val": len(first[1]),
        "test": len(first[2]),
        "deterministic": True,
    }


def validate_benchmark_dataset(
    manager: DatasetManager,
    dataset_name: str,
    raw_path: str | Path,
    *,
    test_ratio: float,
    val_ratio: float,
    seed: int,
) -> dict:
    records = manager.load_records(dataset_name, raw_path)
    if not records:
        raise FileNotFoundError(f"No records found for dataset '{dataset_name}'")

    summary = summarize_records(records)
    split_summary = validate_deterministic_split(
        manager,
        records,
        test_ratio=test_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )
    duplicate_ids = len({record.contract_id for record in records}) != len(records)
    duplicate_hashes = len({_record_identity(record) for record in records}) != len(records)
    label_audit = audit_labels(records, dataset_name)
    return {
        "dataset_name": dataset_name,
        "raw_path": str(raw_path),
        "summary": summary,
        "split": split_summary,
        "duplicate_contract_ids": duplicate_ids,
        "duplicate_source_hashes": duplicate_hashes,
        "label_audit": label_audit,
    }


def write_validation_report(payload: object, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path
