from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional

from .types import LEGACY_LABEL_MAP, ContractRecord, VULNERABILITY_TYPES


_VULN_ALIASES: Dict[str, set[str]] = {
    "reentrancy": {"reentrancy", "reentrant"},
    "arithmetic": {"arithmetic", "overflow", "underflow", "integeroverflow", "integerunderflow", "arithmeticoverflow", "arithmeticunderflow", "overflow-underflow"},
    "timestamp": {"timestamp", "timestampdependency", "blocktimestamp", "time_dependency", "time_manipulation", "timemanipulation"},
    "access_control": {"accesscontrol", "access_control", "authorization", "auth", "delegatecall", "txorigin", "tx_origin", "suicidal", "prodigal"},
    "front_running": {"frontrunning", "front_running", "transactionordering", "tod"},
    "unchecked_call": {"unchecked_call", "uncheckedcall", "lowlevelcall", "unchecked-send", "unhandledexceptions", "unhandled_exceptions", "unchecked_low_level_calls", "unchecked_low_calls"},
    "denial_of_service": {"denial_of_service", "denialofservice", "dos", "denial_service"},
    "bad_randomness": {"bad_randomness", "badrandomness", "weak_randomness", "randomness"},
}

_LABEL_TRUE = {"1", "true", "yes", "y", "buggy", "vulnerable", "vulnerability", "positive"}
_LABEL_FALSE = {"0", "false", "no", "n", "clean", "benign", "safe", "negative"}


def zero_labels() -> Dict[str, int]:
    return {name: 0 for name in VULNERABILITY_TYPES}


def normalized_source_hash(source: str) -> str:
    """Comment/whitespace-insensitive fingerprint of a contract's source.

    Complements the exact ``_text_hash`` used for byte-identical dedup: two
    contracts that differ only in comments or formatting share this hash, which
    the near-duplicate leakage audit uses to surface template-level clones.
    """
    from .leakage import normalize_source

    return hashlib.sha256(normalize_source(source).encode("utf-8")).hexdigest()


def _safe_str(value: object) -> str:
    if value is None:
        return ""
    return str(value)


def _is_truthy(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    text = _safe_str(value).strip().lower()
    if text in _LABEL_TRUE:
        return True
    if text in _LABEL_FALSE:
        return False
    return bool(text)


def _load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> List[dict]:
    records: List[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        payload = json.loads(line)
        if isinstance(payload, dict):
            records.append(payload)
    return records


def _load_csv(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _record_sort_key(record: ContractRecord) -> tuple[str, str]:
    return (record.contract_id, record.source_hash or _text_hash(record.source_code))


def _slug(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    return text.strip("-") or "record"


def _infer_vulnerability_from_text(text: str) -> Optional[str]:
    normalized = re.sub(r"[^a-z0-9]+", "", text.lower())
    for vuln, aliases in _VULN_ALIASES.items():
        if any(alias.replace("-", "").replace("_", "") in normalized for alias in aliases):
            return vuln
    return None


def _labels_from_payload(payload: Mapping[str, object], *, strict: bool) -> tuple[Dict[str, int], Dict[str, object]]:
    labels = zero_labels()
    metadata: Dict[str, object] = {}

    if "labels" in payload:
        raw_labels = payload["labels"]
        if isinstance(raw_labels, str):
            try:
                raw_labels = json.loads(raw_labels)
            except json.JSONDecodeError:
                raw_labels = {}
        if isinstance(raw_labels, Mapping):
            for key, value in raw_labels.items():
                vuln = LEGACY_LABEL_MAP.get(str(key), str(key))
                if vuln in labels and _is_truthy(value):
                    labels[vuln] = 1
            # optional per-class label mask (1 = trusted label, 0 = unknown/uncertain)
            raw_mask = payload.get("label_mask")
            if isinstance(raw_mask, Mapping):
                metadata["label_mask"] = {vt: int(_is_truthy(raw_mask.get(vt, 1))) for vt in VULNERABILITY_TYPES}
            if any(labels.values()):
                metadata["label_kind"] = "multi_label"
                metadata["label_source"] = "labels"
                metadata["binary_label"] = 1
                return labels, metadata

    for vuln in VULNERABILITY_TYPES:
        for key in (vuln, vuln.replace("_", ""), f"is_{vuln}", f"has_{vuln}"):
            if key in payload and _is_truthy(payload[key]):
                labels[vuln] = 1
                metadata["label_kind"] = "multi_label"
                metadata["label_source"] = key
                metadata["binary_label"] = 1
                return labels, metadata

    type_keys = (
        "vulnerability_type",
        "vuln_type",
        "bug_type",
        "category",
        "attack_type",
        "issue_type",
        "label_name",
    )
    raw_type = next((_safe_str(payload[k]).strip() for k in type_keys if k in payload and _safe_str(payload[k]).strip()), "")
    if raw_type:
        normalized = _infer_vulnerability_from_text(raw_type)
        if normalized:
            labels[normalized] = 1
            metadata["label_kind"] = "single_label"
            metadata["label_source"] = "vulnerability_type"
            metadata["binary_label"] = 1
            metadata["vulnerability_type_raw"] = raw_type
            return labels, metadata
        if raw_type.lower() in _LABEL_FALSE:
            metadata["label_kind"] = "clean"
            metadata["binary_label"] = 0
            metadata["label_source"] = "vulnerability_type"
            return labels, metadata
        if strict:
            raise ValueError(f"Cannot map vulnerability label '{raw_type}' to a supported class")
        metadata["label_kind"] = "unmapped"
        metadata["binary_label"] = int(_is_truthy(raw_type))
        metadata["vulnerability_type_raw"] = raw_type
        return labels, metadata

    binary_keys = ("label", "is_buggy", "buggy", "is_vulnerable", "status", "class")
    binary_value = next((payload[k] for k in binary_keys if k in payload and _safe_str(payload[k]).strip()), None)
    if binary_value is not None:
        is_buggy = _is_truthy(binary_value)
        metadata["binary_label"] = int(is_buggy)
        metadata["label_kind"] = "binary"
        metadata["label_source"] = next(k for k in binary_keys if k in payload and _safe_str(payload[k]).strip())
        if not is_buggy:
            return labels, metadata
        if strict:
            path_text = " ".join(_safe_str(payload.get(key, "")) for key in ("source_path", "contract_id", "name"))
            inferred = _infer_vulnerability_from_text(path_text)
            if inferred:
                labels[inferred] = 1
                metadata["label_kind"] = "single_label"
                metadata["label_source"] = f"{metadata['label_source']}:inferred"
                metadata["vulnerability_type_raw"] = inferred
                return labels, metadata
            raise ValueError("Binary positive record does not identify a supported vulnerability class")
        return labels, metadata

    clean_like = next((_safe_str(payload[k]).strip() for k in ("clean", "benign", "safe") if k in payload and _safe_str(payload[k]).strip()), None)
    if clean_like is not None:
        metadata["label_kind"] = "clean"
        metadata["label_source"] = "clean_flag"
        metadata["binary_label"] = int(_is_truthy(clean_like))
        return labels, metadata

    metadata["label_kind"] = "unknown"
    metadata["binary_label"] = int(any(labels.values()))
    if strict and metadata["binary_label"]:
        raise ValueError("Unable to derive a benchmark label for a vulnerable record")
    return labels, metadata


def _build_record(
    payload: Mapping[str, object],
    *,
    dataset_name: str,
    source_code: Optional[str] = None,
    source_path: Optional[Path] = None,
    strict_labels: bool,
) -> ContractRecord:
    labels, label_meta = _labels_from_payload(payload, strict=strict_labels)
    if source_code is None:
        source_code = _safe_str(payload.get("source_code", ""))
    if not source_code and source_path is not None:
        source_code = source_path.read_text(encoding="utf-8")

    if not source_code:
        raise ValueError("Empty Solidity source cannot be ingested")

    contract_id = _safe_str(
        payload.get("contract_id")
        or payload.get("id")
        or payload.get("address")
        or payload.get("name")
        or (source_path.stem if source_path else "")
    ).strip()
    if not contract_id:
        contract_id = _slug(source_path.stem if source_path else "contract")

    compiler_version = _safe_str(payload.get("compiler_version") or payload.get("solc_version") or payload.get("pragma") or "0.8.19")
    split = _safe_str(payload.get("split") or payload.get("subset") or payload.get("partition") or "").strip() or None
    chain = _safe_str(payload.get("chain") or "ethereum") or "ethereum"
    source_hash = _safe_str(payload.get("source_hash") or _text_hash(source_code))
    source_path_text = _safe_str(payload.get("source_path") or (str(source_path) if source_path else ""))

    metadata: Dict[str, object] = {k: v for k, v in payload.items() if k not in {
        "contract_id",
        "id",
        "address",
        "name",
        "source_code",
        "source_path",
        "source_hash",
        "compiler_version",
        "solc_version",
        "pragma",
        "split",
        "subset",
        "partition",
        "chain",
        "labels",
        "label",
        "is_buggy",
        "buggy",
        "is_vulnerable",
        "status",
        "class",
        "clean",
        "benign",
        "safe",
        "vulnerability_type",
        "vuln_type",
        "bug_type",
        "category",
        "attack_type",
        "issue_type",
        "label_name",
    }}
    metadata.update(label_meta)
    metadata["dataset_name"] = dataset_name
    metadata["source_hash"] = source_hash
    metadata["raw_source_path"] = source_path_text
    metadata["clean"] = int(not any(labels.values()))
    metadata["buggy"] = int(any(labels.values()))

    return ContractRecord(
        contract_id=contract_id,
        source_code=source_code,
        labels=labels,
        compiler_version=compiler_version,
        source_path=source_path_text or None,
        chain=chain,
        dataset_name=dataset_name,
        split=split,
        source_hash=source_hash,
        metadata=metadata,
    )


def _load_manifest_records(path: Path, *, dataset_name: str, strict_labels: bool) -> List[ContractRecord]:
    if path.suffix.lower() in {".jsonl", ".ndjson"}:
        payloads = _load_jsonl(path)
    elif path.suffix.lower() == ".csv":
        payloads = _load_csv(path)
    elif path.suffix.lower() == ".json":
        payload = _load_json(path)
        if isinstance(payload, list):
            payloads = [item for item in payload if isinstance(item, dict)]
        elif isinstance(payload, dict):
            if isinstance(payload.get("records"), list):
                payloads = [item for item in payload["records"] if isinstance(item, dict)]
            elif isinstance(payload.get("labels"), dict):
                payloads = []
                for key, value in payload["labels"].items():
                    payloads.append({"contract_id": key, "labels": value})
            else:
                payloads = [payload]
        else:
            payloads = []
    else:
        raise ValueError(f"Unsupported manifest format: {path.suffix}")

    records: List[ContractRecord] = []
    for payload in payloads:
        if not isinstance(payload, Mapping):
            continue
        source_path = payload.get("source_path")
        resolved_path = Path(source_path) if source_path and Path(str(source_path)).exists() else None
        record = _build_record(
            payload,
            dataset_name=dataset_name,
            source_path=resolved_path,
            strict_labels=strict_labels,
        )
        records.append(record)
    return _dedupe_records(sorted(records, key=_record_sort_key))


def _load_directory_records(path: Path, *, dataset_name: str, strict_labels: bool) -> List[ContractRecord]:
    manifest_candidates = [
        path / "manifest.jsonl",
        path / "manifest.ndjson",
        path / "manifest.csv",
        path / "manifest.json",
        path / "labels.json",
        path / "labels.csv",
    ]
    for candidate in manifest_candidates:
        if candidate.exists():
            return _load_manifest_records(candidate, dataset_name=dataset_name, strict_labels=strict_labels)

    records: List[ContractRecord] = []
    for sol_file in sorted(path.rglob("*.sol")):
        payload: Dict[str, object] = {
            "contract_id": sol_file.stem,
            "source_path": str(sol_file),
            "source_code": sol_file.read_text(encoding="utf-8"),
        }
        for sidecar in (sol_file.with_suffix(".json"), sol_file.with_suffix(".meta.json")):
            if sidecar.exists():
                try:
                    extra = _load_json(sidecar)
                except json.JSONDecodeError:
                    extra = {}
                if isinstance(extra, Mapping):
                    payload.update(extra)
        for parent in [sol_file.parent, *sol_file.parents]:
            inferred = _infer_vulnerability_from_text(parent.name)
            if inferred:
                payload.setdefault("vulnerability_type", inferred)
                break
        inferred_name = _infer_vulnerability_from_text(sol_file.stem)
        if inferred_name and "vulnerability_type" not in payload:
            payload["vulnerability_type"] = inferred_name
        records.append(_build_record(payload, dataset_name=dataset_name, source_path=sol_file, strict_labels=strict_labels))
    return _dedupe_records(sorted(records, key=_record_sort_key))


def _dedupe_records(records: List[ContractRecord]) -> List[ContractRecord]:
    deduped: List[ContractRecord] = []
    seen: Dict[str, ContractRecord] = {}
    for record in records:
        source_hash = record.source_hash or _text_hash(record.source_code)
        if source_hash in seen:
            existing = seen[source_hash]
            if existing.labels != record.labels:
                raise ValueError(
                    "Conflicting labels encountered for duplicate source hash "
                    f"{source_hash[:12]} between {existing.contract_id} and {record.contract_id}"
                )
            duplicates = existing.metadata.setdefault("duplicate_contract_ids", [])
            if record.contract_id not in duplicates:
                duplicates.append(record.contract_id)
            continue
        seen[source_hash] = record
        deduped.append(record)
    return deduped


def load_benchmark_records(raw_path: str | Path | None, *, dataset_name: str, strict_labels: bool = True) -> List[ContractRecord]:
    if raw_path is None:
        return []
    path = Path(raw_path)
    if not path.exists():
        return []
    if path.is_file():
        return _load_manifest_records(path, dataset_name=dataset_name, strict_labels=strict_labels)
    return _load_directory_records(path, dataset_name=dataset_name, strict_labels=strict_labels)


def load_smartbugs_records(raw_path: str | Path | None) -> List[ContractRecord]:
    if raw_path is None:
        raise FileNotFoundError("SmartBugs raw path is required")
    records = load_benchmark_records(raw_path, dataset_name="smartbugs", strict_labels=True)
    if not records:
        raise FileNotFoundError(f"No SmartBugs records found under {raw_path}")
    return records


def load_solidifi_records(raw_path: str | Path | None) -> List[ContractRecord]:
    if raw_path is None:
        raise FileNotFoundError("SolidiFI raw path is required")
    records = load_benchmark_records(raw_path, dataset_name="solidifi", strict_labels=True)
    if not records:
        raise FileNotFoundError(f"No SolidiFI records found under {raw_path}")
    return records


def load_messiq_records(raw_path: str | Path | None) -> List[ContractRecord]:
    if raw_path is None or not Path(raw_path).exists():
        return []
    return load_benchmark_records(raw_path, dataset_name="messiq", strict_labels=False)


def load_etherscan_records(
    raw_path: str | Path | None,
    *,
    allow_network: bool = False,
    api_key: Optional[str] = None,
) -> List[ContractRecord]:
    if raw_path is None or not Path(raw_path).exists():
        return []
    path = Path(raw_path)
    if path.is_file() and path.suffix.lower() in {".jsonl", ".ndjson", ".json", ".csv"}:
        return load_benchmark_records(path, dataset_name="etherscan", strict_labels=False)
    if path.is_dir():
        return load_benchmark_records(path, dataset_name="etherscan", strict_labels=False)
    if allow_network:
        # Safe default is offline. A network-backed exporter can be wired by placing
        # a manifest of addresses in the raw path and materializing source files first.
        raise NotImplementedError("Network-backed Etherscan ingestion is intentionally opt-in and not auto-fetched here")
    return []
