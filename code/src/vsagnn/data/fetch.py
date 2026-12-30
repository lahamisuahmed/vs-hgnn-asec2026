from __future__ import annotations

import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Mapping, Optional

import requests

from .types import VULNERABILITY_TYPES


DEFAULT_ARCHIVE_URLS = {
    # SmartBugs-Curated: the 143-contract, 10-category, line-annotated benchmark. The
    # smartbugs/smartbugs tool repo's "samples/" folder (used before Sept 2026) is 10
    # demo contracts replicated across solc versions and is NOT a benchmark.
    "smartbugs": "https://github.com/smartbugs/smartbugs-curated/archive/refs/heads/main.zip",
    "solidifi": "https://github.com/DependableSystemsLab/SolidiFI-benchmark/archive/refs/heads/master.zip",
    "messiq": "https://github.com/Messi-Q/Smart-Contract-Dataset/archive/refs/heads/master.zip",
}


_ALIASES: Dict[str, set[str]] = {
    "reentrancy": {"reentrancy", "reentrant"},
    "arithmetic": {"arithmetic", "overflow", "underflow", "integeroverflow", "integerunderflow"},
    "unchecked_call": {"unchecked_call", "uncheckedcall", "unchecked-send", "uncheckedsend", "lowlevelcall"},
    "timestamp": {"timestamp", "timestampdependency", "time_dependency", "time-dependency", "blocktimestamp"},
    "denial_of_service": {"denial_of_service", "denialofservice", "dos"},
    "bad_randomness": {"bad_randomness", "badrandomness", "weak_randomness"},
    "access_control": {"accesscontrol", "access_control", "authorization", "txorigin", "tx_origin"},
    "front_running": {"frontrunning", "front_running", "tod", "transactionordering"},
}


def _slug(text: str) -> str:
    text = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return text or "record"


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _zero_labels() -> Dict[str, int]:
    return {name: 0 for name in VULNERABILITY_TYPES}


def _infer_vulnerability(text: str) -> Optional[str]:
    normalized = re.sub(r"[^a-z0-9]+", "", text.lower())
    for vuln, aliases in _ALIASES.items():
        if any(alias.replace("-", "").replace("_", "") in normalized for alias in aliases):
            return vuln
    return None


def _safe_extract(zipf: zipfile.ZipFile, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    root = target_dir.resolve()
    for member in zipf.infolist():
        dest = (target_dir / member.filename).resolve()
        if root not in dest.parents and dest != root:
            raise RuntimeError(f"Refusing to extract unsafe path {member.filename}")
    zipf.extractall(target_dir)


def _download_zip(url: str, dest: Path, *, overwrite: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and not overwrite:
        return dest
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with dest.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 128):
                if chunk:
                    handle.write(chunk)
    return dest


def _find_single_source_root(path: Path) -> Path:
    if not path.exists():
        raise FileNotFoundError(path)
    children = [p for p in path.iterdir() if not p.name.startswith(".")]
    if len(children) == 1 and children[0].is_dir():
        return children[0]
    return path


def _write_manifest(records: List[dict], manifest_path: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


# SmartBugs-Curated category -> VS-GNN class. Categories with no counterpart
# (bad_randomness, denial_of_service, short_addresses, other) yield all-zero labels:
# such contracts are negatives for every target class, though not "clean".
_SMARTBUGS_CURATED_CATEGORY_MAP: Dict[str, Optional[str]] = {
    "access_control": "access_control",
    "arithmetic": "arithmetic",
    "front_running": "front_running",
    "reentrancy": "reentrancy",
    "time_manipulation": "timestamp",
    "unchecked_low_level_calls": "unchecked_call",
    "bad_randomness": "bad_randomness",
    "denial_of_service": "denial_of_service",
    "short_addresses": None,
    "other": None,
}


def _smartbugs_records(repo_root: Path) -> List[dict]:
    """Build records for SmartBugs-Curated (``dataset/<category>/*.sol`` + ``vulnerabilities.json``).

    Labels come from ``vulnerabilities.json`` (multi-label per contract), never from
    folder or file names. Falls back to the legacy ``samples/`` layout only if the
    curated layout is absent.
    """
    dataset_dir = repo_root / "dataset"
    meta_file = repo_root / "vulnerabilities.json"
    if dataset_dir.exists() and meta_file.exists():
        payload = json.loads(meta_file.read_text(encoding="utf-8"))
        versions: Dict[str, str] = {}
        versions_csv = repo_root / "versions.csv"
        if versions_csv.exists():
            import csv
            with versions_csv.open(encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    versions[row.get("file", "")] = (row.get("compiled version") or "").strip()
        records: List[dict] = []
        for item in payload:
            rel = str(item.get("path", ""))
            sol_file = repo_root / rel
            if not sol_file.exists():
                continue
            text = sol_file.read_text(encoding="utf-8")
            labels = _zero_labels()
            raw_categories = sorted({str(v.get("category", "")).lower() for v in item.get("vulnerabilities", []) if isinstance(v, dict)})
            for category in raw_categories:
                mapped = _SMARTBUGS_CURATED_CATEGORY_MAP.get(category, _infer_vulnerability(category))
                if mapped:
                    labels[mapped] = 1
            records.append(
                {
                    "contract_id": rel.replace("dataset/", "").replace("/", "__").replace(".sol", ""),
                    "source_path": str(sol_file.resolve()),
                    "source_hash": _text_hash(text),
                    "source_code": text,
                    "labels": labels,
                    "vulnerability_type": next((v for v, n in labels.items() if n), "clean") if any(labels.values()) else "clean",
                    "vulnerability_type_raw": ",".join(raw_categories),
                    "compiler_version": versions.get(rel) or str(item.get("pragma") or "0.8.19"),
                    "chain": "ethereum",
                    "dataset": "smartbugs",
                }
            )
        return records

    samples_dir = repo_root / "samples"
    vuln_meta: Dict[str, set[str]] = {}
    meta_file = samples_dir / "vulnerabilities.json"
    if meta_file.exists():
        try:
            payload = json.loads(meta_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            payload = []
        if isinstance(payload, list):
            for item in payload:
                if not isinstance(item, dict):
                    continue
                name = str(item.get("name", "")).strip()
                cats: set[str] = set()
                for vuln in item.get("vulnerabilities", []):
                    if isinstance(vuln, dict):
                        cats.add(str(vuln.get("category", "")).lower().replace(" ", "_"))
                if name:
                    vuln_meta[name] = cats

    records: List[dict] = []
    for sol_file in sorted(samples_dir.rglob("*.sol")):
        text = sol_file.read_text(encoding="utf-8")
        labels = _zero_labels()
        categories = vuln_meta.get(sol_file.name, set())
        for category in categories:
            inferred = _infer_vulnerability(category)
            if inferred:
                labels[inferred] = 1
        if not any(labels.values()):
            inferred = _infer_vulnerability(" ".join([sol_file.parent.name, sol_file.stem]))
            if inferred:
                labels[inferred] = 1
        records.append(
            {
                "contract_id": sol_file.relative_to(samples_dir).as_posix().replace("/", "__").replace(".sol", ""),
                "source_path": str(sol_file.resolve()),
                "source_hash": _text_hash(text),
                "source_code": text,
                "labels": labels,
                "vulnerability_type": next((v for v, n in labels.items() if n), "clean") if any(labels.values()) else "clean",
                "compiler_version": "0.8.19",
                "chain": "ethereum",
                "dataset": "smartbugs",
            }
        )
    return records


def _generic_records(repo_root: Path, dataset_name: str) -> List[dict]:
    records: List[dict] = []
    for sol_file in sorted(repo_root.rglob("*.sol")):
        if any(part.startswith(".") for part in sol_file.parts):
            continue
        if any(part.lower() == "results" for part in sol_file.parts):
            continue
        text = sol_file.read_text(encoding="utf-8")
        labels = _zero_labels()
        vuln_type = "clean"
        for part in [sol_file.name, *sol_file.parts]:
            inferred = _infer_vulnerability(part)
            if inferred:
                labels[inferred] = 1
                vuln_type = inferred
                break
        records.append(
            {
                "contract_id": sol_file.relative_to(repo_root).as_posix().replace("/", "__").replace(".sol", ""),
                "source_path": str(sol_file.resolve()),
                "source_hash": _text_hash(text),
                "source_code": text,
                "labels": labels,
                "vulnerability_type": vuln_type,
                "compiler_version": "0.8.19",
                "chain": "ethereum",
                "dataset": dataset_name,
            }
        )
    return records


def _solidifi_records(repo_root: Path) -> List[dict]:
    buggy_root = repo_root / "buggy_contracts"
    if not buggy_root.exists():
        return _generic_records(repo_root, "solidifi")

    records: List[dict] = []
    for sol_file in sorted(buggy_root.rglob("*.sol")):
        if any(part.startswith(".") for part in sol_file.parts):
            continue
        text = sol_file.read_text(encoding="utf-8")
        labels = _zero_labels()
        vuln_type = "clean"
        for part in [sol_file.parent.name, *sol_file.parts, sol_file.stem]:
            inferred = _infer_vulnerability(part)
            if inferred:
                labels[inferred] = 1
                vuln_type = inferred
                break
        records.append(
            {
                "contract_id": sol_file.relative_to(buggy_root).as_posix().replace("/", "__").replace(".sol", ""),
                "source_path": str(sol_file.resolve()),
                "source_hash": _text_hash(text),
                "source_code": text,
                "labels": labels,
                "vulnerability_type": vuln_type,
                "compiler_version": "0.8.19",
                "chain": "ethereum",
                "dataset": "solidifi",
            }
        )
    return records


def download_benchmark_dataset(
    dataset: str,
    raw_root: str | Path,
    *,
    force: bool = False,
    archive_urls: Mapping[str, str] | None = None,
) -> dict:
    dataset = dataset.lower()
    archive_map = dict(DEFAULT_ARCHIVE_URLS)
    if archive_urls:
        archive_map.update({key.lower(): value for key, value in archive_urls.items()})
    if dataset not in archive_map:
        raise ValueError(f"Unsupported dataset '{dataset}'")

    raw_root = Path(raw_root)
    dataset_root = raw_root / dataset
    archive_root = raw_root / "_archives"
    source_root = raw_root / "_sources" / dataset
    manifest_path = dataset_root / "manifest.jsonl"

    if manifest_path.exists() and not force:
        return {
            "dataset": dataset,
            "status": "cached",
            "dataset_root": str(dataset_root),
            "source_root": str(source_root),
            "manifest": str(manifest_path),
        }

    archive_path = archive_root / f"{dataset}.zip"
    _download_zip(archive_map[dataset], archive_path, overwrite=force)

    if force and source_root.exists():
        shutil.rmtree(source_root)
    source_root.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path, "r") as zipf:
        _safe_extract(zipf, source_root)

    repo_root = _find_single_source_root(source_root)
    if force and dataset_root.exists():
        shutil.rmtree(dataset_root)
    dataset_root.mkdir(parents=True, exist_ok=True)

    if dataset == "smartbugs":
        records = _smartbugs_records(repo_root)
    elif dataset == "solidifi":
        records = _solidifi_records(repo_root)
    else:
        records = _generic_records(repo_root, dataset)
    if not records:
        raise ValueError(f"No Solidity records were discovered for '{dataset}' under {repo_root}")

    _write_manifest(records, manifest_path)
    summary = {
        "dataset": dataset,
        "status": "downloaded",
        "archive": str(archive_path),
        "source_root": str(repo_root),
        "dataset_root": str(dataset_root),
        "manifest": str(manifest_path),
        "records": len(records),
    }
    (dataset_root / "download_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
