"""Run Mythril (symbolic execution) on the contracts of a manifest and score it as a DASP-8 detector.

Mythril is executed once per contract (``myth analyze --solv <version> -o json``) with the solc
version chosen from the pragma, and its SWC identifiers are mapped to the eight classes with the
mapping SmartBugs uses for its Mythril integration.  Symbolic execution is slow, so each contract
gets an execution budget (``--execution-timeout``, default 120 s) and the raw results are cached
so an interrupted run resumes.

The output is a predictions file in the same format as the model's (``*_predictions.jsonl`` with a
``mythril`` method and ±10 logits), so ``vsagnn-bootstrap`` can compute confidence intervals and a
metrics JSON scored with the same masks as the model.

Usage::

    vsagnn-mythril --manifest data/raw/smartbugs/manifest.jsonl --ids-from <model_predictions.jsonl> \
        --myth /home/claude/phd/mythril_venv/bin/myth --output artifacts/runs/<run>/mythril_curated.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path

import torch

from ..data.parser import choose_compiler_version
from ..data.types import VULNERABILITY_TYPES
from ..evaluation.metrics import compute_metrics

# SmartBugs mapping of Mythril SWC identifiers to DASP categories.
DETECTOR_MAP = {
    "107": "reentrancy",
    "101": "arithmetic",
    "104": "unchecked_call",
    "116": "timestamp",
    "105": "access_control", "106": "access_control", "112": "access_control", "115": "access_control",
    "114": "front_running",
    "113": "denial_of_service", "128": "denial_of_service",
    "120": "bad_randomness",
}
NOT_COVERED: set[str] = set()


def run_mythril(myth: str, source_path: Path, version: str, timeout: int, exec_timeout: int) -> tuple[set[str], str]:
    cmd = [myth, "analyze", str(source_path), "--solv", version, "-o", "json", "--execution-timeout", str(exec_timeout)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return set(), "timeout"
    text = proc.stdout.strip()
    if not text:
        return set(), "failed"
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return set(), "failed"
    if not data.get("success"):
        return set(), "failed"
    return {str(i.get("swc-id")) for i in data.get("issues", [])}, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--ids-from", default=None, help="model predictions file; restricts scoring to the contracts the model scored")
    ap.add_argument("--myth", default="myth")
    ap.add_argument("--solc-dir", default=str(Path.home() / ".solcx"))
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--execution-timeout", type=int, default=120)
    ap.add_argument("--output", required=True)
    ap.add_argument("--cache", default=None, help="jsonl cache of raw detector sets per contract_id (resumable)")
    a = ap.parse_args()

    wanted = None
    if a.ids_from:
        wanted = [json.loads(l)["contract_id"] for l in Path(a.ids_from).open(encoding="utf-8") if l.strip()]
    records = {}
    with Path(a.manifest).open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            records[r["contract_id"]] = r
    ids = wanted if wanted is not None else list(records)
    cache_path = Path(a.cache) if a.cache else Path(a.output).with_suffix(".cache.jsonl")
    cache = {}
    if cache_path.exists():
        for line in cache_path.open(encoding="utf-8"):
            if line.strip():
                c = json.loads(line); cache[c["contract_id"]] = c
    available = {p.name.replace("solc-v", "") for p in Path(a.solc_dir).glob("solc-v*")}

    status_counts = {}
    with cache_path.open("a", encoding="utf-8") as ch:
        for i, cid in enumerate(ids):
            if cid in cache:
                continue
            r = records.get(cid)
            if r is None:
                cache[cid] = {"contract_id": cid, "status": "missing", "checks": []}
                continue
            src_path = Path(r.get("source_path") or "")
            if not src_path.exists():
                tmp = Path(tempfile.mkdtemp()) / "c.sol"; tmp.write_text(r["source_code"], encoding="utf-8"); src_path = tmp
            version = choose_compiler_version(r["source_code"])
            if version not in available:
                version = "0.4.26" if version.startswith("0.4") else version
            checks, status = run_mythril(a.myth, src_path, version, a.timeout, a.execution_timeout)
            entry = {"contract_id": cid, "status": status, "solc": version, "checks": sorted(checks)}
            cache[cid] = entry
            ch.write(json.dumps(entry) + "\n"); ch.flush()
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{len(ids)}", flush=True)

    preds = {v: [] for v in VULNERABILITY_TYPES}; targets = {v: [] for v in VULNERABILITY_TYPES}; masks = {v: [] for v in VULNERABILITY_TYPES}
    rows = []
    for cid in ids:
        r = records.get(cid); c = cache[cid]
        if r is None:
            continue
        status_counts[c["status"]] = status_counts.get(c["status"], 0) + 1
        flagged = {DETECTOR_MAP[k] for k in c["checks"] if k in DETECTOR_MAP}
        mask = r.get("label_mask") or {v: 1 for v in VULNERABILITY_TYPES}
        row = {"contract_id": cid, "y": {v: int(r["labels"].get(v, 0)) for v in VULNERABILITY_TYPES},
               "mask": {v: int(mask.get(v, 1)) for v in VULNERABILITY_TYPES},
               "mythril": {v: (10.0 if v in flagged else -10.0) for v in VULNERABILITY_TYPES},
               "mythril_status": c["status"]}
        rows.append(row)
        for v in VULNERABILITY_TYPES:
            preds[v].append(row["mythril"][v]); targets[v].append(row["y"][v]); masks[v].append(row["mask"][v])
    keep = {v: torch.tensor(masks[v]) > 0 for v in VULNERABILITY_TYPES}
    P = {v: torch.tensor(preds[v])[keep[v]] for v in VULNERABILITY_TYPES}
    T = {v: torch.tensor(targets[v], dtype=torch.float)[keep[v]] for v in VULNERABILITY_TYPES}
    excluded = {v for v in VULNERABILITY_TYPES if T[v].numel() == 0 or T[v].sum() == 0}
    metrics = compute_metrics(P, T, excluded_classes=excluded)
    metrics.update({"method": "mythril", "mythril_version": subprocess.run([a.myth, "version"], capture_output=True, text=True).stdout.strip(),
                    "detector_map": DETECTOR_MAP, "classes_not_covered": sorted(NOT_COVERED), "scored_contracts": len(rows),
                    "run_status": status_counts})
    out = Path(a.output); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with out.with_name(out.stem + "_predictions.jsonl").open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    print(json.dumps({"macro_f1": metrics["macro_f1"], "run_status": status_counts,
                      **{f"{v}_f1": round(metrics.get(f"{v}_f1", 0.0), 3) for v in VULNERABILITY_TYPES}}, indent=1))


if __name__ == "__main__":
    main()
