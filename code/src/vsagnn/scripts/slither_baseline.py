"""Run Slither on the contracts of a manifest and score it as a DASP-8 detector.

Slither is executed once per contract with the solc version chosen from the pragma (the same rule
the graph builder uses), and its detector names are mapped to the eight classes with the mapping
SmartBugs uses for its Slither integration.  Slither has no integer-overflow detector and nothing
for front running, so those two classes are always predicted negative and reported as such.

The output is a predictions file in the same format as the model's (``*_predictions.jsonl`` with a
``slither`` method and ±10 logits), so ``vsagnn-bootstrap`` can compute confidence intervals and a
metrics JSON scored with the same masks as the model.

Usage::

    vsagnn-slither --manifest data/raw/smartbugs/manifest.jsonl --ids-from <model_predictions.jsonl> \
        --slither /home/claude/phd/slither_venv/bin/slither --output artifacts/runs/<run>/slither_curated.json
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

# SmartBugs (ICSE 2020) mapping of Slither detectors to DASP categories, extended with the
# detectors Slither added since that keep the same meaning.
DETECTOR_MAP = {
    "reentrancy-eth": "reentrancy", "reentrancy-no-eth": "reentrancy", "reentrancy-benign": "reentrancy",
    "reentrancy-events": "reentrancy", "reentrancy-unlimited-gas": "reentrancy",
    "suicidal": "access_control", "arbitrary-send": "access_control", "arbitrary-send-eth": "access_control",
    "arbitrary-send-erc20": "access_control", "controlled-delegatecall": "access_control", "tx-origin": "access_control",
    "unprotected-upgrade": "access_control", "msg-value-loop": "access_control",
    "unchecked-lowlevel": "unchecked_call", "unchecked-send": "unchecked_call", "unchecked-transfer": "unchecked_call",
    "unused-return": "unchecked_call",
    "timestamp": "timestamp",
    "calls-loop": "denial_of_service", "locked-ether": "denial_of_service",
    "weak-prng": "bad_randomness",
    "divide-before-multiply": "arithmetic",
}
NOT_COVERED = {"front_running"}


def run_slither(slither: str, source_path: Path, solc_dir: Path, version: str, timeout: int) -> tuple[set[str], str]:
    solc = solc_dir / f"solc-v{version}"
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "out.json"
        cmd = [slither, str(source_path), "--solc", str(solc), "--json", str(out), "--disable-color"]
        try:
            subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=td)
        except subprocess.TimeoutExpired:
            return set(), "timeout"
        if not out.exists():
            return set(), "no_output"
        data = json.loads(out.read_text(encoding="utf-8"))
        if not data.get("success"):
            return set(), "failed"
        checks = {d["check"] for d in data.get("results", {}).get("detectors", [])}
        return checks, "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--ids-from", default=None, help="model predictions file; restricts scoring to the contracts the model scored")
    ap.add_argument("--slither", default="slither")
    ap.add_argument("--solc-dir", default=str(Path.home() / ".solcx"))
    ap.add_argument("--timeout", type=int, default=180)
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
            checks, status = run_slither(a.slither, src_path, Path(a.solc_dir), version, a.timeout)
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
               "slither": {v: (10.0 if v in flagged else -10.0) for v in VULNERABILITY_TYPES},
               "slither_status": c["status"]}
        rows.append(row)
        for v in VULNERABILITY_TYPES:
            preds[v].append(row["slither"][v]); targets[v].append(row["y"][v]); masks[v].append(row["mask"][v])
    keep = {v: torch.tensor(masks[v]) > 0 for v in VULNERABILITY_TYPES}
    P = {v: torch.tensor(preds[v])[keep[v]] for v in VULNERABILITY_TYPES}
    T = {v: torch.tensor(targets[v], dtype=torch.float)[keep[v]] for v in VULNERABILITY_TYPES}
    excluded = {v for v in VULNERABILITY_TYPES if T[v].numel() == 0 or T[v].sum() == 0}
    metrics = compute_metrics(P, T, excluded_classes=excluded)
    metrics.update({"method": "slither", "slither_version": subprocess.run([a.slither, "--version"], capture_output=True, text=True).stdout.strip(),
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
