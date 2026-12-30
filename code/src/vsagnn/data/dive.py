"""Build an evaluation manifest from the DIVE dataset (Alsunaidi, Aljamaan and Hammoudeh, 2026, Scientific Data 13:664;
data on Zenodo record 18519253 v3, framework code on Zenodo record 18779606 v2.0.0).

DIVE ships 22,330 Solidity sources with one label per DASP class (``DIVE_Labels.csv``) and the
per-tool verdicts those labels were derived from (``Tool_Results.csv``: MAIAN, Mythril, Semgrep,
Slither, Solhint and VeriSmart, eight class columns each).  The label columns map one-to-one
onto this project's eight classes, so DIVE can serve as an external test set with no
re-labelling.  Two things have to be handled explicitly:

1. Overlap.  DIVE and SmartBugs-Wild were both collected from Etherscan, and thousands of DIVE
   contracts are byte-identical to contracts in the training corpus.  Every DIVE contract whose
   exact hash or identifier-normalised template hash appears in the wild manifest (any split) is
   dropped, so that nothing the model was trained, validated or already tested on is counted as
   "external".
2. Label rule.  DIVE's published labels follow its tools almost one-to-one and are mostly set by a
   single tool.  The manifest therefore carries two views: ``labels`` (DIVE as published, mask 1
   everywhere) and ``consensus_labels``/``consensus_mask`` (DIVE's own tool votes re-labelled under
   this project's rule: >=2 tools positive is 1, >=3 for arithmetic, 0 tools is 0, otherwise
   masked).  Evaluation against the second view is done offline from the prediction dump.

Usage::

    python -m vsagnn.data.dive --dive-dir /home/claude/data/dive --wild-manifest data/raw/wild/manifest.jsonl \
        --out data/raw/dive/manifest.jsonl [--sample 5000 --seed 42]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from .leakage import normalize_source
from .types import VULNERABILITY_TYPES

# DIVE column -> project class
DIVE_COLUMNS = {
    "Reentrancy": "reentrancy",
    "Access Control": "access_control",
    "Arithmetic": "arithmetic",
    "Unchecked Return Values": "unchecked_call",
    "DoS": "denial_of_service",
    "Bad Randomness": "bad_randomness",
    "Front Running": "front_running",
    "Time manipulation": "timestamp",
}
# DIVE numbers its class columns 1..8 in the Tool_Results file, in the order of DIVE_Labels.csv
DIVE_CLASS_INDEX = {vt: i + 1 for i, vt in enumerate(DIVE_COLUMNS.values())}
MIN_VOTES = {vt: 2 for vt in VULNERABILITY_TYPES}
MIN_VOTES["arithmetic"] = 3


def _template_hash(source: str) -> str:
    return hashlib.sha256(normalize_source(source).encode("utf-8")).hexdigest()


def export_known_hashes(wild_manifest: Path, out: Path) -> dict:
    """Write the exact and template hashes of the training corpus, so overlap can be removed on a
    machine that does not hold the corpus itself (about 3 MB for 22k contracts)."""
    hashes, templates = [], []
    with wild_manifest.open(encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            hashes.append(rec["source_hash"]); templates.append(_template_hash(rec["source_code"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"source": str(wild_manifest), "exact": hashes, "template": templates}), encoding="utf-8")
    return {"exact": len(hashes), "template": len(templates)}


def build(dive_dir: Path, wild_manifest: Path | None, out: Path, sample: int | None, seed: int,
          known_hashes_file: Path | None = None) -> dict:
    src_dir = dive_dir / "Raw" / "PRE" / "Source codes"
    labels_csv = dive_dir / "Labels" / "DIVE_Labels.csv"
    tools_csv = dive_dir / "Labels" / "Tool_Results.csv"

    known_hashes: set[str] = set()
    known_templates: set[str] = set()
    if known_hashes_file is not None:
        payload = json.loads(known_hashes_file.read_text(encoding="utf-8"))
        known_hashes.update(payload["exact"]); known_templates.update(payload["template"])
    elif wild_manifest and wild_manifest.exists():
        with wild_manifest.open(encoding="utf-8") as fh:
            for line in fh:
                rec = json.loads(line)
                known_hashes.add(rec["source_hash"])
                known_templates.add(_template_hash(rec["source_code"]))
    tools: dict[str, dict] = {}
    with tools_csv.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            tools[row["contractID"]] = row

    stats: Counter = Counter()
    records = []
    with labels_csv.open(encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            cid = row["contractID"]
            path = src_dir / f"{cid}.sol"
            if not path.exists():
                stats["missing_source"] += 1
                continue
            src = path.read_text(encoding="utf-8", errors="replace")
            if not src.strip():
                stats["empty_source"] += 1
                continue
            h = hashlib.sha256(src.encode("utf-8")).hexdigest()
            t = _template_hash(src)
            if h in known_hashes:
                stats["overlap_exact_with_wild"] += 1
                continue
            if t in known_templates:
                stats["overlap_template_with_wild"] += 1
                continue
            labels = {vt: int(row[col]) for col, vt in DIVE_COLUMNS.items()}
            mask = {vt: 1 for vt in VULNERABILITY_TYPES}
            # consensus view from DIVE's own tool verdicts
            votes = {vt: [] for vt in VULNERABILITY_TYPES}
            trow = tools.get(cid, {})
            for key, value in trow.items():
                if key == "contractID" or value == "":
                    continue
                tool, idx = key.rsplit("_", 1)
                vt = next((v for v, i in DIVE_CLASS_INDEX.items() if i == int(idx)), None)
                if vt and value == "1":
                    votes[vt].append(tool)
            c_labels, c_mask = {}, {}
            for vt in VULNERABILITY_TYPES:
                n = len(votes[vt])
                if n >= MIN_VOTES[vt]:
                    c_labels[vt], c_mask[vt] = 1, 1
                elif n == 0:
                    c_labels[vt], c_mask[vt] = 0, 1
                else:
                    c_labels[vt], c_mask[vt] = 0, 0
            records.append({
                "contract_id": f"dive_{cid}",
                "source_path": str(path),
                "source_hash": h,
                "source_code": src,
                "labels": labels,
                "label_mask": mask,
                "consensus_labels": c_labels,
                "consensus_mask": c_mask,
                "tool_votes": {vt: sorted(v) for vt, v in votes.items() if v},
                "vulnerability_type": next((v for v in VULNERABILITY_TYPES if labels[v]), "clean"),
                "compiler_version": "0.4.26",
                "chain": "ethereum",
                "dataset": "dive",
            })
            stats["kept"] += 1

    # DIVE itself contains duplicate sources (same bytes under different ids, sometimes with
    # different labels).  Keep one copy per exact hash and per template; drop every copy when the
    # duplicates disagree on a label, since their label is then unknowable.
    by_hash: dict[str, list] = {}
    for r in records:
        by_hash.setdefault(r["source_hash"], []).append(r)
    deduped = []
    seen_templates: set[str] = set()
    for h, group in by_hash.items():
        if len(group) > 1:
            if any(g["labels"] != group[0]["labels"] for g in group[1:]):
                stats["dive_internal_duplicates_conflicting_dropped"] += len(group)
                continue
            stats["dive_internal_exact_duplicates_collapsed"] += len(group) - 1
        r = group[0]
        t = _template_hash(r["source_code"])
        if t in seen_templates:
            stats["dive_internal_template_duplicates_dropped"] += 1
            continue
        seen_templates.add(t)
        deduped.append(r)
    records = deduped
    stats["kept_after_internal_dedup"] = len(records)

    rng = random.Random(seed)
    rng.shuffle(records)
    if sample is not None and sample < len(records):
        records = records[:sample]
        stats["sampled"] = sample
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    def _per_class(label_key: str, mask_key: str) -> dict:
        return {vt: {"positive": sum(r[label_key][vt] for r in records if r[mask_key][vt]),
                     "negative": sum(1 for r in records if r[mask_key][vt] and not r[label_key][vt]),
                     "masked": sum(1 for r in records if not r[mask_key][vt])} for vt in VULNERABILITY_TYPES}

    summary = {
        "records": len(records),
        "filters": dict(stats),
        "published_labels": _per_class("labels", "label_mask"),
        "consensus_labels": _per_class("consensus_labels", "consensus_mask"),
        "min_votes": MIN_VOTES,
    }
    (out.parent / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dive-dir", required=True)
    p.add_argument("--wild-manifest", default="data/raw/wild/manifest.jsonl")
    p.add_argument("--out", default="data/raw/dive/manifest.jsonl")
    p.add_argument("--known-hashes", default=None, help="known_hashes.json exported with --export-known-hashes (replaces --wild-manifest)")
    p.add_argument("--export-known-hashes", default=None, help="only write the training corpus hashes to this path and exit")
    p.add_argument("--sample", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if a.export_known_hashes:
        print(json.dumps(export_known_hashes(Path(a.wild_manifest), Path(a.export_known_hashes))))
        return
    s = build(Path(a.dive_dir), Path(a.wild_manifest), Path(a.out), a.sample, a.seed,
              known_hashes_file=Path(a.known_hashes) if a.known_hashes else None)
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
