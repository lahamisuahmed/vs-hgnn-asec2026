"""Build the ``wild_dive`` training corpus: SmartBugs-Wild (solc 0.4) plus the non-overlapping
DIVE contracts (two thirds solc 0.8) re-labelled under this study's consensus rule
(optimisation item 3: modern-compiler training data).

Chapter Four showed that the wild-trained model transfers to the solc 0.4/0.5 part of DIVE
(AUROC 0.8 to 0.9 on the classes that transfer) but degrades on the solc 0.6 to 0.8 part, where
the training corpus has almost no examples. This script concatenates the two manifests so the
ordinary random split of ``DatasetManager`` produces training, validation and test splits that
contain both generations of contracts; per-source metrics are then computed from the
prediction dumps (contract ids of DIVE records start with ``dive_``).

Label view for the DIVE records: ``consensus_labels``/``consensus_mask`` from
``vsagnn.data.dive`` (at least two of DIVE's six tools, three for arithmetic, single-tool
findings masked), i.e. the same rule as the wild corpus, so the label semantics do not change
across sources. DIVE's published single-tool labels are *not* used for training. The wild
records are copied unchanged. Since the DIVE manifest was already built with every exact and
template copy of a wild contract removed (``dive_build_summary.json``), the two parts share no
contract, and SmartBugs-Curated templates were excluded from both.

Usage:
    vsagnn-build-wild-dive --wild data/raw/wild/manifest.jsonl --dive data/raw/dive/manifest.jsonl \
        --out data/raw/wild_dive/manifest.jsonl [--dive-min-version 0.6]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .types import VULNERABILITY_TYPES


import re

_PRAGMA = re.compile(r"pragma\s+solidity\s*([^;]+);")


def _major_minor(version: str | None) -> tuple[int, int] | None:
    if not version:
        return None
    m = re.search(r"(\d+)\.(\d+)", str(version))
    return (int(m.group(1)), int(m.group(2))) if m else None


def pragma_version(source: str) -> tuple[int, int] | None:
    """The (major, minor) of the first version pragma in the source, e.g. (0, 8). The manifest's
    ``compiler_version`` field is the *chosen* compiler, which for DIVE is a placeholder, so the
    generation of a contract is read from its pragma instead."""
    m = _PRAGMA.search(source or "")
    return _major_minor(m.group(1)) if m else None


def build(wild: Path, dive: Path, out: Path, *, dive_min_version: str | None, dive_max: int | None, seed: int) -> dict:
    out.parent.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    per_class = {src: {vt: Counter() for vt in VULNERABILITY_TYPES} for src in ("wild", "dive")}
    seen_hashes: set[str] = set()
    min_v = _major_minor(dive_min_version) if dive_min_version else None
    rows_out = []
    with wild.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            seen_hashes.add(r["source_hash"])
            r["dataset"] = "wild"
            r["source"] = "wild"
            v = pragma_version(r.get("source_code", ""))
            r["pragma_generation"] = f"{v[0]}.{v[1]}" if v else None
            rows_out.append(r)
            stats["wild"] += 1
            for vt in VULNERABILITY_TYPES:
                per_class["wild"][vt]["masked" if not r["label_mask"].get(vt, 1) else ("positive" if r["labels"].get(vt) else "negative")] += 1
    dive_rows = []
    with dive.open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["source_hash"] in seen_hashes:
                stats["dive_dropped_overlap"] += 1
                continue
            v = pragma_version(r.get("source_code", ""))
            r["pragma_generation"] = f"{v[0]}.{v[1]}" if v else None
            if min_v is not None and (v is None or v < min_v):
                stats["dive_dropped_below_min_version"] += 1
                continue
            r["published_labels"] = r["labels"]
            r["published_mask"] = r.get("label_mask", {vt: 1 for vt in VULNERABILITY_TYPES})
            r["labels"] = dict(r["consensus_labels"])
            r["label_mask"] = dict(r["consensus_mask"])
            r["vulnerability_type"] = next((vt for vt in VULNERABILITY_TYPES if r["labels"].get(vt) and r["label_mask"].get(vt)), "clean")
            r["dataset"] = "dive"
            r["source"] = "dive"
            dive_rows.append(r)
    if dive_max is not None and len(dive_rows) > dive_max:
        import random
        random.Random(seed).shuffle(dive_rows)
        stats["dive_dropped_sampling"] += len(dive_rows) - dive_max
        dive_rows = dive_rows[:dive_max]
    for r in dive_rows:
        rows_out.append(r)
        stats["dive"] += 1
        for vt in VULNERABILITY_TYPES:
            per_class["dive"][vt]["masked" if not r["label_mask"].get(vt, 1) else ("positive" if r["labels"].get(vt) else "negative")] += 1
    with out.open("w", encoding="utf-8") as fh:
        for r in rows_out:
            fh.write(json.dumps(r) + "\n")
    versions = Counter()
    for r in rows_out:
        versions[f"{r['source']}:{r.get('pragma_generation') or 'none'}"] += 1
    summary = {"records": len(rows_out), "counts": dict(stats), "per_class": {s: {vt: dict(c) for vt, c in pc.items()} for s, pc in per_class.items()},
               "versions": dict(versions), "dive_label_view": "consensus", "dive_min_version": dive_min_version}
    out.with_name("build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--wild", default="data/raw/wild/manifest.jsonl")
    p.add_argument("--dive", default="data/raw/dive/manifest.jsonl")
    p.add_argument("--out", default="data/raw/wild_dive/manifest.jsonl")
    p.add_argument("--dive-min-version", default=None, help="keep only DIVE contracts at or above this solc minor version, e.g. 0.6")
    p.add_argument("--dive-max", type=int, default=None, help="cap the number of DIVE records (random, seeded)")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    s = build(Path(a.wild), Path(a.dive), Path(a.out), dive_min_version=a.dive_min_version, dive_max=a.dive_max, seed=a.seed)
    print(json.dumps({k: s[k] for k in ("records", "counts", "versions")}, indent=1))
    for src in ("wild", "dive"):
        print(src, {vt: s["per_class"][src][vt].get("positive", 0) for vt in VULNERABILITY_TYPES})


if __name__ == "__main__":
    main()
