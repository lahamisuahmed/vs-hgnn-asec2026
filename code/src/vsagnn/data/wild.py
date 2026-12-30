"""Build a tool-consensus-labelled manifest from SmartBugs-Wild + SmartBugs-Results.

SmartBugs-Wild (Durieux et al., ICSE 2020) is 47,398 verified Ethereum contracts;
SmartBugs-Results holds the findings of 9 analysis tools on each, already mapped to
DASP categories. Labels are derived the way DIVE (Sci. Data 2026) derives its labels —
by tool agreement — with an explicit per-class *mask* so that weakly supported labels
are neither trusted nor treated as clean:

    votes >= positive_min_votes[cls]  -> label 1, mask 1  (consensus positive)
    votes == 0                        -> label 0, mask 1  (no tool flags it)
    otherwise                         -> label 0, mask 0  (uncertain: excluded from loss/metrics)

Exact duplicates (SmartBugs' duplicates.json + source hash) are collapsed, and any contract
whose identifier-normalised template matches a SmartBugs-Curated contract is dropped so the
gold test set never leaks into training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .leakage import normalize_source
from .types import VULNERABILITY_TYPES

CATEGORY_MAP = {
    "reentrancy": "reentrancy",
    "arithmetic": "arithmetic",
    "unchecked_low_calls": "unchecked_call",
    "time_manipulation": "timestamp",
    "access_control": "access_control",
    "front_running": "front_running",
    "denial_service": "denial_of_service",
    "bad_randomness": "bad_randomness",
}
# Minimum number of *distinct tools* that must flag a category. Arithmetic is set higher
# because Oyente/Osiris/Mythril over-report integer issues (see ICSE 2020 paper, Table 5).
DEFAULT_MIN_VOTES = {vt: 2 for vt in VULNERABILITY_TYPES}
DEFAULT_MIN_VOTES["arithmetic"] = 3
# No wild tool covers bad_randomness -> every wild contract is masked for that class.
UNCOVERED = {"bad_randomness"}


def _template_hash(source: str) -> str:
    return hashlib.sha256(normalize_source(source).encode("utf-8")).hexdigest()


RESULTS_URL = "https://raw.githubusercontent.com/smartbugs/smartbugs-results/master/metadata/results_wild.json"
CONTRACT_URL = "https://raw.githubusercontent.com/smartbugs/smartbugs-wild/master/contracts/{addr}.sol"


def _download(url: str, dest: Path) -> bool:
    import urllib.request
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            body = r.read()
        if not body.strip():
            return False
        dest.write_bytes(body)
        return True
    except Exception:
        return False


def sample_and_download(results_json: Path, contracts_dir: Path, n: int, min_votes: dict[str, int], seed: int = 42) -> dict:
    """Small-run mode: pick ~n addresses spread across classes (plus clean ones) and fetch only
    those .sol files from GitHub, so a smoke test needs a few MB instead of the 1.2 GB clone."""
    if not results_json.exists():
        print(f"downloading tool results summary (33 MB) -> {results_json}")
        if not _download(RESULTS_URL, results_json):
            raise SystemExit("could not download results_wild.json (network?)")
    results = json.loads(results_json.read_text())
    rng = random.Random(seed)
    by_class: dict[str, list[str]] = defaultdict(list)
    clean: list[str] = []
    for addr, item in results.items():
        votes: dict[str, set[str]] = defaultdict(set)
        for tool, res in item.get("tools", {}).items():
            for cat in (res.get("categories") or {}):
                if cat in CATEGORY_MAP:
                    votes[CATEGORY_MAP[cat]].add(tool)
        hit = [vt for vt in VULNERABILITY_TYPES if len(votes.get(vt, ())) >= min_votes[vt]]
        if hit:
            by_class[hit[0]].append(addr)
        elif not votes:
            clean.append(addr)
    classes = [c for c in VULNERABILITY_TYPES if by_class[c]]
    per_class = max(1, int(n * 0.7 / len(classes)))
    chosen: list[str] = []
    for c in classes:
        rng.shuffle(by_class[c]); chosen += by_class[c][:per_class]
    rng.shuffle(clean); chosen += clean[: max(1, n - len(chosen))]
    got = 0
    for addr in chosen:
        dest = contracts_dir / f"{addr}.sol"
        if dest.exists() or _download(CONTRACT_URL.format(addr=addr), dest):
            got += 1
    return {"requested": len(chosen), "downloaded": got, "classes": {c: min(per_class, len(by_class[c])) for c in classes}}


def build(results_json: Path, contracts_dir: Path, duplicates_json: Path, out: Path, *,
          exclude_manifests: list[Path], min_votes: dict[str, int], max_negatives: int | None,
          seed: int = 42) -> dict:
    results = json.loads(results_json.read_text())
    dup = json.loads(duplicates_json.read_text()) if (duplicates_json and duplicates_json.is_file() and duplicates_json.stat().st_size > 2) else {}
    # duplicates.json: representative -> [members]; keep only representatives
    members = {m for rep, ms in dup.items() for m in ms if m != rep}

    excluded_templates: set[str] = set()
    for m in exclude_manifests:
        if not m.is_file():
            print(f"warning: exclusion manifest {m} not found - gold-set leakage guard skipped for it")
            continue
        for line in m.read_text().splitlines():
            excluded_templates.add(_template_hash(json.loads(line)["source_code"]))

    stats = Counter()
    seen_hash: set[str] = set()
    seen_template: set[str] = set()
    positives, negatives = [], []
    for addr, item in results.items():
        if addr in members:
            stats["skipped_smartbugs_duplicate"] += 1
            continue
        path = contracts_dir / f"{addr}.sol"
        if not path.exists():
            stats["missing_source"] += 1
            continue
        src = path.read_text(encoding="utf-8", errors="ignore")
        if not src.strip():
            stats["empty_source"] += 1
            continue
        h = hashlib.sha256(src.encode("utf-8")).hexdigest()
        if h in seen_hash:
            stats["skipped_exact_duplicate"] += 1
            continue
        t = _template_hash(src)
        if t in excluded_templates:
            stats["skipped_matches_gold_set"] += 1
            continue
        if t in seen_template:
            stats["skipped_template_duplicate"] += 1
            continue
        seen_hash.add(h); seen_template.add(t)

        votes: dict[str, set[str]] = defaultdict(set)
        for tool, res in item.get("tools", {}).items():
            for cat in (res.get("categories") or {}):
                if cat in CATEGORY_MAP:
                    votes[CATEGORY_MAP[cat]].add(tool)
        labels, mask = {}, {}
        for vt in VULNERABILITY_TYPES:
            n = len(votes.get(vt, ()))
            if vt in UNCOVERED:
                labels[vt], mask[vt] = 0, 0
            elif n >= min_votes[vt]:
                labels[vt], mask[vt] = 1, 1
            elif n == 0:
                labels[vt], mask[vt] = 0, 1
            else:
                labels[vt], mask[vt] = 0, 0
        rec = {
            "contract_id": addr,
            "source_path": str(path),
            "source_hash": h,
            "source_code": src,
            "labels": labels,
            "label_mask": mask,
            "tool_votes": {vt: sorted(v) for vt, v in votes.items()},
            "vulnerability_type": next((v for v in VULNERABILITY_TYPES if labels[v]), "clean"),
            "compiler_version": "0.4.26",
            "chain": "ethereum",
            "dataset": "wild",
        }
        (positives if any(labels.values()) else negatives).append(rec)

    rng = random.Random(seed)
    rng.shuffle(negatives)
    if max_negatives is not None:
        negatives = negatives[:max_negatives]
    records = positives + negatives
    rng.shuffle(records)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    per_class = {vt: {"positive": sum(r["labels"][vt] for r in records),
                      "negative": sum(1 for r in records if r["label_mask"][vt] and not r["labels"][vt]),
                      "masked": sum(1 for r in records if not r["label_mask"][vt])} for vt in VULNERABILITY_TYPES}
    summary = {"records": len(records), "positives_any": len(positives), "negatives_all_clean": len(negatives),
               "min_votes": min_votes, "per_class": per_class, "filters": dict(stats)}
    (out.parent / "build_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    p.add_argument("--contracts", required=True)
    p.add_argument("--duplicates", default=None, help="smartbugs-wild/duplicates.json (optional)")
    p.add_argument("--out", default="data/raw/wild/manifest.jsonl")
    p.add_argument("--exclude", nargs="*", default=["data/raw/smartbugs/manifest.jsonl"])
    p.add_argument("--max-negatives", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sample", type=int, default=None,
                   help="small-run mode: download only ~N contracts from GitHub (no full clone needed)")
    a = p.parse_args()
    if a.sample:
        info = sample_and_download(Path(a.results), Path(a.contracts), a.sample, DEFAULT_MIN_VOTES, a.seed)
        print("sampled:", json.dumps(info))
    s = build(Path(a.results), Path(a.contracts), Path(a.duplicates) if a.duplicates else Path("/nonexistent"), Path(a.out),
              exclude_manifests=[Path(x) for x in a.exclude], min_votes=DEFAULT_MIN_VOTES,
              max_negatives=a.max_negatives, seed=a.seed)
    print(json.dumps(s, indent=2))


if __name__ == "__main__":
    main()
