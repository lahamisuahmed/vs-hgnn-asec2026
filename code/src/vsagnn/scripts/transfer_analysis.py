"""Why do some classes transfer from tool-labelled training data to human-labelled data and others not?

Produces one JSON report with four pieces of evidence per class:

1. Ranking versus thresholding.  On the human-labelled set: AUROC, the F1 at the validation-tuned
   threshold actually used, and the best F1 any threshold could reach (oracle).  A large gap between
   the two F1 values with a high AUROC means the model ranks correctly and only the operating point
   moved (a calibration shift); a low AUROC means the ranking itself fails.
2. Score shift.  Median model probability for positives and negatives on the wild test set and on
   the human-labelled set.
3. Label-rule ceiling.  For the curated contracts that SmartBugs also ran its tools on, the training
   labelling rule (>=2 tools agree, >=3 for arithmetic) is applied to the tools' output and compared
   with the human label.  This is the accuracy the training labels themselves would score on the
   human set; a model trained on those labels cannot be expected to beat it.
4. Size and version shift.  Median source lines and dominant pragma of positives per class in the
   training corpus versus the human-labelled set.

Usage::

    vsagnn-transfer-analysis --wild-predictions <in_domain_predictions.jsonl> \
        --target-predictions <cross_predictions.jsonl> --wild-manifest data/raw/wild/manifest.jsonl \
        --target-manifest data/raw/smartbugs/manifest.jsonl \
        --tool-results /home/claude/data/smartbugs-results/results_curated.json --output <report.json>
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from ..data.types import VULNERABILITY_TYPES
from ..data.wild import CATEGORY_MAP, DEFAULT_MIN_VOTES


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def _load_preds(path: Path):
    rows = [json.loads(l) for l in Path(path).open(encoding="utf-8") if l.strip()]
    return rows


def _f1(y, pred):
    tp = int(((y == 1) & (pred == 1)).sum()); fp = int(((y == 0) & (pred == 1)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def _best_f1(y, p):
    best = (0.0, 0.5)
    for t in np.linspace(0.05, 0.95, 19):
        f = _f1(y, (p >= t).astype(int))
        if f > best[0]:
            best = (f, float(t))
    return best


def _class_arrays(rows, vt):
    y = np.array([r["y"][vt] for r in rows]); m = np.array([r["mask"][vt] for r in rows]) > 0
    p = _sigmoid([r["model"][vt] for r in rows])
    return y[m], p[m]


def _pragma(src: str) -> str:
    m = re.search(r"pragma\s+solidity\s+[\^>=<~ ]*([0-9]+\.[0-9]+)", src)
    return m.group(1) if m else "none"


def _manifest_stats(path: Path):
    """Per class: median lines and pragma histogram of positives; overall size."""
    per = {vt: {"lines": [], "pragmas": Counter()} for vt in VULNERABILITY_TYPES}
    all_lines = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            src = r.get("source_code", "")
            n = src.count("\n") + 1
            all_lines.append(n)
            for vt in VULNERABILITY_TYPES:
                if r["labels"].get(vt):
                    per[vt]["lines"].append(n); per[vt]["pragmas"][_pragma(src)] += 1
    out = {"median_lines_all": float(np.median(all_lines)) if all_lines else None, "per_class": {}}
    for vt in VULNERABILITY_TYPES:
        L = per[vt]["lines"]
        out["per_class"][vt] = {
            "positives": len(L),
            "median_lines_positives": float(np.median(L)) if L else None,
            "top_pragmas": per[vt]["pragmas"].most_common(3),
        }
    return out


def _label_rule_ceiling(target_manifest: Path, tool_results: Path):
    res = json.loads(Path(tool_results).read_text(encoding="utf-8"))
    out = {vt: {"n": 0, "agree": 0, "human_pos": 0, "rule_pos": 0, "tp": 0, "fp": 0, "fn": 0, "one_tool_masked": 0} for vt in VULNERABILITY_TYPES}
    matched = 0
    with Path(target_manifest).open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            stem = Path(r.get("source_path", r["contract_id"])).stem
            if stem not in res:
                continue
            matched += 1
            votes = {vt: 0 for vt in VULNERABILITY_TYPES}
            for tool, tr in res[stem].get("tools", {}).items():
                for cat in (tr.get("categories") or {}):
                    if cat in CATEGORY_MAP:
                        votes[CATEGORY_MAP[cat]] += 1
            for vt in VULNERABILITY_TYPES:
                human = int(r["labels"].get(vt, 0)); n = votes[vt]
                if n >= DEFAULT_MIN_VOTES[vt]:
                    rule = 1
                elif n == 0:
                    rule = 0
                else:
                    out[vt]["one_tool_masked"] += 1
                    continue
                o = out[vt]; o["n"] += 1; o["human_pos"] += human; o["rule_pos"] += rule; o["agree"] += int(rule == human)
                o["tp"] += int(rule and human); o["fp"] += int(rule and not human); o["fn"] += int(human and not rule)
    for vt, o in out.items():
        o["accuracy"] = o["agree"] / o["n"] if o["n"] else None
        o["f1_of_rule_vs_human"] = (2 * o["tp"] / (2 * o["tp"] + o["fp"] + o["fn"])) if (2 * o["tp"] + o["fp"] + o["fn"]) else None
    return {"contracts_with_tool_results": matched, "per_class": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wild-predictions", required=True)
    ap.add_argument("--target-predictions", required=True)
    ap.add_argument("--wild-manifest", required=True)
    ap.add_argument("--target-manifest", required=True)
    ap.add_argument("--tool-results", default=None)
    ap.add_argument("--thresholds", required=True, help="evaluation JSON with the thresholds used")
    ap.add_argument("--output", required=True)
    a = ap.parse_args()

    wild = _load_preds(a.wild_predictions); tgt = _load_preds(a.target_predictions)
    thr = json.loads(Path(a.thresholds).read_text(encoding="utf-8"))["thresholds"]
    report = {"n_wild_test": len(wild), "n_target": len(tgt), "per_class": {}}
    for vt in VULNERABILITY_TYPES:
        yw, pw = _class_arrays(wild, vt); yt, pt = _class_arrays(tgt, vt)
        entry = {"threshold_used": thr.get(vt)}
        if yt.size and yt.min() != yt.max():
            t = float(thr.get(vt, 0.5))
            entry["target"] = {
                "positives": int(yt.sum()), "negatives": int((yt == 0).sum()),
                "auroc": float(roc_auc_score(yt, pt)),
                "f1_at_used_threshold": _f1(yt, (pt >= t).astype(int)),
                "recall_at_used_threshold": float(((pt >= t) & (yt == 1)).sum() / max(yt.sum(), 1)),
                "best_f1_any_threshold": _best_f1(yt, pt)[0], "best_threshold": _best_f1(yt, pt)[1],
                "median_prob_positives": float(np.median(pt[yt == 1])), "median_prob_negatives": float(np.median(pt[yt == 0])),
                "share_positives_above_threshold": float((pt[yt == 1] >= t).mean()),
            }
        if yw.size and yw.min() != yw.max():
            t = float(thr.get(vt, 0.5))
            entry["wild_test"] = {
                "positives": int(yw.sum()), "negatives": int((yw == 0).sum()), "auroc": float(roc_auc_score(yw, pw)),
                "f1_at_used_threshold": _f1(yw, (pw >= t).astype(int)),
                "median_prob_positives": float(np.median(pw[yw == 1])), "median_prob_negatives": float(np.median(pw[yw == 0])),
            }
        report["per_class"][vt] = entry
    report["size_version_shift"] = {"wild": _manifest_stats(Path(a.wild_manifest)), "target": _manifest_stats(Path(a.target_manifest))}
    if a.tool_results:
        report["label_rule_ceiling"] = _label_rule_ceiling(Path(a.target_manifest), Path(a.tool_results))
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    for vt, e in report["per_class"].items():
        if "target" in e:
            tg = e["target"]
            print(f"{vt:18s} AUROC {tg['auroc']:.3f}  F1@used {tg['f1_at_used_threshold']:.3f}  bestF1 {tg['best_f1_any_threshold']:.3f}@{tg['best_threshold']:.2f}  "
                  f"med p+ {tg['median_prob_positives']:.2f} p- {tg['median_prob_negatives']:.2f}")
    if "label_rule_ceiling" in report:
        for vt, o in report["label_rule_ceiling"]["per_class"].items():
            if o["n"]:
                print(f"rule-vs-human {vt:18s} n={o['n']:3d} acc={o['accuracy']:.2f} F1={o['f1_of_rule_vs_human']}")


if __name__ == "__main__":
    main()
