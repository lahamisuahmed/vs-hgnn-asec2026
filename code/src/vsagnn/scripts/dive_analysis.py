"""Analyse a cross-dataset prediction dump on DIVE under two label views and by compiler version.

Views:
  published  - DIVE's labels as shipped (every class scored for every contract).
  consensus  - DIVE's own tool votes re-labelled under the project's rule (>=2 tools, >=3 for
               arithmetic; single-tool contracts masked).  Same predictions, different labels.
Version split: the training corpus is almost entirely solc 0.4; DIVE mixes 0.4 to 0.8, so the
metrics are also reported for the 0.4/0.5 contracts and the 0.6 to 0.8 contracts separately.

Usage::

    vsagnn-dive-analysis --predictions <cross_wild_to_dive_predictions.jsonl> --manifest data/raw/dive/manifest.jsonl \
        --thresholds <thresholds.json> --output <dive_analysis.json> [--resamples 1000]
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


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def _f1(y, pred):
    tp = int(((y == 1) & (pred == 1)).sum()); fp = int(((y == 0) & (pred == 1)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def _auc(y, p):
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None


def _pragma_minor(src: str) -> str:
    m = re.search(r"pragma\s+solidity\s+[\^>=<~ ]*([0-9]+\.[0-9]+)", src)
    return m.group(1) if m else "none"


def _view_metrics(rows, Y, M, P, thr, classes, rng=None, resamples=0):
    n = len(rows)
    def _once(idx):
        f1s, aucs = {}, {}
        for ci, v in enumerate(classes):
            keep = M[idx, ci]; y = Y[idx, ci][keep]; p = P[idx, ci][keep]
            if y.size == 0 or y.sum() == 0:
                continue
            f1s[v] = _f1(y, (p >= thr[v]).astype(int)); aucs[v] = _auc(y, p)
        macro = float(np.mean(list(f1s.values()))) if f1s else 0.0
        return macro, f1s, aucs
    macro, f1s, aucs = _once(np.arange(n))
    out = {"n": n, "macro_f1": macro, "per_class": {}}
    for ci, v in enumerate(classes):
        keep = M[:, ci]
        out["per_class"][v] = {"positives": int(Y[:, ci][keep].sum()), "scored": int(keep.sum()),
                               "f1": f1s.get(v), "auroc": aucs.get(v)}
    if resamples and rng is not None:
        macros = np.empty(resamples); pc = {v: {"f1": [], "auroc": []} for v in classes}
        for b in range(resamples):
            idx = rng.integers(0, n, n); m_, f_, a_ = _once(idx); macros[b] = m_
            for v in classes:
                if v in f_:
                    pc[v]["f1"].append(f_[v])
                    if a_[v] is not None:
                        pc[v]["auroc"].append(a_[v])
        out["macro_f1_ci95"] = [float(np.percentile(macros, 2.5)), float(np.percentile(macros, 97.5))]
        for v in classes:
            for k in ("f1", "auroc"):
                a = np.asarray(pc[v][k]); out["per_class"][v][f"{k}_ci95"] = [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if a.size else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--thresholds", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--resamples", type=int, default=1000)
    a = ap.parse_args()

    rows = [json.loads(l) for l in Path(a.predictions).open(encoding="utf-8") if l.strip()]
    ids = {r["contract_id"] for r in rows}
    man = {}
    with Path(a.manifest).open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            if r["contract_id"] in ids:
                man[r["contract_id"]] = {"c_labels": r["consensus_labels"], "c_mask": r["consensus_mask"],
                                         "votes": r.get("tool_votes", {}), "minor": _pragma_minor(r["source_code"]),
                                         "lines": r["source_code"].count("\n") + 1}
    rows = [r for r in rows if r["contract_id"] in man]
    thr = {v: float(x) for v, x in json.loads(Path(a.thresholds).read_text())["thresholds"].items()}
    C = list(VULNERABILITY_TYPES)
    P = _sig([[r["model"][v] for v in C] for r in rows])
    Yp = np.array([[r["y"][v] for v in C] for r in rows]); Mp = np.array([[r["mask"][v] for v in C] for r in rows]) > 0
    Yc = np.array([[man[r["contract_id"]]["c_labels"][v] for v in C] for r in rows])
    Mc = np.array([[man[r["contract_id"]]["c_mask"][v] for v in C] for r in rows]) > 0
    rng = np.random.default_rng(0)
    report = {"n_scored": len(rows),
              "published": _view_metrics(rows, Yp, Mp, P, thr, C, rng, a.resamples),
              "consensus": _view_metrics(rows, Yc, Mc, P, thr, C, rng, a.resamples)}
    # agreement between the two label views where both are defined
    report["label_view_agreement"] = {v: float((Yp[:, i][Mc[:, i]] == Yc[:, i][Mc[:, i]]).mean()) if Mc[:, i].any() else None for i, v in enumerate(C)}
    # which DIVE tools set the published positives
    tool_share = {}
    for i, v in enumerate(C):
        cnt = Counter(); npos = 0
        for r, y in zip(rows, Yp[:, i]):
            if y:
                npos += 1
                for t in man[r["contract_id"]]["votes"].get(v, []):
                    cnt[t] += 1
        tool_share[v] = {"positives": npos, "tool_votes": dict(cnt.most_common())}
    report["published_positive_tool_votes"] = tool_share
    # version split
    minors = np.array([man[r["contract_id"]]["minor"] for r in rows])
    report["version_histogram"] = dict(Counter(minors.tolist()).most_common())
    old = np.isin(minors, ["0.4", "0.5"]); new = np.isin(minors, ["0.6", "0.7", "0.8"])
    for name, sel in (("solc_0.4_0.5", old), ("solc_0.6_to_0.8", new)):
        idx = np.where(sel)[0]
        sub = [rows[i] for i in idx]
        report[f"published_{name}"] = _view_metrics(sub, Yp[idx], Mp[idx], P[idx], thr, C)
        report[f"consensus_{name}"] = _view_metrics(sub, Yc[idx], Mc[idx], P[idx], thr, C)
    report["median_lines"] = float(np.median([man[r["contract_id"]]["lines"] for r in rows]))
    Path(a.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    for view in ("published", "consensus"):
        r = report[view]
        print(f"{view:10s} n={r['n']} macro-F1 {r['macro_f1']:.3f} CI {r.get('macro_f1_ci95')}")
        for v in C:
            pc = r["per_class"][v]
            print(f"   {v:18s} pos {pc['positives']:6d}/{pc['scored']:6d} F1 {pc['f1'] if pc['f1'] is None else round(pc['f1'],3)} AUROC {pc['auroc'] if pc['auroc'] is None else round(pc['auroc'],3)}")
    print("versions", report["version_histogram"])
    for name in ("solc_0.4_0.5", "solc_0.6_to_0.8"):
        print(name, "published macro", round(report[f"published_{name}"]["macro_f1"], 3), "n", report[f"published_{name}"]["n"],
              "| consensus macro", round(report[f"consensus_{name}"]["macro_f1"], 3),
              {v: (round(report[f"consensus_{name}"]["per_class"][v]["auroc"], 2) if report[f"consensus_{name}"]["per_class"][v]["auroc"] else None) for v in C})


if __name__ == "__main__":
    main()
