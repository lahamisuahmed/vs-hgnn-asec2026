"""Per-source metrics for a run trained on the ``wild_dive`` corpus (optimisation item 3).

The test split of ``wild_dive`` mixes SmartBugs-Wild contracts (solc 0.4) and DIVE contracts
(mostly solc 0.8). This script splits a prediction dump into groups (wild; dive; dive solc
0.4/0.5; dive solc 0.6 to 0.8) using the corpus manifest, and reports per-class F1 and AUROC and
macro-F1 with a contract-level bootstrap interval for every method in the file, at the
thresholds of the evaluation report (the ``model`` column) or 0.5 (other columns, which a merge
with ``vsagnn-merge-predictions`` has already shifted to their own operating point).

Usage:
    vsagnn-source-breakdown --predictions <run>/eval_in_domain_predictions.jsonl \
        --report <run>/eval_in_domain.json --manifest data/raw/wild_dive/manifest.jsonl \
        --output <run>/source_breakdown.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from ..data.types import VULNERABILITY_TYPES


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _f1(y, pred):
    tp = int(((y == 1) & (pred == 1)).sum()); fp = int(((y == 0) & (pred == 1)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def _group_of(cid: str, meta: dict) -> list[str]:
    src = meta.get("source") or ("dive" if cid.startswith("dive_") else "wild")
    groups = [src]
    if src == "dive":
        gen = meta.get("pragma_generation") or ""
        if gen in ("0.4", "0.5"):
            groups.append("dive_solc_0.4_0.5")
        elif gen in ("0.6", "0.7", "0.8"):
            groups.append("dive_solc_0.6_to_0.8")
    return groups


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--manifest", required=True, help="wild_dive manifest (source and pragma generation per contract)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--resamples", type=int, default=500)
    ap.add_argument("--min-positives", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    meta = {}
    with Path(a.manifest).open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            meta[r["contract_id"]] = {"source": r.get("source"), "pragma_generation": r.get("pragma_generation")}
    rows = [json.loads(l) for l in Path(a.predictions).open(encoding="utf-8") if l.strip()]
    methods = [k for k in rows[0].keys() if k not in ("contract_id", "y", "mask")]
    report = json.loads(Path(a.report).read_text(encoding="utf-8"))
    thr = {k: ({v: float(report["thresholds"].get(v, 0.5)) for v in VULNERABILITY_TYPES} if k == "model" else {v: 0.5 for v in VULNERABILITY_TYPES}) for k in methods}
    groups = {}
    for i, r in enumerate(rows):
        for g in _group_of(r["contract_id"], meta.get(r["contract_id"], {})):
            groups.setdefault(g, []).append(i)
    groups["all"] = list(range(len(rows)))
    y = np.array([[r["y"][v] for v in VULNERABILITY_TYPES] for r in rows], dtype=int)
    m = np.array([[r["mask"][v] for v in VULNERABILITY_TYPES] for r in rows], dtype=bool)
    scores = {k: _sigmoid(np.array([[r[k][v] for v in VULNERABILITY_TYPES] for r in rows], dtype=float)) for k in methods}
    rng = np.random.default_rng(a.seed)
    out = {"n": len(rows), "methods": methods, "min_positives": a.min_positives, "groups": {}}

    def evaluate(idx, classes, k):
        f1s = {}
        for v in classes:
            ci = VULNERABILITY_TYPES.index(v)
            keep = m[idx, ci]; yy = y[idx, ci][keep]; ss = scores[k][idx, ci][keep]
            if yy.size == 0 or yy.sum() == 0:
                continue
            f1s[v] = _f1(yy, (ss >= thr[k][v]).astype(int))
        return float(np.mean(list(f1s.values()))) if f1s else float("nan"), f1s

    for g, idx in groups.items():
        idx = np.array(idx)
        pos = {v: int(y[idx, ci][m[idx, ci]].sum()) for ci, v in enumerate(VULNERABILITY_TYPES)}
        classes = [v for v in VULNERABILITY_TYPES if pos[v] >= a.min_positives]
        entry = {"n": int(len(idx)), "positives": pos, "classes_averaged": classes, "methods": {}}
        boots = {k: [] for k in methods}
        for _ in range(a.resamples):
            bi = rng.choice(idx, len(idx), replace=True)
            for k in methods:
                boots[k].append(evaluate(bi, classes, k)[0])
        for k in methods:
            point, f1s = evaluate(idx, classes, k)
            aucs = {}
            for v in classes:
                ci = VULNERABILITY_TYPES.index(v)
                keep = m[idx, ci]; yy = y[idx, ci][keep]; ss = scores[k][idx, ci][keep]
                aucs[v] = float(roc_auc_score(yy, ss)) if yy.min() != yy.max() else None
            b = np.array(boots[k])
            entry["methods"][k] = {"macro_f1": point, "macro_f1_ci95": [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))], "f1": f1s, "auroc": aucs}
            if k != "model" and "model" in methods:
                d = np.array(boots["model"]) - b
                entry["methods"][k]["model_minus_this"] = {"delta": entry["methods"]["model"]["macro_f1"] - point if "model" in entry["methods"] else None,
                                                           "delta_ci95": [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))],
                                                           "p_one_sided": float(np.mean(d <= 0))}
        out["groups"][g] = entry
        print(f"{g}: n={len(idx)} classes={classes}")
        for k in methods:
            e = entry["methods"][k]
            print(f"   {k:16s} macro-F1 {e['macro_f1']:.3f} CI [{e['macro_f1_ci95'][0]:.3f}, {e['macro_f1_ci95'][1]:.3f}]  AUROC " + ", ".join(f"{v} {e['auroc'][v]:.2f}" for v in classes if e["auroc"].get(v) is not None))
    Path(a.output).write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
