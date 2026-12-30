"""Break an audit-set prediction dump down by compiler generation and class, beside the rule-based baseline.

The audit-derived sets (FORGE, DAppSCAN) mix compiler generations that the training corpus does and does not cover, and
their labels come from auditors rather than tools. This tool asks, for one prediction dump, where the detector fails:
per generation (Solidity 0.4 and 0.5, which the training corpus covers; 0.6 and 0.7; 0.8) it reports the number of
contracts and positives per class, the F1 at the run's wild thresholds, the AUROC and the AUPRC, and the F1 of the
rule-based keyword baseline carried in the same dump (``heuristic``), so that a ranking failure can be told from an
operating-point failure and a compiler-generation effect from a label-source effect. Contract-level bootstrap intervals
are given for the macro-F1 and mean AUROC of every generation.

Usage::

    python -m vsagnn.scripts.audit_breakdown --predictions <run>/base_cross_predictions.jsonl \
        --manifest data/raw/forge/manifest.jsonl --thresholds <run>/thresholds.json --output <run>/base_breakdown.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from ..data.types import VULNERABILITY_TYPES

GENERATIONS = {"0.4 and 0.5": ("0.4", "0.5"), "0.6 and 0.7": ("0.6", "0.7"), "0.8": ("0.8",)}


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _f1(y, pred):
    tp = int(((y == 1) & (pred == 1)).sum()); fp = int(((y == 0) & (pred == 1)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def _generation(version: str) -> str:
    parts = str(version or "").split(".")
    return ".".join(parts[:2]) if len(parts) >= 2 else "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--thresholds", required=True, help="the run's wild-validation thresholds.json")
    ap.add_argument("--method", default="model")
    ap.add_argument("--baseline", default="heuristic", help="baseline column of the dump to report beside the model")
    ap.add_argument("--min-positives", type=int, default=10)
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.predictions, encoding="utf-8") if l.strip()]
    gen_of = {}
    for line in open(a.manifest, encoding="utf-8"):
        r = json.loads(line); gen_of[r["contract_id"]] = _generation(r.get("compiler_version"))
    thr = json.load(open(a.thresholds)); thr = thr.get("thresholds", thr)
    V = VULNERABILITY_TYPES
    y = np.array([[r["y"][v] for v in V] for r in rows], dtype=int)
    m = np.array([[r["mask"][v] for v in V] for r in rows], dtype=bool)
    s = _sigmoid(np.array([[r[a.method][v] for v in V] for r in rows], dtype=float))
    pred = np.array([[int(s[i, ci] >= float(thr[v])) for ci, v in enumerate(V)] for i in range(len(rows))])
    has_base = all(a.baseline in r for r in rows)
    base = np.array([[int(r[a.baseline][v] > 0) for v in V] for r in rows]) if has_base else None
    gens = np.array([gen_of.get(r["contract_id"], "unknown") for r in rows])

    def evaluate(idx):
        out = {"n": int(len(idx)), "positives": {}, "f1": {}, "auroc": {}, "auprc": {}, "baseline_f1": {}}
        for ci, v in enumerate(V):
            keep = m[idx, ci]; yy = y[idx, ci][keep]
            out["positives"][v] = int(yy.sum())
            if yy.size == 0 or yy.sum() == 0:
                continue
            out["f1"][v] = _f1(yy, pred[idx, ci][keep])
            if has_base:
                out["baseline_f1"][v] = _f1(yy, base[idx, ci][keep])
            if (yy == 0).sum() > 0:
                out["auroc"][v] = float(roc_auc_score(yy, s[idx, ci][keep])); out["auprc"][v] = float(average_precision_score(yy, s[idx, ci][keep]))
        scored = [v for v in V if out["positives"].get(v, 0) >= a.min_positives and v in out["f1"]]
        out["classes_in_macro"] = scored
        out["macro_f1"] = float(np.mean([out["f1"][v] for v in scored])) if scored else None
        out["macro_auroc"] = float(np.mean([out["auroc"][v] for v in scored if v in out["auroc"]])) if scored else None
        out["baseline_macro_f1"] = float(np.mean([out["baseline_f1"][v] for v in scored])) if scored and has_base else None
        return out

    rs = np.random.RandomState(a.seed)
    ci = lambda xs: [float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5))] if xs else None
    result = {"predictions": a.predictions, "manifest": a.manifest, "method": a.method, "baseline": a.baseline if has_base else None,
              "min_positives": a.min_positives, "resamples": a.resamples, "thresholds": {v: float(thr[v]) for v in V}, "groups": {}}
    groups = {"all": np.arange(len(rows))}
    for name, members in GENERATIONS.items():
        groups[name] = np.where(np.isin(gens, members))[0]
    for name, idx in groups.items():
        if len(idx) == 0:
            continue
        point = evaluate(idx)
        mf, ma, mb = [], [], []
        for _ in range(a.resamples):
            e = evaluate(idx[rs.randint(0, len(idx), len(idx))])
            if e["macro_f1"] is not None:
                mf.append(e["macro_f1"])
                if e["macro_auroc"] is not None:
                    ma.append(e["macro_auroc"])
                if e["baseline_macro_f1"] is not None:
                    mb.append(e["baseline_macro_f1"])
        point["macro_f1_ci95"] = ci(mf); point["macro_auroc_ci95"] = ci(ma); point["baseline_macro_f1_ci95"] = ci(mb)
        result["groups"][name] = point
    result["generation_counts"] = {g: int((gens == g).sum()) for g in sorted(set(gens))}
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    for name, g in result["groups"].items():
        print(f"{name:12s} n={g['n']:5d} macro-F1 {g['macro_f1'] if g['macro_f1'] is None else round(g['macro_f1'], 3)} "
              f"mean AUROC {g['macro_auroc'] if g['macro_auroc'] is None else round(g['macro_auroc'], 3)} "
              f"baseline macro-F1 {g['baseline_macro_f1'] if g['baseline_macro_f1'] is None else round(g['baseline_macro_f1'], 3)} classes {g['classes_in_macro']}")


if __name__ == "__main__":
    main()
