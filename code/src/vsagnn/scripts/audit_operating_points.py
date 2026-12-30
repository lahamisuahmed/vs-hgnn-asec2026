"""Operating points on an audit-derived test set (FORGE, DAppSCAN), two-fold by project.

Section 3.7.4 scores a never-seen set with the thresholds tuned on wild validation (pure transfer). Section 4.10.1 showed
that the loss under shift sits at the operating point, and that a small labelled sample of the target population repairs
it. This tool measures both on one prediction dump:

* ``wild``: every class at the model's own wild-validation threshold (the thresholds.json of the run);
* ``source``: the set is split into two folds by project (fixed seed, so a project never tunes its own threshold), each
  class's threshold is tuned to maximise F1 on one fold and applied to the other, and the two scored folds are pooled;
* AUROC and AUPRC per class, which need no threshold, are reported alongside so that a ranking failure can be told from
  an operating-point failure (Proposition 7 of the retrace).

Contract-level bootstrap intervals (resampling contracts within the pooled scored set, thresholds held fixed) are
reported for macro-F1 and per-class F1 under both operating points, and the paired difference source minus wild.

Usage::

    python -m vsagnn.scripts.audit_operating_points --predictions <run>/cross_forge_predictions.jsonl \
        --manifest data/raw/forge/manifest.jsonl --thresholds <run>/thresholds.json --group-key report \
        --output <run>/forge_operating_points.json [--min-positives 10] [--resamples 2000]
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from ..data.types import VULNERABILITY_TYPES

GRID = [round(0.05 * i, 2) for i in range(1, 20)]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _f1(y, pred):
    tp = int(((y == 1) & (pred == 1)).sum()); fp = int(((y == 0) & (pred == 1)).sum()); fn = int(((y == 1) & (pred == 0)).sum())
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def _best_threshold(y, s):
    best, best_t = -1.0, 0.5
    for t in GRID:
        f = _f1(y, (s >= t).astype(int))
        if f > best:
            best, best_t = f, t
    return best_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--manifest", required=True, help="the set's manifest.jsonl (for the grouping key per contract)")
    ap.add_argument("--thresholds", required=True, help="the run's wild-validation thresholds.json")
    ap.add_argument("--group-key", default="report", help="manifest field that identifies a project (report for FORGE, project for DAppSCAN)")
    ap.add_argument("--method", default="model")
    ap.add_argument("--output", required=True)
    ap.add_argument("--min-positives", type=int, default=10, help="classes with fewer positives in the scored set are reported but excluded from macro-F1")
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rows = [json.loads(l) for l in open(a.predictions, encoding="utf-8") if l.strip()]
    group_of = {}
    for line in open(a.manifest, encoding="utf-8"):
        r = json.loads(line); group_of[r["contract_id"]] = str(r.get(a.group_key) or r["contract_id"])
    thr_wild = json.load(open(a.thresholds))
    thr_wild = thr_wild.get("thresholds", thr_wild)
    V = VULNERABILITY_TYPES
    y = np.array([[r["y"][v] for v in V] for r in rows], dtype=int)
    m = np.array([[r["mask"][v] for v in V] for r in rows], dtype=bool)
    s = _sigmoid(np.array([[r[a.method][v] for v in V] for r in rows], dtype=float))
    groups = np.array([group_of.get(r["contract_id"], r["contract_id"]) for r in rows])
    uniq = sorted(set(groups)); rng = random.Random(a.seed); rng.shuffle(uniq)
    fold_of = {g: i % 2 for i, g in enumerate(uniq)}
    fold = np.array([fold_of[g] for g in groups])

    # per-class source thresholds, tuned on the other fold
    thr_source = {0: {}, 1: {}}
    for ci, v in enumerate(V):
        for f in (0, 1):
            keep = (fold != f) & m[:, ci]
            yy, ss = y[keep, ci], s[keep, ci]
            thr_source[f][v] = _best_threshold(yy, ss) if yy.sum() > 0 and (yy == 0).sum() > 0 else float(thr_wild[v])
    pred_wild = np.zeros_like(y); pred_source = np.zeros_like(y)
    for ci, v in enumerate(V):
        pred_wild[:, ci] = (s[:, ci] >= float(thr_wild[v])).astype(int)
        for f in (0, 1):
            sel = fold == f
            pred_source[sel, ci] = (s[sel, ci] >= thr_source[f][v]).astype(int)

    def evaluate(idx):
        out = {"wild": {}, "source": {}, "auroc": {}, "auprc": {}, "positives": {}, "n": {}}
        for ci, v in enumerate(V):
            keep = m[idx, ci]; yy = y[idx, ci][keep]
            out["positives"][v] = int(yy.sum()); out["n"][v] = int(yy.size)
            if yy.size == 0 or yy.sum() == 0:
                continue
            out["wild"][v] = _f1(yy, pred_wild[idx, ci][keep]); out["source"][v] = _f1(yy, pred_source[idx, ci][keep])
            if (yy == 0).sum() > 0:
                out["auroc"][v] = float(roc_auc_score(yy, s[idx, ci][keep])); out["auprc"][v] = float(average_precision_score(yy, s[idx, ci][keep]))
        scored = [v for v in V if out["positives"].get(v, 0) >= a.min_positives and v in out["wild"]]
        out["classes_in_macro"] = scored
        out["macro_wild"] = float(np.mean([out["wild"][v] for v in scored])) if scored else None
        out["macro_source"] = float(np.mean([out["source"][v] for v in scored])) if scored else None
        out["macro_auroc"] = float(np.mean([out["auroc"][v] for v in scored if v in out["auroc"]])) if scored else None
        return out

    n = len(rows); all_idx = np.arange(n)
    point = evaluate(all_idx)
    rs = np.random.RandomState(a.seed)
    mw, ms, md = [], [], []; pcw = {v: [] for v in V}; pcs = {v: [] for v in V}
    for _ in range(a.resamples):
        idx = rs.randint(0, n, n); e = evaluate(idx)
        if e["macro_wild"] is not None:
            mw.append(e["macro_wild"]); ms.append(e["macro_source"]); md.append(e["macro_source"] - e["macro_wild"])
        for v in V:
            if v in e["wild"]:
                pcw[v].append(e["wild"][v]); pcs[v].append(e["source"][v])
    ci = lambda xs: [float(np.percentile(xs, 2.5)), float(np.percentile(xs, 97.5))] if xs else None
    result = {
        "predictions": a.predictions, "manifest": a.manifest, "group_key": a.group_key, "n_contracts": n, "n_groups": len(uniq),
        "fold_sizes": [int((fold == 0).sum()), int((fold == 1).sum())], "min_positives": a.min_positives, "resamples": a.resamples,
        "thresholds_wild": {v: float(thr_wild[v]) for v in V}, "thresholds_source_by_fold": {str(f): thr_source[f] for f in (0, 1)},
        "point": point,
        "macro_f1": {"wild": point["macro_wild"], "wild_ci95": ci(mw), "source": point["macro_source"], "source_ci95": ci(ms),
                     "source_minus_wild": (point["macro_source"] - point["macro_wild"]) if point["macro_wild"] is not None else None,
                     "source_minus_wild_ci95": ci(md), "auroc_mean": point["macro_auroc"]},
        "per_class": {v: {"positives": point["positives"].get(v, 0), "n": point["n"].get(v, 0),
                          "f1_wild": point["wild"].get(v), "f1_wild_ci95": ci(pcw[v]), "f1_source": point["source"].get(v), "f1_source_ci95": ci(pcs[v]),
                          "auroc": point["auroc"].get(v), "auprc": point["auprc"].get(v)} for v in V},
    }
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    Path(a.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"{n:,} contracts in {len(uniq):,} groups; classes in macro: {point['classes_in_macro']}")
    print(f"macro-F1 wild thresholds {point['macro_wild']}; source thresholds (two-fold) {point['macro_source']}; mean AUROC {point['macro_auroc']}")
    for v in V:
        p = result["per_class"][v]
        print(f"  {v:18s} pos {p['positives']:5d}  F1 wild {p['f1_wild'] if p['f1_wild'] is None else round(p['f1_wild'],3)}  F1 source {p['f1_source'] if p['f1_source'] is None else round(p['f1_source'],3)}  AUROC {p['auroc'] if p['auroc'] is None else round(p['auroc'],3)}")


if __name__ == "__main__":
    main()
