"""Compare several models on the contracts that are held out from ALL of them.

Each model is given by its prediction dump (test split) and its own tuned thresholds. A
contract enters the comparison only if it is in every model's test dump, which guarantees it
was in none of their training splits (a model's own test contracts are never in its training
split; contracts a model never saw at all, such as DIVE contracts for the wild-only reference,
are eligible through the reference's DIVE dump). Contracts are grouped by source and compiler
generation using the corpus manifest, and every group reports per-class F1 and AUROC,
macro-F1 over classes with at least --min-positives positives, and a paired contract-level
bootstrap of each model against the first (the reference).

Usage:
    vsagnn-fair-compare --manifest data/raw/wild_dive/manifest.jsonl \
        --model reference=<ref_run>/eval_in_domain_predictions.jsonl:<ref_run>/thresholds.json \
        --model reference=<ref_on_wild_dive>/eval_in_domain_predictions.jsonl:<ref_run>/thresholds.json \
        --model full42=<run>/eval_in_domain_predictions.jsonl:<run>/thresholds.json \
        --output fair_compare.json
A model name may be given more than once (several dumps of the same model are concatenated,
first occurrence of a contract wins).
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", action="append", required=True, help="name=predictions.jsonl:thresholds.json (repeatable; first name is the reference)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--min-positives", type=int, default=10)
    ap.add_argument("--exclude", action="append", default=["bad_randomness"])
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    meta = {}
    with Path(a.manifest).open(encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            meta[r["contract_id"]] = (r.get("source") or ("dive" if r["contract_id"].startswith("dive_") else "wild"), r.get("pragma_generation") or "")
    models: dict[str, dict] = {}
    order: list[str] = []
    thresholds: dict[str, dict] = {}
    for spec in a.model:
        name, rest = spec.split("=", 1)
        pred_path, thr_path = rest.rsplit(":", 1)
        thr = json.loads(Path(thr_path).read_text()); thr = thr.get("thresholds", thr)
        if name not in models:
            models[name] = {}; order.append(name); thresholds[name] = {v: float(thr.get(v, 0.5)) for v in VULNERABILITY_TYPES}
        for line in Path(pred_path).open(encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            models[name].setdefault(r["contract_id"], r)
    common = set.intersection(*(set(m.keys()) for m in models.values()))
    ids = sorted(common)
    ref = order[0]
    classes = [v for v in VULNERABILITY_TYPES if v not in set(a.exclude)]
    y = np.array([[models[ref][c]["y"][v] for v in classes] for c in ids], dtype=int)
    m = np.array([[models[ref][c]["mask"][v] for v in classes] for c in ids], dtype=bool)
    # labels must agree across dumps for the same contract; masks come from the reference dump
    for name in order[1:]:
        dis = sum(1 for i, c in enumerate(ids) if any(models[name][c]["y"][v] != models[ref][c]["y"][v] for v in classes))
        if dis:
            print(f"warning: {dis} contracts have different labels in {name} than in {ref} (reference labels used)")
    scores = {name: _sigmoid(np.array([[models[name][c]["model"][v] for v in classes] for c in ids], dtype=float)) for name in order}
    preds = {name: (scores[name] >= np.array([thresholds[name][v] for v in classes])).astype(int) for name in order}
    groups = {"all": list(range(len(ids)))}
    for i, c in enumerate(ids):
        src, gen = meta.get(c, ("wild", ""))
        groups.setdefault(src, []).append(i)
        if src == "dive":
            if gen in ("0.4", "0.5"):
                groups.setdefault("dive_solc_0.4_0.5", []).append(i)
            elif gen in ("0.6", "0.7", "0.8"):
                groups.setdefault("dive_solc_0.6_to_0.8", []).append(i)
    rng = np.random.default_rng(a.seed)
    out = {"n_common": len(ids), "models": order, "reference": ref, "excluded": sorted(set(a.exclude)), "min_positives": a.min_positives, "groups": {}}

    def macro(idx, name, cls_idx):
        fs = []
        for ci in cls_idx:
            keep = m[idx, ci]; yy = y[idx, ci][keep]
            if yy.size == 0 or yy.sum() == 0:
                continue
            fs.append(_f1(yy, preds[name][idx, ci][keep]))
        return float(np.mean(fs)) if fs else float("nan")

    for g, idx in groups.items():
        idx = np.array(idx)
        pos = {v: int(y[idx, ci][m[idx, ci]].sum()) for ci, v in enumerate(classes)}
        cls_idx = [ci for ci, v in enumerate(classes) if pos[v] >= a.min_positives]
        entry = {"n": int(len(idx)), "positives": pos, "classes_averaged": [classes[ci] for ci in cls_idx], "models": {}}
        boots = {name: np.empty(a.resamples) for name in order}
        for b in range(a.resamples):
            bi = rng.choice(idx, len(idx), replace=True)
            for name in order:
                boots[name][b] = macro(bi, name, cls_idx)
        for name in order:
            point = macro(idx, name, cls_idx)
            per = {}
            for ci in cls_idx:
                v = classes[ci]; keep = m[idx, ci]; yy = y[idx, ci][keep]; ss = scores[name][idx, ci][keep]
                per[v] = {"f1": _f1(yy, preds[name][idx, ci][keep]), "auroc": float(roc_auc_score(yy, ss)) if yy.min() != yy.max() else None,
                          "precision": float(((preds[name][idx, ci][keep] == 1) & (yy == 1)).sum() / max(1, (preds[name][idx, ci][keep] == 1).sum())),
                          "recall": float(((preds[name][idx, ci][keep] == 1) & (yy == 1)).sum() / max(1, yy.sum()))}
            e = {"macro_f1": point, "macro_f1_ci95": [float(np.nanpercentile(boots[name], 2.5)), float(np.nanpercentile(boots[name], 97.5))], "per_class": per}
            if name != ref:
                d = boots[name] - boots[ref]
                e["minus_reference"] = {"delta": point - macro(idx, ref, cls_idx), "delta_ci95": [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))], "p_one_sided": float(np.mean(d <= 0))}
            entry["models"][name] = e
        out["groups"][g] = entry
        print(f"{g}: n={len(idx)} classes={entry['classes_averaged']}")
        for name in order:
            e = entry["models"][name]
            extra = f"  vs {ref} {e['minus_reference']['delta']:+.3f} [{e['minus_reference']['delta_ci95'][0]:+.3f}, {e['minus_reference']['delta_ci95'][1]:+.3f}] p={e['minus_reference']['p_one_sided']:.3f}" if name != ref else ""
            print(f"   {name:14s} macro-F1 {e['macro_f1']:.3f} [{e['macro_f1_ci95'][0]:.3f}, {e['macro_f1_ci95'][1]:.3f}]{extra}")
    Path(a.output).write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
