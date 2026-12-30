"""Contract-level bootstrap confidence intervals from a ``*_predictions.jsonl`` file.

Usage::

    vsagnn-bootstrap --predictions artifacts/runs/<run>/eval_wild_in_domain_predictions.jsonl \
                     --report artifacts/runs/<run>/eval_wild_in_domain.json \
                     --output artifacts/runs/<run>/bootstrap_ci.json

For every method in the predictions file (``model`` and each baseline) the script computes the
point estimate of macro-F1 (over the classes with positive support), per-class F1 and per-class
AUROC, then resamples contracts with replacement ``--resamples`` times and reports percentile
95% confidence intervals.  Because every method is scored on the same resample, paired differences
(model minus baseline) and a one-sided bootstrap p-value (share of resamples in which the
difference is <= 0) are also reported.  Decision thresholds come from the evaluation report
(validation-tuned for the model, 0.5 on the sigmoid for the baselines), exactly as in the report.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from ..data.types import VULNERABILITY_TYPES


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _f1(y: np.ndarray, pred: np.ndarray) -> float:
    tp = int(((y == 1) & (pred == 1)).sum())
    fp = int(((y == 0) & (pred == 1)).sum())
    fn = int(((y == 1) & (pred == 0)).sum())
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def _auroc(y: np.ndarray, score: np.ndarray) -> float | None:
    if y.min() == y.max():
        return None
    return float(roc_auc_score(y, score))


def _load(path: Path):
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    methods = [k for k in rows[0].keys() if k not in ("contract_id", "y", "mask")]
    n = len(rows)
    y = np.array([[r["y"][v] for v in VULNERABILITY_TYPES] for r in rows], dtype=int)
    m = np.array([[r["mask"][v] for v in VULNERABILITY_TYPES] for r in rows], dtype=bool)
    scores = {k: _sigmoid(np.array([[r[k][v] for v in VULNERABILITY_TYPES] for r in rows], dtype=float)) for k in methods}
    return rows, methods, n, y, m, scores


def _evaluate(idx: np.ndarray, y, m, scores, thresholds, classes, methods):
    out = {}
    for k in methods:
        f1s = {}
        aucs = {}
        for ci, v in enumerate(classes):
            keep = m[idx, ci]
            yy = y[idx, ci][keep]
            ss = scores[k][idx, ci][keep]
            if yy.size == 0 or yy.sum() == 0:
                continue
            f1s[v] = _f1(yy, (ss >= thresholds[k][v]).astype(int))
            aucs[v] = _auroc(yy, ss)
        out[k] = {"macro_f1": float(np.mean(list(f1s.values()))) if f1s else 0.0, "f1": f1s, "auroc": aucs}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--report", required=True, help="evaluation JSON that produced the predictions (for thresholds)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows, methods, n, y, m, scores = _load(Path(args.predictions))
    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    model_thr = {v: float(report["thresholds"].get(v, 0.5)) for v in VULNERABILITY_TYPES}
    thresholds = {k: ({v: 0.5 for v in VULNERABILITY_TYPES} if k != "model" else model_thr) for k in methods}
    classes = list(VULNERABILITY_TYPES)
    # classes scored in the report: positive support in the full (masked) set
    supported = [v for ci, v in enumerate(classes) if (y[:, ci][m[:, ci]] == 1).sum() > 0]
    class_idx = [classes.index(v) for v in supported]
    y_s, m_s = y[:, class_idx], m[:, class_idx]
    scores_s = {k: s[:, class_idx] for k, s in scores.items()}

    full = _evaluate(np.arange(n), y_s, m_s, scores_s, thresholds, supported, methods)
    rng = np.random.default_rng(args.seed)
    B = args.resamples
    macro = {k: np.empty(B) for k in methods}
    per_f1 = {k: {v: [] for v in supported} for k in methods}
    per_auc = {k: {v: [] for v in supported} for k in methods}
    for b in range(B):
        idx = rng.integers(0, n, n)
        res = _evaluate(idx, y_s, m_s, scores_s, thresholds, supported, methods)
        for k in methods:
            macro[k][b] = res[k]["macro_f1"]
            for v in supported:
                if v in res[k]["f1"]:
                    per_f1[k][v].append(res[k]["f1"][v])
                    if res[k]["auroc"][v] is not None:
                        per_auc[k][v].append(res[k]["auroc"][v])

    def ci(a):
        a = np.asarray(a, dtype=float)
        return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))] if a.size else None

    out = {
        "n_contracts": n,
        "resamples": B,
        "seed": args.seed,
        "classes_scored": supported,
        "thresholds": thresholds,
        "methods": {},
        "paired_vs_model": {},
    }
    for k in methods:
        out["methods"][k] = {
            "macro_f1": full[k]["macro_f1"],
            "macro_f1_ci95": ci(macro[k]),
            "macro_f1_bootstrap_sd": float(np.std(macro[k])),
            "per_class": {
                v: {
                    "f1": full[k]["f1"].get(v),
                    "f1_ci95": ci(per_f1[k][v]),
                    "auroc": full[k]["auroc"].get(v),
                    "auroc_ci95": ci(per_auc[k][v]),
                }
                for v in supported
            },
        }
    if "model" in methods:
        for k in methods:
            if k == "model":
                continue
            diff = macro["model"] - macro[k]
            out["paired_vs_model"][k] = {
                "delta_macro_f1": full["model"]["macro_f1"] - full[k]["macro_f1"],
                "delta_ci95": ci(diff),
                "p_one_sided": float((diff <= 0).mean()),
                "per_class_delta_f1": {
                    v: {
                        "delta": (full["model"]["f1"].get(v, 0.0) - full[k]["f1"].get(v, 0.0)),
                        "delta_ci95": ci(np.asarray(per_f1["model"][v]) - np.asarray(per_f1[k][v]))
                        if len(per_f1["model"][v]) == len(per_f1[k][v]) else None,
                    }
                    for v in supported
                },
            }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"n={n} B={B}")
    for k in methods:
        r = out["methods"][k]
        print(f"{k:22s} macro-F1 {r['macro_f1']:.3f}  95% CI {r['macro_f1_ci95'][0]:.3f} to {r['macro_f1_ci95'][1]:.3f}")
    for k, r in out["paired_vs_model"].items():
        print(f"model - {k:14s} delta {r['delta_macro_f1']:+.3f}  CI {r['delta_ci95'][0]:+.3f} to {r['delta_ci95'][1]:+.3f}  p={r['p_one_sided']:.4f}")


if __name__ == "__main__":
    main()
