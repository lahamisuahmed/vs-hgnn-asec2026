"""Post-hoc calibration and distribution-aware decision thresholds (optimisation item 1).

Chapter Four found that the model *ranks* contracts well on external sets (AUROC 0.8 to 0.9
for reentrancy, timestamp dependence and denial of service on SmartBugs-Curated and DIVE) but
that the per-class thresholds tuned on the wild validation split are the wrong operating point
there, so F1 collapses. This script needs no retraining. It fits, on the validation split, a
temperature per class (Guo et al., 2017) and then compares decision rules on every target set:

    tuned              the current rule: threshold tuned for F1 on the wild validation split
    cal_half           calibrated probability >= 0.5 (Bayes rule for accuracy)
    cal_expected_f1    threshold that maximises the *expected* F1 under the calibrated
                       probabilities of the target set itself, with no target labels: with
                       p_i the calibrated probability of contract i and t a candidate threshold,
                       E[TP] = sum_{p_i>=t} p_i, E[FP] = sum_{p_i>=t} (1-p_i), E[FN] = sum_{p_i<t} p_i
    cal_prior_matched  threshold at which the predicted positive rate equals the estimated
                       target prevalence (mean calibrated probability); label-free
    em_expected_f1     Saerens et al. (2002) EM prior-shift correction of the calibrated
                       probabilities towards the target's estimated class prior, then the
                       expected-F1 threshold; label-free
    cv_target          a *small labelled calibration set* from the target: the per-class
                       threshold is chosen for F1 on K-1 folds of the target and applied to the
                       held-out fold (K = --folds, default 5), so every contract is scored with a
                       threshold chosen without its own label; this is what a practitioner who
                       labels a few dozen contracts of the deployment population can attain
    oracle             best F1 over thresholds using the target labels (upper bound; reported
                       for context only, never as a result)

Each rule is scored per class (F1, precision, recall) and as macro-F1 over the classes the
report scores, with a contract-level percentile bootstrap (paired against ``tuned``).

Usage:
    vsagnn-calibrate --val-predictions <run>/eval_in_domain_val_predictions.jsonl \
        --thresholds <run>/thresholds.json \
        --target wild_test=<run>/eval_in_domain_predictions.jsonl \
        --target curated=<run>/cross_smartbugs_curated_predictions.jsonl \
        --target dive=<run>/cross_wild_to_dive_predictions.jsonl \
        --exclude bad_randomness --output <run>/calibration.json
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from ..data.types import VULNERABILITY_TYPES

RULES = ("tuned", "cal_half", "cal_expected_f1", "cal_prior_matched", "em_expected_f1", "cv_target", "oracle")
LABEL_FREE = ("tuned", "cal_half", "cal_expected_f1", "cal_prior_matched", "em_expected_f1")


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _load(path: Path, method: str = "model"):
    rows = [json.loads(l) for l in Path(path).open(encoding="utf-8") if l.strip()]
    out = {}
    for vt in VULNERABILITY_TYPES:
        keep = np.array([int(r["mask"].get(vt, 1)) > 0 for r in rows])
        logit = np.array([float(r[method][vt]) for r in rows])
        y = np.array([int(r["y"].get(vt, 0)) for r in rows])
        out[vt] = {"logit": logit, "y": y, "mask": keep, "ids": [r["contract_id"] for r in rows]}
    return out


def fit_temperature(logit: np.ndarray, y: np.ndarray) -> float:
    """Single scalar T minimising the NLL of sigmoid(logit / T) on the validation split
    (golden-section search over log T in [-3, 3])."""
    if len(y) == 0 or y.min() == y.max():
        return 1.0

    def nll(log_t):
        p = np.clip(_sigmoid(logit / math.exp(log_t)), 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    lo, hi = -3.0, 3.0
    gr = (math.sqrt(5) - 1) / 2
    c, d = hi - gr * (hi - lo), lo + gr * (hi - lo)
    for _ in range(80):
        if nll(c) < nll(d):
            hi = d
        else:
            lo = c
        c, d = hi - gr * (hi - lo), lo + gr * (hi - lo)
    return float(math.exp((lo + hi) / 2))


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    """Expected calibration error with equal-width probability bins."""
    if len(y) == 0:
        return float("nan")
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for i in range(bins):
        sel = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if sel.any():
            total += sel.mean() * abs(p[sel].mean() - y[sel].mean())
    return float(total)


def expected_f1_threshold(p: np.ndarray) -> float:
    """Label-free threshold maximising expected F1 under calibrated probabilities."""
    if len(p) == 0:
        return 0.5
    order = np.argsort(-p)
    ps = p[order]
    cum_tp = np.cumsum(ps)                       # E[TP] when predicting the top k positive
    cum_fp = np.cumsum(1 - ps)                   # E[FP]
    total_pos = ps.sum()                         # E[TP + FN]
    ef1 = 2 * cum_tp / (cum_tp + cum_fp + total_pos)
    k = int(np.argmax(ef1))
    # threshold half-way between the k-th and (k+1)-th score
    if k + 1 < len(ps):
        return float((ps[k] + ps[k + 1]) / 2)
    return float(ps[k] - 1e-6)


def prior_matched_threshold(p: np.ndarray) -> float:
    """Threshold so that the predicted positive rate equals the mean calibrated probability."""
    if len(p) == 0:
        return 0.5
    rate = float(np.clip(p.mean(), 0, 1))
    k = int(round(rate * len(p)))
    if k <= 0:
        return 1.0
    ps = np.sort(p)[::-1]
    return float(ps[k - 1]) if k < len(ps) else float(ps[-1] - 1e-6)


def em_prior_shift(p: np.ndarray, source_prior: float, iters: int = 50) -> tuple[np.ndarray, float]:
    """Saerens, Latinne and Decaestecker (2002): re-estimate the target prior and adjust the
    posteriors, assuming p(x | y) is shared and only p(y) shifted."""
    if len(p) == 0:
        return p, source_prior
    s = float(np.clip(source_prior, 1e-6, 1 - 1e-6))
    t = s
    q = p
    for _ in range(iters):
        w1, w0 = t / s, (1 - t) / (1 - s)
        q = (w1 * p) / (w1 * p + w0 * (1 - p))
        t_new = float(np.clip(q.mean(), 1e-6, 1 - 1e-6))
        if abs(t_new - t) < 1e-8:
            t = t_new
            break
        t = t_new
    return q, t


def _prf(y: np.ndarray, pred: np.ndarray):
    tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn, "predicted_positive": int(pred.sum()), "positives": int(y.sum())}


def best_f1_threshold(p: np.ndarray, y: np.ndarray) -> float:
    if len(y) == 0 or y.sum() == 0:
        return 0.5
    best_t, best = 0.5, -1.0
    for t in np.unique(np.round(p, 4)):
        f = _prf(y, (p >= t).astype(int))["f1"]
        if f > best:
            best, best_t = f, float(t)
    return best_t


def cv_target_predictions(p: np.ndarray, y: np.ndarray, keep: np.ndarray, folds: int, rng) -> tuple[np.ndarray, list[float]]:
    """Cross-validated target thresholds: predictions for every contract from a threshold chosen
    on the other folds. Contracts outside ``keep`` (masked) get the median chosen threshold."""
    pred = np.zeros(len(p), dtype=int)
    idx = np.where(keep)[0]
    if len(idx) < folds or y[idx].sum() < 2:
        t = 0.5
        pred[:] = (p >= t).astype(int)
        return pred, [t]
    perm = rng.permutation(idx)
    fold_of = {int(c): i % folds for i, c in enumerate(perm)}
    chosen = []
    for k in range(folds):
        test = np.array([c for c in idx if fold_of[int(c)] == k])
        train = np.array([c for c in idx if fold_of[int(c)] != k])
        t = best_f1_threshold(p[train], y[train])
        chosen.append(t)
        pred[test] = (p[test] >= t).astype(int)
    rest = np.where(~keep)[0]
    pred[rest] = (p[rest] >= float(np.median(chosen))).astype(int)
    return pred, chosen


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val-predictions", required=True)
    ap.add_argument("--thresholds", required=True, help="thresholds.json of the run (tuned on validation)")
    ap.add_argument("--target", action="append", required=True, help="name=predictions.jsonl (repeatable)")
    ap.add_argument("--exclude", action="append", default=[], help="classes not scored in the macro average")
    ap.add_argument("--min-positives", type=int, default=5, help="classes with fewer target positives are reported but not averaged")
    ap.add_argument("--resamples", type=int, default=1000)
    ap.add_argument("--folds", type=int, default=5, help="folds for the cv_target rule")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()

    val = _load(Path(a.val_predictions))
    tuned = json.loads(Path(a.thresholds).read_text())["thresholds"]
    excluded = set(a.exclude)
    classes = [vt for vt in VULNERABILITY_TYPES if vt not in excluded]

    calib = {}
    for vt in classes:
        keep = val[vt]["mask"]
        lg, y = val[vt]["logit"][keep], val[vt]["y"][keep]
        T = fit_temperature(lg, y)
        calib[vt] = {"temperature": T, "val_positives": int(y.sum()), "val_n": int(len(y)),
                     "val_prior": float(y.mean()) if len(y) else None,
                     "ece_raw": ece(_sigmoid(lg), y), "ece_calibrated": ece(_sigmoid(lg / T), y),
                     "tuned_threshold": float(tuned[vt])}
    report = {"calibration": calib, "rules": list(RULES), "label_free_rules": list(LABEL_FREE), "excluded_classes": sorted(excluded), "targets": {}}

    rng = np.random.default_rng(a.seed)
    for spec in a.target:
        name, path = spec.split("=", 1)
        tgt = _load(Path(path))
        n_rows = len(tgt[classes[0]]["ids"])
        per_class = {}
        # per-contract binary predictions for each rule, to bootstrap macro-F1 at contract level
        preds_by_rule = {r: {} for r in RULES}
        for vt in classes:
            keep = tgt[vt]["mask"]
            lg, y = tgt[vt]["logit"], tgt[vt]["y"]
            T = calib[vt]["temperature"]
            p_raw = _sigmoid(lg)
            p_cal = _sigmoid(lg / T)
            p_em, t_prior = em_prior_shift(p_cal[keep], calib[vt]["val_prior"] or 0.5)
            p_em_full = p_cal.copy(); p_em_full[keep] = p_em
            thr = {
                "tuned": float(tuned[vt]),
                "cal_half": 0.5,
                "cal_expected_f1": expected_f1_threshold(p_cal[keep]),
                "cal_prior_matched": prior_matched_threshold(p_cal[keep]),
                "em_expected_f1": expected_f1_threshold(p_em),
                "oracle": best_f1_threshold(p_cal[keep], y[keep]),
            }
            cv_pred, cv_thr = cv_target_predictions(p_cal, y, keep, a.folds, rng)
            thr["cv_target"] = float(np.median(cv_thr))
            score_of = {"tuned": p_raw, "cal_half": p_cal, "cal_expected_f1": p_cal, "cal_prior_matched": p_cal, "em_expected_f1": p_em_full, "cv_target": p_cal, "oracle": p_cal}
            entry = {"positives": int(y[keep].sum()), "scored": int(keep.sum()), "true_prevalence": float(y[keep].mean()) if keep.any() else None,
                     "estimated_prevalence_calibrated": float(p_cal[keep].mean()) if keep.any() else None,
                     "estimated_prevalence_em": float(t_prior), "ece_raw": ece(p_raw[keep], y[keep]), "ece_calibrated": ece(p_cal[keep], y[keep]), "rules": {}}
            for r in RULES:
                pred = cv_pred if r == "cv_target" else (score_of[r] >= thr[r]).astype(int)
                preds_by_rule[r][vt] = (pred, y, keep)
                entry["rules"][r] = {"threshold": thr[r], **_prf(y[keep], pred[keep])}
                if r == "cv_target":
                    entry["rules"][r]["fold_thresholds"] = [float(t) for t in cv_thr]
            per_class[vt] = entry
        averaged = [vt for vt in classes if per_class[vt]["positives"] >= a.min_positives]

        def macro(rule, idx):
            fs = []
            for vt in averaged:
                pred, y, keep = preds_by_rule[rule][vt]
                sel = idx[keep[idx]]
                fs.append(_prf(y[sel], pred[sel])["f1"])
            return float(np.mean(fs)) if fs else float("nan")

        full = np.arange(n_rows)
        point = {r: macro(r, full) for r in RULES}
        boots = {r: [] for r in RULES}
        for _ in range(a.resamples):
            idx = rng.integers(0, n_rows, n_rows)
            for r in RULES:
                boots[r].append(macro(r, idx))
        summary = {}
        for r in RULES:
            b = np.array(boots[r])
            d = b - np.array(boots["tuned"])
            summary[r] = {"macro_f1": point[r], "ci95": [float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))],
                          "delta_vs_tuned": point[r] - point["tuned"],
                          "delta_ci95": [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))],
                          "p_one_sided_vs_tuned": float(np.mean(d <= 0)) if r != "tuned" else None}
        report["targets"][name] = {"n": n_rows, "classes_averaged": averaged, "macro": summary, "per_class": per_class}
        print(f"{name}: n={n_rows} classes averaged={averaged}")
        for r in RULES:
            s = summary[r]
            print(f"  {r:18s} macro-F1 {s['macro_f1']:.3f}  CI [{s['ci95'][0]:.3f}, {s['ci95'][1]:.3f}]  delta vs tuned {s['delta_vs_tuned']:+.3f} [{s['delta_ci95'][0]:+.3f}, {s['delta_ci95'][1]:+.3f}]")
    Path(a.output).write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("written", a.output)


if __name__ == "__main__":
    main()
