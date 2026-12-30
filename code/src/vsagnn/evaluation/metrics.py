from __future__ import annotations

from typing import Dict, Mapping, Optional, Set

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

_LOW_SUPPORT_THRESHOLD = 5


def _rates(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[int, int, int, int, float, float]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    fnr = fn / (fn + tp) if (fn + tp) else 0.0
    return tp, tn, fp, fn, fpr, fnr


def _threshold_for(vuln: str, threshold: float | Mapping[str, float]) -> float:
    if isinstance(threshold, Mapping):
        return float(threshold.get(vuln, 0.5))
    return float(threshold)


def compute_metrics(
    predictions: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
    threshold: float | Mapping[str, float] = 0.5,
    excluded_classes: Optional[Set[str]] = None,
) -> Dict[str, object]:
    """Compute per-class and aggregate evaluation metrics.

    Parameters
    ----------
    predictions:
        Mapping from vulnerability class name to raw logit tensors (before
        sigmoid).
    targets:
        Mapping from vulnerability class name to binary label tensors.
    threshold:
        Decision threshold applied after sigmoid, either a scalar or a
        per-class mapping.
    excluded_classes:
        Optional set of class names to exclude from the macro F1 average.
        Per-class statistics are still computed and reported for excluded
        classes, but they do not contribute to ``macro_f1``.  Typically
        populated from the ``support_flags`` field of ``split_manifest.json``
        by passing the classes whose ``status`` is ``"excluded_zero_support"``.
    """
    _excluded: Set[str] = excluded_classes or set()

    metrics: Dict[str, object] = {}
    per_class: Dict[str, dict[str, object]] = {}
    f1s: list[float] = []
    supported_f1s: list[float] = []
    included_f1s: list[float] = []
    weighted_num = 0.0
    weighted_den = 0
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    warnings: list[str] = []

    for vt, prob in predictions.items():
        y_prob = torch.sigmoid(prob).detach().cpu().numpy().reshape(-1)
        y_true = targets[vt].detach().cpu().numpy().astype(int).reshape(-1)
        if y_true.size == 0:
            # Every sample of this class is masked (label unknown): no scoring possible.
            y_true = np.zeros(0, dtype=int)
            y_prob = np.zeros(0, dtype=float)
        y_pred = (y_prob >= _threshold_for(vt, threshold)).astype(int)
        positive_support = int(np.sum(y_true == 1))
        negative_support = int(np.sum(y_true == 0))
        predicted_positive = int(np.sum(y_pred == 1))
        tp, tn, fp, fn, fpr, fnr = _rates(y_true, y_pred)
        if y_true.size == 0:
            precision = recall = 0.0
        else:
            precision = float(precision_score(y_true, y_pred, zero_division=0))
            recall = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = 0.0 if y_true.size == 0 else float(f1_score(y_true, y_pred, zero_division=0))
        auroc = None
        auprc = None
        if positive_support and negative_support:
            auroc = float(roc_auc_score(y_true, y_prob))
            auprc = float(average_precision_score(y_true, y_prob))
        else:
            warnings.append(
                f"{vt}: AUROC/AUPRC undefined because positive_support={positive_support} "
                f"and negative_support={negative_support}"
            )

        is_excluded = vt in _excluded
        row = {
            "positive_support": positive_support,
            "negative_support": negative_support,
            "predicted_positive": predicted_positive,
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "FPR": float(fpr),
            "FNR": float(fnr),
            "AUROC": auroc,
            "AUPRC": auprc,
            "threshold": _threshold_for(vt, threshold),
            "excluded_from_macro_f1": is_excluded,
        }
        per_class[vt] = row

        metrics[f"{vt}_positive_support"] = positive_support
        metrics[f"{vt}_negative_support"] = negative_support
        metrics[f"{vt}_predicted_positive"] = predicted_positive
        metrics[f"{vt}_TP"] = tp
        metrics[f"{vt}_TN"] = tn
        metrics[f"{vt}_FP"] = fp
        metrics[f"{vt}_FN"] = fn
        metrics[f"{vt}_precision"] = precision
        metrics[f"{vt}_recall"] = recall
        metrics[f"{vt}_f1"] = f1
        metrics[f"{vt}_fpr"] = float(fpr)
        metrics[f"{vt}_fnr"] = float(fnr)
        metrics[f"{vt}_auroc"] = auroc
        metrics[f"{vt}_auprc"] = auprc
        metrics[f"{vt}_accuracy"] = float((tp + tn) / max(len(y_true), 1))

        f1s.append(f1)
        if positive_support:
            supported_f1s.append(f1)
        if not is_excluded:
            included_f1s.append(f1)
        weighted_num += f1 * len(y_true)
        weighted_den += len(y_true)
        all_true.append(y_true)
        all_pred.append(y_pred)

    metrics["per_class"] = per_class
    metrics["warnings"] = warnings
    metrics["excluded_classes"] = sorted(_excluded)
    metrics["macro_f1_all_classes"] = float(np.mean(f1s)) if f1s else 0.0
    metrics["macro_f1_positive_support_only"] = float(np.mean(supported_f1s)) if supported_f1s else 0.0
    metrics["macro_f1_included_classes"] = float(np.mean(included_f1s)) if included_f1s else 0.0
    metrics["weighted_f1"] = float(weighted_num / weighted_den) if weighted_den else 0.0
    if all_true:
        metrics["micro_f1"] = float(f1_score(np.concatenate(all_true), np.concatenate(all_pred), zero_division=0))
    else:
        metrics["micro_f1"] = 0.0
    # macro_f1 is the primary headline metric: averages only over classes that
    # have test support (i.e., not excluded_zero_support).  When no classes are
    # explicitly excluded this equals macro_f1_all_classes.
    metrics["macro_f1"] = metrics["macro_f1_included_classes"]
    return metrics


def format_evaluation_summary(metrics: Dict[str, object]) -> str:
    """Return a human-readable per-class evaluation table as a string.

    Columns: class | precision | recall | F1 | AUROC | support
    Macro F1 reported only over classes that have at least one positive test
    example (``positive_support > 0``).  Classes with fewer than
    ``_LOW_SUPPORT_THRESHOLD`` positives are flagged with ``[!]``.
    """
    per_class: Dict[str, dict] = metrics.get("per_class", {})  # type: ignore[assignment]
    if not per_class:
        return "(no per-class metrics available)"

    col_widths = {
        "class": max(len("class"), max(len(k) for k in per_class)),
        "precision": len("precision"),
        "recall": len("recall"),
        "f1": len("F1"),
        "auroc": len("AUROC"),
        "support": len("support"),
    }

    def _fmt_float(value: object) -> str:
        if value is None:
            return "  n/a  "
        return f"{float(value):.4f}"  # type: ignore[arg-type]

    header = (
        f"{'class':<{col_widths['class']}}  "
        f"{'precision':>{col_widths['precision']}}  "
        f"{'recall':>{col_widths['recall']}}  "
        f"{'F1':>{col_widths['f1']}}  "
        f"{'AUROC':>{col_widths['auroc']}}  "
        f"{'support':>{col_widths['support']}}"
    )
    separator = "-" * len(header)

    rows: list[str] = [header, separator]
    supported_f1s: list[float] = []

    for vuln, row in per_class.items():
        support: int = int(row.get("positive_support", 0))
        low_flag = " [!]" if 0 < support < _LOW_SUPPORT_THRESHOLD else "    "
        label = f"{vuln}{low_flag}"
        line = (
            f"{label:<{col_widths['class'] + 4}}  "
            f"{_fmt_float(row.get('precision')):>{col_widths['precision']}}  "
            f"{_fmt_float(row.get('recall')):>{col_widths['recall']}}  "
            f"{_fmt_float(row.get('f1')):>{col_widths['f1']}}  "
            f"{_fmt_float(row.get('AUROC')):>{col_widths['auroc']}}  "
            f"{support:>{col_widths['support']}}"
        )
        rows.append(line)
        if support > 0 and not row.get("excluded_from_macro_f1", False):
            supported_f1s.append(float(row.get("f1", 0.0)))  # type: ignore[arg-type]

    rows.append(separator)
    macro_f1_supported = float(np.mean(supported_f1s)) if supported_f1s else float("nan")
    rows.append(f"macro F1 (supported classes only): {macro_f1_supported:.4f}")
    rows.append(f"macro F1 (all classes):            {float(metrics.get('macro_f1_all_classes', 0.0)):.4f}")  # type: ignore[arg-type]
    rows.append(f"weighted F1:                       {float(metrics.get('weighted_f1', 0.0)):.4f}")  # type: ignore[arg-type]
    rows.append(f"micro F1:                          {float(metrics.get('micro_f1', 0.0)):.4f}")  # type: ignore[arg-type]
    if 0 < len([r for _, r in per_class.items() if 0 < int(r.get("positive_support", 0)) < _LOW_SUPPORT_THRESHOLD]):
        rows.append(f"[!] = fewer than {_LOW_SUPPORT_THRESHOLD} positive test examples — metrics unreliable")

    return "\n".join(rows)


_AUROC_LEAKAGE_SUSPECT = 0.999


def annotate_auroc_leakage(
    metrics: Dict[str, object],
    near_duplicate_fraction: float,
    *,
    suspect_threshold: float = _AUROC_LEAKAGE_SUSPECT,
) -> Dict[str, object]:
    """Flag per-class AUROC values that are suspiciously perfect given leakage.

    A near-perfect AUROC is only trustworthy if the test set is disjoint from
    training. When ``near_duplicate_fraction`` is material, classes at
    AUROC>=suspect_threshold are annotated as leakage-suspect rather than taken
    at face value.
    """
    per_class = metrics.get("per_class", {}) if isinstance(metrics, dict) else {}
    suspects = []
    for vt, row in per_class.items():
        auroc = row.get("AUROC")
        if auroc is not None and auroc >= suspect_threshold:
            suspects.append(vt)
    return {
        "near_duplicate_fraction": round(float(near_duplicate_fraction), 4),
        "suspect_threshold": suspect_threshold,
        "auroc_leakage_suspect_classes": sorted(suspects),
        "caveat": (
            f"AUROC>={suspect_threshold} on {len(suspects)} class(es) coincides with a "
            f"{near_duplicate_fraction:.0%} near-duplicate rate between test and train; "
            "these AUROC values are leakage-driven and not indicative of generalisation."
            if suspects and near_duplicate_fraction > 0
            else "No leakage-suspect AUROC classes detected under the current split."
        ),
    }


def build_leakage_comparison(
    leaky_metrics: Dict[str, object],
    strict_metrics: Dict[str, object],
) -> Dict[str, object]:
    """Per-class F1/AUROC comparison between the leaky and strict splits."""
    leaky_pc = leaky_metrics.get("per_class", {})
    strict_pc = strict_metrics.get("per_class", {})
    rows = []
    for vt in sorted(set(leaky_pc) | set(strict_pc)):
        lr = leaky_pc.get(vt, {})
        sr = strict_pc.get(vt, {})

        def _delta(a, b):
            return None if a is None or b is None else round(b - a, 4)

        rows.append(
            {
                "class": vt,
                "leaky_auroc": lr.get("AUROC"),
                "strict_auroc": sr.get("AUROC"),
                "auroc_delta": _delta(lr.get("AUROC"), sr.get("AUROC")),
                "leaky_f1": round(lr.get("f1", 0.0), 4),
                "strict_f1": round(sr.get("f1", 0.0), 4),
                "f1_delta": round(sr.get("f1", 0.0) - lr.get("f1", 0.0), 4),
                "strict_positive_support": sr.get("positive_support"),
                "strict_negative_support": sr.get("negative_support"),
            }
        )
    return {
        "per_class": rows,
        "macro_f1_leaky": round(float(leaky_metrics.get("macro_f1", 0.0)), 4),
        "macro_f1_strict": round(float(strict_metrics.get("macro_f1", 0.0)), 4),
        "macro_f1_delta": round(
            float(strict_metrics.get("macro_f1", 0.0)) - float(leaky_metrics.get("macro_f1", 0.0)), 4
        ),
    }


def tune_thresholds(
    predictions: Dict[str, torch.Tensor],
    targets: Dict[str, torch.Tensor],
    grid: list[float] | None = None,
) -> dict[str, float]:
    thresholds: dict[str, float] = {}
    values = grid or [round(v, 2) for v in np.linspace(0.05, 0.95, 19)]
    for vt, prob in predictions.items():
        y_prob = torch.sigmoid(prob).detach().cpu().numpy().reshape(-1)
        y_true = targets[vt].detach().cpu().numpy().astype(int).reshape(-1)
        best_threshold = 0.5
        best_f1 = -1.0
        if y_true.size == 0:  # class fully masked in this split: nothing to tune
            thresholds[vt] = best_threshold
            continue
        for candidate in values:
            score = f1_score(y_true, (y_prob >= candidate).astype(int), zero_division=0)
            if score > best_f1:
                best_f1 = float(score)
                best_threshold = float(candidate)
        thresholds[vt] = best_threshold
    return thresholds
