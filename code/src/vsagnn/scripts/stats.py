"""Statistical-significance harness for the VS-GNN class-attention ablation.

Defends the objection that the reported ablation gain in macro-F1 (baseline vs
the per-vulnerability *class-attention* variant) sits inside seed noise.

Design (paired, fixed-split):
- One fixed, logged data split (``--data-seed``). Ten logged training seeds
  (``--seeds``) vary only model initialisation and training stochasticity
  (shuffle order + augmentation noise). Baseline and variant therefore share the
  same split for a given seed, so their macro-F1 values are *paired* per seed,
  and the fixed test set makes the contract-level bootstrap and per-class
  McNemar tests well-defined.

Statistics:
- Wilcoxon signed-rank test on the paired per-seed macro-F1 differences.
- Contract-level paired bootstrap CI on the mean (over seeds) delta macro-F1,
  resampling test contracts with replacement.
- Per-class McNemar test (exact binomial for small discordant counts, else the
  continuity-corrected chi-square) with Holm-Bonferroni family-wise correction.

The decision rule (effect size + alpha) is PRE-COMMITTED in ``DECISION_RULE``
below and logged BEFORE any training run, so the verdict cannot be reverse-fit
to the observed numbers.
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import torch
from scipy import stats

from ..data.dataset import DatasetManager
from ..data.graph_builder import GraphBuilder
from ..data.types import VULNERABILITY_TYPES
from ..evaluation.metrics import compute_metrics, tune_thresholds
from ..training.trainer import Trainer
from ..utils.config import load_config
from ..utils.logging import setup_logger
from .evaluate import _collect_model_outputs
from .train import build_model, set_seed, _resolve_raw_path

# ---------------------------------------------------------------------------
# PRE-COMMITTED DECISION RULE.  Fixed before running; do not tune to results.
# ---------------------------------------------------------------------------
DECISION_RULE = {
    "primary_metric": "macro_f1 (unweighted mean per-class F1 over classes with "
    "test support; == metrics['macro_f1'])",
    "paired_unit": "training seed (same fixed data split shared by both variants)",
    "n_seeds": 10,
    "alpha": 0.05,
    "wilcoxon_alternative": "two-sided",
    "min_meaningful_effect_macro_f1": 0.01,
    "bootstrap_ci_level": 0.95,
    "verdict_rule": (
        "The reported gain is declared STATISTICALLY REAL iff ALL hold: "
        "(1) Wilcoxon signed-rank two-sided p < alpha; "
        "(2) the 95% contract-level bootstrap CI on the mean paired delta "
        "macro-F1 excludes 0 with lower bound > 0; "
        "(3) the median paired delta macro-F1 exceeds the minimum meaningful "
        "effect (0.01) in the improving direction. "
        "Otherwise the gain is NOT ESTABLISHED as significant. Per-class McNemar "
        "+ Holm results are reported as supporting evidence, not as gates on the "
        "headline verdict."
    ),
}


# ---------------------------------------------------------------------------
# Fast metric helpers (numpy, no sklearn per-call overhead for the bootstrap).
# ---------------------------------------------------------------------------
def _binary_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    denom = 2 * tp + fp + fn
    return (2.0 * tp / denom) if denom else 0.0


def _macro_f1_on_indices(
    idx: np.ndarray,
    y_true_by_class: Dict[str, np.ndarray],
    y_pred_by_class: Dict[str, np.ndarray],
    included: Sequence[str],
) -> float:
    if not included:
        return 0.0
    return float(
        np.mean([_binary_f1(y_true_by_class[v][idx], y_pred_by_class[v][idx]) for v in included])
    )


# ---------------------------------------------------------------------------
# Per-run training + prediction collection.
# ---------------------------------------------------------------------------
def _train_and_predict(
    *,
    variant: str,
    seed: int,
    cfg: dict,
    num_relations: int,
    train_ds,
    val_ds,
    test_ds,
    excluded: set[str],
    logger,
) -> dict:
    """Train one (variant, seed) and return test macro-F1 + per-contract preds."""
    set_seed(seed)
    sample = train_ds[0]
    model = build_model(variant, in_dim=sample.x.size(1), cfg=cfg, num_relations=num_relations)
    trainer = Trainer(model, train_ds, val_ds, cfg, device=cfg["device"])
    trainer.fit(cfg["training"]["epochs"])

    model.eval()
    val_preds, val_targets = _collect_model_outputs(model, val_ds, device=cfg["device"])
    thresholds = tune_thresholds(val_preds, val_targets)
    test_preds, test_targets = _collect_model_outputs(model, test_ds, device=cfg["device"])
    metrics = compute_metrics(test_preds, test_targets, threshold=thresholds, excluded_classes=excluded)

    y_true_by_class: Dict[str, np.ndarray] = {}
    y_pred_by_class: Dict[str, np.ndarray] = {}
    for v in VULNERABILITY_TYPES:
        prob = torch.sigmoid(test_preds[v]).detach().cpu().numpy().reshape(-1)
        thr = thresholds.get(v, 0.5) if isinstance(thresholds, dict) else 0.5
        y_pred_by_class[v] = (prob >= thr).astype(int)
        y_true_by_class[v] = test_targets[v].detach().cpu().numpy().astype(int).reshape(-1)

    logger.info("seed=%d variant=%s macro_f1=%.4f", seed, variant, float(metrics["macro_f1"]))
    return {
        "seed": seed,
        "variant": variant,
        "macro_f1": float(metrics["macro_f1"]),
        "thresholds": {k: float(val) for k, val in thresholds.items()},
        "y_true": y_true_by_class,
        "y_pred": y_pred_by_class,
        "per_class_f1": {v: float(metrics.get(f"{v}_f1", 0.0)) for v in VULNERABILITY_TYPES},
    }


# ---------------------------------------------------------------------------
# Significance tests.
# ---------------------------------------------------------------------------
def _wilcoxon(baseline: np.ndarray, variant: np.ndarray) -> dict:
    diffs = variant - baseline
    n_nonzero = int(np.sum(diffs != 0))
    result: dict[str, object] = {
        "median_delta": float(np.median(diffs)),
        "mean_delta": float(np.mean(diffs)),
        "n_pairs": int(len(diffs)),
        "n_nonzero_pairs": n_nonzero,
        "n_variant_better": int(np.sum(diffs > 0)),
        "n_baseline_better": int(np.sum(diffs < 0)),
    }
    if n_nonzero == 0:
        result.update(
            statistic=None,
            p_value_two_sided=None,
            p_value_greater=None,
            rank_biserial=None,
            note="All paired differences are exactly zero; Wilcoxon undefined (no variance).",
        )
        return result
    try:
        two = stats.wilcoxon(diffs, alternative="two-sided", zero_method="wilcox")
        greater = stats.wilcoxon(diffs, alternative="greater", zero_method="wilcox")
        # Matched-pairs rank-biserial effect size from signed ranks.
        nz = diffs[diffs != 0]
        ranks = stats.rankdata(np.abs(nz))
        total = ranks.sum()
        r_plus = ranks[nz > 0].sum()
        r_minus = ranks[nz < 0].sum()
        rb = float((r_plus - r_minus) / total) if total else 0.0
        result.update(
            statistic=float(two.statistic),
            p_value_two_sided=float(two.pvalue),
            p_value_greater=float(greater.pvalue),
            rank_biserial=rb,
            note=None,
        )
    except ValueError as exc:  # pragma: no cover - defensive
        result.update(
            statistic=None,
            p_value_two_sided=None,
            p_value_greater=None,
            rank_biserial=None,
            note=f"Wilcoxon undefined: {exc}",
        )
    return result


def _paired_bootstrap(
    runs_by_seed: Dict[int, dict],
    included: Sequence[str],
    n_test: int,
    n_boot: int,
    ci_level: float,
    rng: np.random.Generator,
) -> dict:
    """Contract-level paired bootstrap CI on the mean (over seeds) delta macro-F1.

    Each iteration resamples test-contract indices with replacement (paired: the
    same resample is applied to baseline and variant), computes the delta
    macro-F1 for every seed on that resample, and averages over seeds. The CI is
    the percentile interval of those averaged deltas.
    """
    seeds = sorted(runs_by_seed)
    if n_test == 0 or not included:
        return {"note": "No test contracts or no included classes; bootstrap undefined.",
                "n_boot": 0, "point_estimate": None, "ci_lower": None, "ci_upper": None}
    boot_deltas = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_test, size=n_test)
        per_seed = []
        for s in seeds:
            r = runs_by_seed[s]
            base = _macro_f1_on_indices(idx, r["baseline"]["y_true"], r["baseline"]["y_pred"], included)
            var = _macro_f1_on_indices(idx, r["variant"]["y_true"], r["variant"]["y_pred"], included)
            per_seed.append(var - base)
        boot_deltas[b] = float(np.mean(per_seed))
    lo = (1.0 - ci_level) / 2.0
    hi = 1.0 - lo
    point = float(
        np.mean([
            runs_by_seed[s]["variant"]["macro_f1"] - runs_by_seed[s]["baseline"]["macro_f1"]
            for s in seeds
        ])
    )
    return {
        "n_boot": n_boot,
        "point_estimate": point,
        "ci_level": ci_level,
        "ci_lower": float(np.quantile(boot_deltas, lo)),
        "ci_upper": float(np.quantile(boot_deltas, hi)),
        "bootstrap_std": float(np.std(boot_deltas)),
        "note": None,
    }


def _mcnemar_p(b: int, c: int) -> tuple[float, str]:
    """McNemar p-value on discordant counts b, c.

    Exact binomial (two-sided) for small samples, continuity-corrected
    chi-square otherwise.
    """
    n = b + c
    if n == 0:
        return 1.0, "no_discordance"
    if n < 25:
        p = float(stats.binomtest(min(b, c), n, 0.5, alternative="two-sided").pvalue)
        return p, "exact_binomial"
    stat = (abs(b - c) - 1.0) ** 2 / n
    p = float(stats.chi2.sf(stat, 1))
    return p, "chi2_continuity"


def _holm(pvalues: Dict[str, float], alpha: float) -> Dict[str, dict]:
    """Holm-Bonferroni step-down correction across classes."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out: Dict[str, dict] = {}
    running_max = 0.0
    for i, (cls, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running_max = max(running_max, adj)  # enforce monotonic non-decreasing
        out[cls] = {
            "p_raw": float(p),
            "p_holm": float(running_max),
            "reject_at_alpha": bool(running_max < alpha),
            "holm_threshold": alpha / (m - i),
        }
    return out


def _per_class_mcnemar(
    runs_by_seed: Dict[int, dict],
    included: Sequence[str],
    n_test: int,
    alpha: float,
) -> dict:
    """Aggregate per-contract correctness across seeds by majority vote, then
    run McNemar per class on baseline-vs-variant discordant contracts."""
    seeds = sorted(runs_by_seed)
    if n_test == 0 or not included:
        return {"note": "No test contracts or included classes; McNemar undefined.", "per_class": {}, "holm": {}}
    per_class: Dict[str, dict] = {}
    raw_p: Dict[str, float] = {}
    for v in included:
        y_true = runs_by_seed[seeds[0]]["baseline"]["y_true"][v]
        base_votes = np.zeros(n_test, dtype=float)
        var_votes = np.zeros(n_test, dtype=float)
        for s in seeds:
            base_votes += (runs_by_seed[s]["baseline"]["y_pred"][v] == y_true).astype(float)
            var_votes += (runs_by_seed[s]["variant"]["y_pred"][v] == y_true).astype(float)
        thresh = len(seeds) / 2.0
        base_correct = base_votes > thresh
        var_correct = var_votes > thresh
        b = int(np.sum(base_correct & ~var_correct))  # baseline right, variant wrong
        c = int(np.sum(~base_correct & var_correct))  # variant right, baseline wrong
        p, method = _mcnemar_p(b, c)
        raw_p[v] = p
        per_class[v] = {
            "baseline_only_correct": b,
            "variant_only_correct": c,
            "both_correct": int(np.sum(base_correct & var_correct)),
            "both_wrong": int(np.sum(~base_correct & ~var_correct)),
            "p_raw": p,
            "method": method,
            "favours": "variant" if c > b else ("baseline" if b > c else "tie"),
        }
    holm = _holm(raw_p, alpha)
    for v, h in holm.items():
        per_class[v].update(p_holm=h["p_holm"], reject_at_alpha=h["reject_at_alpha"])
    return {"per_class": per_class, "holm": holm, "aggregation": "majority_vote_over_seeds", "note": None}


# ---------------------------------------------------------------------------
# Verdict + reporting.
# ---------------------------------------------------------------------------
def _decide(wilcoxon: dict, bootstrap: dict, rule: dict) -> dict:
    alpha = rule["alpha"]
    min_effect = rule["min_meaningful_effect_macro_f1"]
    p = wilcoxon.get("p_value_two_sided")
    ci_lo = bootstrap.get("ci_lower")
    median_delta = wilcoxon.get("median_delta")

    cond_p = p is not None and p < alpha
    cond_ci = ci_lo is not None and ci_lo > 0.0
    cond_effect = median_delta is not None and median_delta > min_effect

    undefined = p is None or ci_lo is None
    if undefined:
        verdict = "INCONCLUSIVE"
    elif cond_p and cond_ci and cond_effect:
        verdict = "STATISTICALLY REAL"
    else:
        verdict = "NOT ESTABLISHED"
    return {
        "verdict": verdict,
        "conditions": {
            "wilcoxon_p_below_alpha": bool(cond_p),
            "bootstrap_ci_excludes_zero_positive": bool(cond_ci),
            "median_delta_above_min_effect": bool(cond_effect),
        },
        "observed": {
            "wilcoxon_p_two_sided": p,
            "bootstrap_ci_lower": ci_lo,
            "median_delta_macro_f1": median_delta,
        },
    }


def _render_report(payload: dict) -> str:
    r = payload
    lines: List[str] = []
    lines.append("# VS-GNN class-attention ablation — statistical-significance verdict")
    lines.append("")
    lines.append(f"- generated_utc: {r['generated_utc']}")
    lines.append(f"- signed_by: {r['signed_by']}")
    lines.append(f"- dataset: {r['dataset']}  (test contracts: {r['n_test']})")
    lines.append(f"- baseline variant: `{r['baseline_variant']}`  vs  class-attention variant: `{r['variant']}`")
    lines.append(f"- data split seed (fixed): {r['data_seed']}")
    lines.append(f"- training seeds (paired, logged): {r['seeds']}")
    lines.append(f"- included classes (test support > 0): {r['included_classes']}")
    lines.append(f"- excluded classes (zero test support): {r['excluded_classes']}")
    lines.append("")
    lines.append("## Pre-committed decision rule (fixed before running)")
    for k, v in r["decision_rule"].items():
        lines.append(f"- **{k}**: {v}")
    lines.append("")
    lines.append("## Per-seed paired macro-F1")
    lines.append("")
    lines.append("| seed | baseline | class-attention | delta |")
    lines.append("|------|----------|-----------------|-------|")
    for row in r["per_seed"]:
        lines.append(
            f"| {row['seed']} | {row['baseline_macro_f1']:.4f} | "
            f"{row['variant_macro_f1']:.4f} | {row['delta']:+.4f} |"
        )
    lines.append("")
    w = r["wilcoxon"]
    lines.append("## Headline paired test (seed noise)")
    lines.append("")
    lines.append(f"- mean delta macro-F1: {w['mean_delta']:+.4f}")
    lines.append(f"- median delta macro-F1: {w['median_delta']:+.4f}")
    lines.append(f"- variant better / baseline better / ties: "
                 f"{w['n_variant_better']} / {w['n_baseline_better']} / "
                 f"{w['n_pairs'] - w['n_nonzero_pairs']}")
    lines.append(f"- Wilcoxon signed-rank p (two-sided): {_fmt(w['p_value_two_sided'])}")
    lines.append(f"- Wilcoxon signed-rank p (one-sided, variant>baseline): {_fmt(w['p_value_greater'])}")
    lines.append(f"- rank-biserial effect size: {_fmt(w['rank_biserial'])}")
    if w.get("note"):
        lines.append(f"- note: {w['note']}")
    lines.append("")
    b = r["bootstrap"]
    lines.append("## Contract-level paired bootstrap (test-set sampling)")
    lines.append("")
    if b.get("note"):
        lines.append(f"- note: {b['note']}")
    else:
        lines.append(f"- resamples: {b['n_boot']}")
        lines.append(f"- point estimate (mean delta over seeds): {b['point_estimate']:+.4f}")
        lines.append(f"- {int(b['ci_level']*100)}% CI on mean delta: "
                     f"[{b['ci_lower']:+.4f}, {b['ci_upper']:+.4f}]")
    lines.append("")
    lines.append("## Per-class McNemar (majority vote over seeds) + Holm correction")
    lines.append("")
    mc = r["mcnemar"]
    if mc.get("note"):
        lines.append(f"- note: {mc['note']}")
    else:
        lines.append("| class | base-only right | variant-only right | favours | p (raw) | p (Holm) | reject |")
        lines.append("|-------|-----------------|--------------------|---------|---------|----------|--------|")
        for cls, row in mc["per_class"].items():
            lines.append(
                f"| {cls} | {row['baseline_only_correct']} | {row['variant_only_correct']} | "
                f"{row['favours']} | {_fmt(row['p_raw'])} | {_fmt(row['p_holm'])} | "
                f"{'yes' if row['reject_at_alpha'] else 'no'} |"
            )
    lines.append("")
    d = r["decision"]
    lines.append("## VERDICT")
    lines.append("")
    lines.append(f"**Is the reported +{r.get('reported_gain', 0.037):.3f} macro-F1 gain "
                 f"statistically real? → {d['verdict']}**")
    lines.append("")
    lines.append("Conditions (all required for REAL):")
    for k, v in d["conditions"].items():
        lines.append(f"- {k}: {'PASS' if v else 'FAIL'}")
    lines.append("")
    if d["verdict"] == "INCONCLUSIVE":
        lines.append("> Test is inconclusive on this run (insufficient variance/support to "
                     "evaluate the rule). Re-run on the full benchmark split.")
    lines.append("")
    lines.append(f"_Signed: {r['signed_by']} — {r['generated_utc']}_")
    return "\n".join(lines)


def _fmt(x: object) -> str:
    if x is None:
        return "n/a"
    return f"{float(x):.4g}"


# ---------------------------------------------------------------------------
# Orchestration.
# ---------------------------------------------------------------------------
def run_significance(args: argparse.Namespace) -> dict:
    cfg = load_config(args.config)
    cfg["seed"] = args.data_seed
    if args.epochs is not None:
        cfg.setdefault("training", {})["epochs"] = args.epochs
    output_dir = Path(args.output or (Path(cfg["paths"]["report_dir"]) / "significance"))
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("vsagnn.stats", log_file=str(output_dir / "stats.log"))

    # 1. PRE-COMMIT + LOG the decision rule BEFORE any training.
    seeds = list(args.seeds)
    logger.info("PRE-COMMITTED DECISION RULE (logged before training): %s",
                json.dumps(DECISION_RULE, sort_keys=True))
    logger.info("training seeds (fixed, logged): %s", seeds)
    logger.info("data split seed (fixed): %d", args.data_seed)
    (output_dir / "precommit_decision_rule.json").write_text(
        json.dumps(
            {"decision_rule": DECISION_RULE, "seeds": seeds, "data_seed": args.data_seed,
             "baseline_variant": args.baseline, "variant": args.variant,
             "n_bootstrap": args.n_bootstrap},
            indent=2,
        ),
        encoding="utf-8",
    )

    # 2. Prepare the benchmark ONCE (fixed split shared across all seeds/variants).
    dm = DatasetManager(cfg["paths"]["data_dir"])
    dataset_name = (args.dataset or cfg.get("data", {}).get("dataset", "smartbugs")).lower()
    effective_dataset = "demo" if (args.demo or dataset_name == "demo") else dataset_name
    if effective_dataset == "demo":
        raw_path = Path(cfg["paths"]["data_dir"]) / "demo"
    else:
        raw_path = _resolve_raw_path(cfg, dataset_name, args.raw_path)
        if raw_path is None:
            raise FileNotFoundError(f"No raw path configured for dataset '{dataset_name}'")
    builder = GraphBuilder()
    prepared = dm.prepare_benchmark(
        effective_dataset,
        raw_path,
        output_dir,
        test_ratio=cfg["data"]["test_ratio"],
        val_ratio=cfg["data"]["val_ratio"],
        seed=args.data_seed,
        graph_builder=builder,
        frozen_split=cfg.get("data", {}).get("frozen_split"),
        allow_network=args.allow_network,
    )
    train_ds = prepared["datasets"]["train"]
    val_ds = prepared["datasets"]["val"]
    test_ds = prepared["datasets"]["test"]

    n_test = len(test_ds)
    if n_test == 0 or len(train_ds) == 0:
        raise RuntimeError(
            f"Prepared dataset '{effective_dataset}' is empty (train={len(train_ds)}, "
            f"val={len(val_ds)}, test={n_test}). The Solidity sources could not be "
            "compiled into graphs on this workspace — a working solc toolchain "
            "(py-solc-x with the required solc versions) or prebuilt processed graphs "
            "under data/processed/<dataset> are required. Use --demo for a runnable "
            "smoke check that does not need solc."
        )

    # Excluded classes: zero positive support in the (fixed) test split.
    test_targets: Dict[str, List[int]] = {v: [] for v in VULNERABILITY_TYPES}
    for i in range(n_test):
        y = test_ds[i].y.view(-1)
        for idx, v in enumerate(VULNERABILITY_TYPES):
            test_targets[v].append(int(y[idx].item()))
    excluded = {v for v in VULNERABILITY_TYPES if sum(test_targets[v]) == 0}
    included = [v for v in VULNERABILITY_TYPES if v not in excluded]
    logger.info("test contracts=%d included_classes=%s excluded=%s", n_test, included, sorted(excluded))

    # 3. Paired runs.
    runs_by_seed: Dict[int, dict] = {}
    per_seed_rows: List[dict] = []
    for seed in seeds:
        base_run = _train_and_predict(
            variant=args.baseline, seed=seed, cfg=cfg, num_relations=builder.num_relations,
            train_ds=train_ds, val_ds=val_ds, test_ds=test_ds, excluded=excluded, logger=logger,
        )
        var_run = _train_and_predict(
            variant=args.variant, seed=seed, cfg=cfg, num_relations=builder.num_relations,
            train_ds=train_ds, val_ds=val_ds, test_ds=test_ds, excluded=excluded, logger=logger,
        )
        runs_by_seed[seed] = {"baseline": base_run, "variant": var_run}
        per_seed_rows.append({
            "seed": seed,
            "baseline_macro_f1": base_run["macro_f1"],
            "variant_macro_f1": var_run["macro_f1"],
            "delta": var_run["macro_f1"] - base_run["macro_f1"],
        })

    baseline_f1 = np.array([r["baseline_macro_f1"] for r in per_seed_rows])
    variant_f1 = np.array([r["variant_macro_f1"] for r in per_seed_rows])

    # 4. Statistics.
    wilcoxon = _wilcoxon(baseline_f1, variant_f1)
    rng = np.random.default_rng(args.data_seed)
    bootstrap = _paired_bootstrap(runs_by_seed, included, n_test, args.n_bootstrap,
                                  DECISION_RULE["bootstrap_ci_level"], rng)
    mcnemar = _per_class_mcnemar(runs_by_seed, included, n_test, DECISION_RULE["alpha"])
    decision = _decide(wilcoxon, bootstrap, DECISION_RULE)

    payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "signed_by": "VS-GNN significance harness (src/vsagnn/scripts/stats.py)",
        "dataset": effective_dataset,
        "n_test": n_test,
        "baseline_variant": args.baseline,
        "variant": args.variant,
        "data_seed": args.data_seed,
        "seeds": seeds,
        "included_classes": included,
        "excluded_classes": sorted(excluded),
        "decision_rule": DECISION_RULE,
        "reported_gain": args.reported_gain,
        "per_seed": per_seed_rows,
        "wilcoxon": wilcoxon,
        "bootstrap": bootstrap,
        "mcnemar": mcnemar,
        "decision": decision,
    }

    (output_dir / "significance_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    report_md = _render_report(payload)
    (output_dir / "significance_verdict.md").write_text(report_md, encoding="utf-8")
    logger.info("VERDICT: %s", decision["verdict"])
    print(report_md)
    print(f"\n[written] {output_dir/'significance_report.json'}")
    print(f"[written] {output_dir/'significance_verdict.md'}")
    return payload


def main():
    parser = argparse.ArgumentParser(description="Statistical-significance harness for the "
                                                 "VS-GNN class-attention ablation.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--demo", action="store_true", help="run on the four bundled contracts in data/demo (smoke test)")
    parser.add_argument("--raw-path", default=None)
    parser.add_argument("--allow-network", action="store_true")
    parser.add_argument("--baseline", default="shared_attention",
                        choices=["base_gnn", "shared_attention", "vshgnn"],
                        help="baseline variant (default: shared_attention, isolates class-attention)")
    parser.add_argument("--variant", default="vshgnn",
                        choices=["base_gnn", "shared_attention", "vshgnn"],
                        help="class-attention variant (default: vshgnn)")
    parser.add_argument("--seeds", type=int, nargs="+",
                        default=[101, 202, 303, 404, 505, 606, 707, 808, 909, 1010],
                        help="fixed, logged training seeds (default: 10 seeds)")
    parser.add_argument("--data-seed", type=int, default=42,
                        help="fixed data-split seed shared by all runs")
    parser.add_argument("--n-bootstrap", type=int, default=10000,
                        help="contract-level bootstrap resamples")
    parser.add_argument("--epochs", type=int, default=None, help="override training epochs")
    parser.add_argument("--reported-gain", type=float, default=0.037,
                        help="the reported macro-F1 gain under test")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    run_significance(args)


if __name__ == "__main__":
    main()
