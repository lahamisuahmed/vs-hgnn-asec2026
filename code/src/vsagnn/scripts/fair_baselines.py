"""Baselines with validation-tuned thresholds, on every test set, paired against the model.

Why this exists (20 Sep 2026): the standard evaluation scores the trainable baselines (TF-IDF + logistic
regression, graph-summary + logistic regression) at a fixed sigmoid threshold of 0.5 while VS-GNN is scored
at per-class thresholds tuned on the validation split. That is an asymmetric comparison. This script fits
the same baselines on the same training records, tunes their per-class thresholds on the same validation
records with the same grid (``tune_thresholds``), scores them on the same test contracts with the same masks,
and pairs them with the model's stored predictions in a contract-level bootstrap. It also scores the
baselines on the external sets (SmartBugs-Curated, SolidiFI) with the training-source thresholds, which the
thesis had not done, and, for a wild + DIVE corpus, tunes per-source thresholds exactly as
``scripts/source_operating_points.py`` does for the model.

Usage (wild, seed 42):
  vsagnn-fair-baselines --config configs/wild_seed42_split.yaml --dataset wild \
      --run-dir artifacts/runs/wild_cpu_seed42_continued \
      --target smartbugs=data/raw/smartbugs --target solidifi=data/raw/solidifi \
      --output artifacts/runs/wild_cpu_seed42_continued/fair_baselines.json

Usage (wild + DIVE, pinned split, fine-tuned model):
  VSAGNN_PIN_SPLIT=wild:data/raw/wild:42 vsagnn-fair-baselines --config configs/opt_ft_seed42.yaml \
      --dataset wild_dive --run-dir artifacts/runs/opt_ft42 --per-source \
      --output artifacts/runs/opt_ft42/fair_baselines.json

Outputs: the JSON report and ``<output stem>_predictions.jsonl`` (contract_id, y, mask, model, tfidf_logreg,
graph_summary_logreg logits) for every scored set. Pure CPU; a few minutes per corpus.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from ..data.dataset import DatasetManager
from ..data.graph_builder import GraphBuilder
from ..data.types import VULNERABILITY_TYPES
from ..evaluation.baselines import fit_graph_summary_logreg_baseline, fit_tfidf_logreg_baseline
from ..evaluation.metrics import tune_thresholds
from ..utils.config import load_config

V = list(VULNERABILITY_TYPES)
GRID = [round(v, 2) for v in np.linspace(0.05, 0.95, 19)]


def _sig(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def _f1(y, p):
    tp = int(((y == 1) & (p == 1)).sum()); fp = int(((y == 0) & (p == 1)).sum()); fn = int(((y == 1) & (p == 0)).sum())
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def _auroc(y, s):
    if y.size == 0 or y.min() == y.max():
        return None
    order = np.argsort(s, kind="mergesort"); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks); ranks = (sums / cnt)[inv]
    npos = y.sum(); nneg = len(y) - npos
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def _labels(records):
    y = np.array([[int(r.labels.get(v, 0)) for v in V] for r in records], dtype=int)
    m = np.array([[int(((r.metadata or {}).get("label_mask") or {}).get(v, 1)) for v in V] for r in records], dtype=bool)
    return y, m


def _tune(logits, y, m):
    """Per-class thresholds by the project's own tune_thresholds on the masked validation labels."""
    preds = {}; targets = {}
    for j, v in enumerate(V):
        keep = m[:, j]
        preds[v] = torch.tensor(np.asarray(logits[v], dtype=float)[keep], dtype=torch.float)
        targets[v] = torch.tensor(y[keep, j], dtype=torch.float)
    return tune_thresholds(preds, targets, GRID)


def _score(logits, y, m, thr, min_pos=1):
    """Per-class F1/AUROC at the given thresholds; macro over classes with >= min_pos positives."""
    per = {}; f1s = []
    for j, v in enumerate(V):
        keep = m[:, j]; yy = y[keep, j]; ss = _sig(np.asarray(logits[v], dtype=float)[keep])
        pos = int(yy.sum())
        if pos == 0:
            per[v] = {"positives": 0, "excluded": True}
            continue
        p = (ss >= thr[v]).astype(int)
        f1 = _f1(yy, p); per[v] = {"positives": pos, "negatives": int((yy == 0).sum()), "f1": round(f1, 4), "auroc": _auroc(yy, ss), "threshold": float(thr[v])}
        if pos >= min_pos:
            f1s.append(f1)
    return {"macro_f1": round(float(np.mean(f1s)), 4) if f1s else None, "classes_averaged": [v for v in V if not per[v].get("excluded") and per[v]["positives"] >= min_pos], "per_class": per}


def _paired_bootstrap(model_logits, base_logits, y, m, thr_model, thr_base, classes, resamples, seed=0):
    rng = np.random.default_rng(seed)
    n = y.shape[0]; idx_cls = [V.index(v) for v in classes]
    sm = _sig(np.stack([np.asarray(model_logits[v], dtype=float) for v in V], axis=1))
    sb = _sig(np.stack([np.asarray(base_logits[v], dtype=float) for v in V], axis=1))
    pm = np.stack([(sm[:, j] >= thr_model[V[j]]).astype(int) for j in range(len(V))], axis=1)
    pb = np.stack([(sb[:, j] >= thr_base[V[j]]).astype(int) for j in range(len(V))], axis=1)

    def macro(pred, idx):
        fs = []
        for j in idx_cls:
            keep = m[idx, j]; yy = y[idx, j][keep]
            if yy.sum() > 0:
                fs.append(_f1(yy, pred[idx, j][keep]))
        return float(np.mean(fs)) if fs else float("nan")

    full = np.arange(n); d0 = macro(pm, full) - macro(pb, full)
    deltas = np.empty(resamples)
    for b in range(resamples):
        bi = rng.choice(n, n, replace=True)
        deltas[b] = macro(pm, bi) - macro(pb, bi)
    return {"delta": round(d0, 4), "ci": [round(float(np.nanpercentile(deltas, 2.5)), 4), round(float(np.nanpercentile(deltas, 97.5)), 4)],
            "p_one_sided": round(float(np.mean(deltas <= 0)), 4), "resamples": resamples}


def _load_dump(path):
    out = {}
    if path is None or not Path(path).exists():
        return out
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line); out.setdefault(r["contract_id"], r)
    return out


def _write_dump(path, records, y, m, model_rows, logits_by_name):
    with open(path, "w", encoding="utf-8") as fh:
        for i, r in enumerate(records):
            row = {"contract_id": r.contract_id, "y": {v: int(y[i, j]) for j, v in enumerate(V)}, "mask": {v: int(m[i, j]) for j, v in enumerate(V)}}
            if r.contract_id in model_rows:
                row["model"] = model_rows[r.contract_id]["model"]
            for name, lg in logits_by_name.items():
                row[name] = {v: float(lg[v][i]) for v in V}
            fh.write(json.dumps(row) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--dataset", required=True, help="training dataset name (wild or wild_dive)")
    ap.add_argument("--raw-path", default=None)
    ap.add_argument("--run-dir", required=True, help="run directory holding eval_in_domain_predictions.jsonl, eval_in_domain_val_predictions.jsonl, thresholds.json")
    ap.add_argument("--target", action="append", default=[], help="name=raw_path of an external test set (smartbugs, solidifi); scored whole with the training-source thresholds")
    ap.add_argument("--target-dump", action="append", default=[], help="name=path of the model's prediction dump on that target (default: <run-dir>/cross_<name-mapped>_predictions.jsonl)")
    ap.add_argument("--per-source", action="store_true", help="wild_dive: tune thresholds per source (wild / dive) on that source's validation records")
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    dm = DatasetManager(cfg["paths"]["data_dir"])
    out_dir = Path(cfg["paths"]["output_dir"]); out_dir.mkdir(parents=True, exist_ok=True)
    raw = args.raw_path or (cfg.get("data", {}).get("raw_paths", {}) or {}).get(args.dataset) or str(Path(cfg["paths"]["raw_dir"]) / args.dataset)
    prepared = dm.prepare_benchmark(args.dataset, raw, out_dir, test_ratio=cfg["data"]["test_ratio"], val_ratio=cfg["data"]["val_ratio"], seed=cfg["seed"], graph_builder=GraphBuilder(), frozen_split=cfg.get("data", {}).get("frozen_split"))
    train_r, val_r, test_r = prepared["records"]["train"], prepared["records"]["val"], prepared["records"]["test"]
    print(f"records: train {len(train_r)}, val {len(val_r)}, test {len(test_r)}")

    baselines = {
        "tfidf_logreg": fit_tfidf_logreg_baseline(train_r, seed=cfg["seed"]),
        "graph_summary_logreg": fit_graph_summary_logreg_baseline(train_r, seed=cfg["seed"]),
    }
    print("baselines fitted")
    run = Path(args.run_dir)
    model_test = _load_dump(run / "eval_in_domain_predictions.jsonl")
    model_val = _load_dump(run / "eval_in_domain_val_predictions.jsonl")
    thr_model = json.load(open(run / "thresholds.json")); thr_model = {v: float(x) for v, x in (thr_model.get("thresholds") or thr_model).items()}

    def source_of(r):
        return str((r.metadata or {}).get("source") or ("dive" if r.contract_id.startswith("dive_") else "wild")).lower()

    def gen_of(r):
        return str((r.metadata or {}).get("pragma_generation") or "")

    report = {"dataset": args.dataset, "run_dir": str(run), "grid": GRID, "sets": {}}
    y_val, m_val = _labels(val_r); y_test, m_test = _labels(test_r)
    val_logits = {k: b.predict_logits(val_r) for k, b in baselines.items()}
    test_logits = {k: b.predict_logits(test_r) for k, b in baselines.items()}

    groups = {"test": (np.arange(len(test_r)), np.arange(len(val_r)))}
    if args.per_source:
        groups = {}
        for s in ("wild", "dive"):
            ti = np.array([i for i, r in enumerate(test_r) if source_of(r) == s]); vi = np.array([i for i, r in enumerate(val_r) if source_of(r) == s])
            if len(ti):
                groups[s] = (ti, vi)
                if s == "dive":
                    groups["dive_solc_0.4_0.5"] = (np.array([i for i in ti if gen_of(test_r[i]) in ("0.4", "0.5")]), vi)
                    groups["dive_solc_0.6_to_0.8"] = (np.array([i for i in ti if gen_of(test_r[i]) in ("0.6", "0.7", "0.8")]), vi)

    for gname, (ti, vi) in groups.items():
        entry = {"n": int(len(ti)), "methods": {}}
        y_t, m_t = y_test[ti], m_test[ti]
        # model on the same contracts (from its dump), with its own thresholds; per-source: re-tuned on this source's val
        ids = [test_r[i].contract_id for i in ti]
        have = [k for k, c in enumerate(ids) if c in model_test]
        entry["n_with_model"] = len(have)
        if args.per_source and len(vi):
            vids = [val_r[i].contract_id for i in vi]
            mv = [c for c in vids if c in model_val]
            if mv:
                lg = {v: [model_val[c]["model"][v] for c in mv] for v in V}
                yv = np.array([[model_val[c]["y"][v] for v in V] for c in mv]); mm = np.array([[model_val[c]["mask"][v] for v in V] for c in mv], bool)
                thr_m = _tune(lg, yv, mm)
            else:
                thr_m = thr_model
        else:
            thr_m = thr_model
        model_logits = {v: [model_test[ids[k]]["model"][v] for k in have] for v in V}
        yh, mh = y_t[have], m_t[have]
        min_pos = 10 if args.per_source else 1
        entry["methods"]["model"] = _score(model_logits, yh, mh, thr_m, min_pos)
        entry["methods"]["model"]["thresholds"] = thr_m
        classes = entry["methods"]["model"]["classes_averaged"]
        for name in baselines:
            thr_b = _tune({v: np.asarray(val_logits[name][v])[vi] for v in V}, y_val[vi], m_val[vi]) if len(vi) else {v: 0.5 for v in V}
            lg_all = {v: np.asarray(test_logits[name][v])[ti] for v in V}
            lg = {v: lg_all[v][have] for v in V}
            sc = _score(lg, yh, mh, thr_b, min_pos); sc["thresholds"] = thr_b
            sc["at_0.5"] = _score(lg, yh, mh, {v: 0.5 for v in V}, min_pos)["macro_f1"]
            sc["paired_model_minus_baseline"] = _paired_bootstrap(model_logits, lg, yh, mh, thr_m, thr_b, classes, args.resamples)
            entry["methods"][name] = sc
        report["sets"][gname] = entry
        mm_ = entry["methods"]
        print(f"[{gname}] n={entry['n_with_model']} model {mm_['model']['macro_f1']} | " + " | ".join(f"{k} tuned {mm_[k]['macro_f1']} (0.5: {mm_[k]['at_0.5']}) delta {mm_[k]['paired_model_minus_baseline']['delta']} {mm_[k]['paired_model_minus_baseline']['ci']}" for k in baselines))
    _write_dump(Path(args.output).with_name(Path(args.output).stem + "_test_predictions.jsonl"), test_r, y_test, m_test, model_test, test_logits)

    # external targets: whole set, thresholds from the training-source validation split (fair protocol)
    thr_base_train = {name: _tune(val_logits[name], y_val, m_val) for name in baselines}
    dump_names = {"smartbugs": "cross_smartbugs_curated_predictions.jsonl", "solidifi": "cross_solidifi_predictions.jsonl", "dive": "cross_dive_predictions.jsonl"}
    explicit = dict(t.split("=", 1) for t in args.target_dump)
    for spec in args.target:
        name, path = spec.split("=", 1)
        prep = dm.prepare_benchmark(name, path, out_dir, test_ratio=cfg["data"]["test_ratio"], val_ratio=cfg["data"]["val_ratio"], seed=cfg["seed"], graph_builder=GraphBuilder(), frozen_split=cfg.get("data", {}).get("frozen_split"))
        recs = prep["records"]["train"] + prep["records"]["val"] + prep["records"]["test"]
        y_x, m_x = _labels(recs)
        mdump = _load_dump(explicit.get(name) or run / dump_names.get(name, f"cross_{name}_predictions.jsonl"))
        ids = [r.contract_id for r in recs]; have = [k for k, c in enumerate(ids) if c in mdump]
        entry = {"n": len(recs), "n_with_model": len(have), "methods": {}}
        lg_x = {k: b.predict_logits(recs) for k, b in baselines.items()}
        if have:
            model_logits = {v: [mdump[ids[k]]["model"][v] for k in have] for v in V}
            yh, mh = y_x[have], m_x[have]
            entry["methods"]["model"] = _score(model_logits, yh, mh, thr_model)
            classes = entry["methods"]["model"]["classes_averaged"]
            for bname in baselines:
                lg = {v: np.asarray(lg_x[bname][v])[have] for v in V}
                sc = _score(lg, yh, mh, thr_base_train[bname]); sc["thresholds"] = thr_base_train[bname]
                sc["at_0.5"] = _score(lg, yh, mh, {v: 0.5 for v in V})["macro_f1"]
                # best achievable (oracle) threshold on the target, as a diagnostic only
                sc["oracle_macro_f1"] = _score(lg, yh, mh, _tune(lg, yh, mh))["macro_f1"]
                sc["paired_model_minus_baseline"] = _paired_bootstrap(model_logits, lg, yh, mh, thr_model, thr_base_train[bname], classes, args.resamples)
                entry["methods"][bname] = sc
            mm_ = entry["methods"]
            print(f"[{name}] n={len(have)} model {mm_['model']['macro_f1']} | " + " | ".join(f"{k} {mm_[k]['macro_f1']} (0.5: {mm_[k]['at_0.5']}, oracle {mm_[k]['oracle_macro_f1']}) delta {mm_[k]['paired_model_minus_baseline']['delta']} {mm_[k]['paired_model_minus_baseline']['ci']}" for k in baselines))
        else:
            print(f"[{name}] no model dump found; baselines scored alone")
            for bname in baselines:
                entry["methods"][bname] = _score(lg_x[bname], y_x, m_x, thr_base_train[bname])
        report["sets"][name] = entry
        _write_dump(Path(args.output).with_name(Path(args.output).stem + f"_{name}_predictions.jsonl"), recs, y_x, m_x, mdump, lg_x)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(args.output, "w"), indent=1)
    print("written", args.output)


if __name__ == "__main__":
    main()
