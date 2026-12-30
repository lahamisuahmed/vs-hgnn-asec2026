"""Training on audit-derived labels (optimisation stage, part 4): pooled analysis of the fold models.

Reads the run folders written by ``scripts/run_audit_ft_mac.sh`` (one per fold) and the starting model's own prediction
dumps, and answers four questions under the rule written in docs/OPTIMISATION_STAGE.md before the runs:

  A  learnability   pooled over the held-out folds of FORGE, does the audit-trained model beat the starting model whose
                    thresholds are re-tuned on the same validation contracts (so that training is compared with
                    re-thresholding alone), and the text classifier trained on the same folds?
  B  transfer       on DAppSCAN, which no fold model saw, do the ranking (mean AUROC) and the F1 at two-fold per-project
                    thresholds improve over the starting model, for every fold model?
  C  human labels   SmartBugs-Curated, per fold model against the starting model.
  D  cost           the wild seed-42 test contracts, thresholds tuned on the wild validation contracts for both models.

Pure numpy; every comparison is a paired contract-level bootstrap on the same contracts.

    python -m vsagnn.scripts.audit_ft_report --start ft --folds 3 --output artifacts/runs/audit_ft_ft/summary.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np

V = ["reentrancy", "arithmetic", "unchecked_call", "timestamp", "access_control", "front_running", "denial_of_service", "bad_randomness"]
GRID = [round(v, 2) for v in np.linspace(0.05, 0.95, 19)]
START = {
    "ft": {"forge": "artifacts/runs/audit_sets/forge/ft_cross_predictions.jsonl", "dappscan": "artifacts/runs/audit_sets/dappscan/ft_cross_predictions.jsonl",
           "curated": "artifacts/runs/opt_ft42/cross_smartbugs_curated_predictions.jsonl", "thresholds": "artifacts/runs/opt_ft42/thresholds.json",
           "wild_test": "artifacts/runs/opt_ft42/eval_in_domain_predictions.jsonl", "wild_val": "artifacts/runs/opt_ft42/eval_in_domain_val_predictions.jsonl"},
    "base": {"forge": "artifacts/runs/audit_sets/forge/base_cross_predictions.jsonl", "dappscan": "artifacts/runs/audit_sets/dappscan/base_cross_predictions.jsonl",
             "curated": "artifacts/runs/wild_cpu_seed42_continued/cross_smartbugs_curated_predictions.jsonl", "thresholds": "artifacts/runs/wild_cpu_seed42_continued/thresholds.json",
             "wild_test": "artifacts/runs/wild_cpu_seed42_continued/eval_in_domain_predictions.jsonl", "wild_val": "artifacts/runs/wild_cpu_seed42_continued/eval_in_domain_val_predictions.jsonl"},
}


def load(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line); out.setdefault(r["contract_id"], r)
    return out


def thresholds(path):
    t = json.load(open(path)); t = t.get("thresholds", t)
    return np.array([float(t[v]) for v in V])


def arrays(dump, ids, key="model"):
    y = np.array([[dump[c]["y"][v] for v in V] for c in ids], dtype=int).reshape(len(ids), len(V))
    m = np.array([[dump[c]["mask"][v] for v in V] for c in ids], dtype=bool).reshape(len(ids), len(V))
    s = 1.0 / (1.0 + np.exp(-np.array([[dump[c][key][v] for v in V] for c in ids], dtype=float).reshape(len(ids), len(V))))
    return y, m, s


def f1(y, p):
    tp = int(((y == 1) & (p == 1)).sum()); fp = int(((y == 0) & (p == 1)).sum()); fn = int(((y == 1) & (p == 0)).sum())
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def auroc(y, s):
    if y.size == 0 or y.min() == y.max():
        return None
    order = np.argsort(s, kind="mergesort"); ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.bincount(inv, weights=ranks) / cnt)[inv]
    npos = y.sum(); nneg = len(y) - npos
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def tune(y, m, s):
    """The project's threshold rule (evaluation.metrics.tune_thresholds): first grid value with the best F1."""
    thr = np.full(len(V), 0.5)
    for j in range(len(V)):
        keep = m[:, j]; yy = y[keep, j]; ss = s[keep, j]
        if yy.size == 0:
            continue
        best = -1.0
        for t in GRID:
            sc = f1(yy, (ss >= t).astype(int))
            if sc > best:
                best, thr[j] = sc, t
    return thr


def macro(y, m, pred, cls, idx=None):
    idx = np.arange(len(y)) if idx is None else idx
    fs = []
    for j in cls:
        keep = m[idx, j]; yy = y[idx, j][keep]
        if yy.sum() > 0:
            fs.append(f1(yy, pred[idx, j][keep]))
    return float(np.mean(fs)) if fs else float("nan")


def mean_auroc(y, m, s, cls, idx=None):
    idx = np.arange(len(y)) if idx is None else idx
    vals = [auroc(y[idx, j][m[idx, j]], s[idx, j][m[idx, j]]) for j in cls]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else float("nan")


def paired(fn_a, fn_b, n, resamples, seed=0):
    """Paired bootstrap of fn_a(idx) - fn_b(idx) over contracts."""
    rng = np.random.default_rng(seed)
    full = np.arange(n); d0 = fn_a(full) - fn_b(full)
    d = np.array([(lambda bi: fn_a(bi) - fn_b(bi))(rng.choice(n, n, replace=True)) for _ in range(resamples)])
    return {"delta": round(float(d0), 4), "ci": [round(float(np.nanpercentile(d, 2.5)), 4), round(float(np.nanpercentile(d, 97.5)), 4)], "p_one_sided": round(float(np.mean(d <= 0)), 4)}


def classes_with(y, m, min_pos):
    return [j for j in range(len(V)) if int(y[:, j][m[:, j]].sum()) >= min_pos]


def two_fold_predictions(y, m, s, groups, seed=0):
    """Thresholds tuned on one half of the projects and applied to the other (as vsagnn.scripts.audit_operating_points)."""
    uniq = sorted(set(groups)); random.Random(seed).shuffle(uniq)
    fold_of = {g: i % 2 for i, g in enumerate(uniq)}
    fold = np.array([fold_of[g] for g in groups])
    pred = np.zeros_like(y)
    for f in (0, 1):
        thr = tune(y[fold != f], m[fold != f], s[fold != f])
        pred[fold == f] = (s[fold == f] >= thr).astype(int)
    return pred


def external(name, fold_dump, fold_thr, start_dump, start_thr, min_pos, resamples, groups=None):
    ids = sorted(c for c in fold_dump if c in start_dump)
    y, m, s = arrays(fold_dump, ids); _, _, s0 = arrays(start_dump, ids)
    cls = classes_with(y, m, min_pos)
    p, p0 = (s >= fold_thr).astype(int), (s0 >= start_thr).astype(int)
    out = {"n": len(ids), "classes": [V[j] for j in cls], "macro_f1": round(macro(y, m, p, cls), 4), "start_macro_f1": round(macro(y, m, p0, cls), 4),
           "mean_auroc": round(mean_auroc(y, m, s, cls), 4), "start_mean_auroc": round(mean_auroc(y, m, s0, cls), 4),
           "paired_f1_carried_thresholds": paired(lambda i: macro(y, m, p, cls, i), lambda i: macro(y, m, p0, cls, i), len(ids), resamples),
           "paired_mean_auroc": paired(lambda i: mean_auroc(y, m, s, cls, i), lambda i: mean_auroc(y, m, s0, cls, i), len(ids), max(200, resamples // 4)),
           "per_class": {V[j]: {"positives": int(y[:, j][m[:, j]].sum()), "f1": round(f1(y[:, j][m[:, j]], p[:, j][m[:, j]]), 4), "start_f1": round(f1(y[:, j][m[:, j]], p0[:, j][m[:, j]]), 4),
                                "auroc": auroc(y[:, j][m[:, j]], s[:, j][m[:, j]]), "start_auroc": auroc(y[:, j][m[:, j]], s0[:, j][m[:, j]])} for j in range(len(V)) if int(y[:, j][m[:, j]].sum()) > 0}}
    if groups is not None:
        g = [groups.get(c, c) for c in ids]
        q, q0 = two_fold_predictions(y, m, s, g), two_fold_predictions(y, m, s0, g)
        out["macro_f1_project_thresholds"] = round(macro(y, m, q, cls), 4); out["start_macro_f1_project_thresholds"] = round(macro(y, m, q0, cls), 4)
        out["paired_f1_project_thresholds"] = paired(lambda i: macro(y, m, q, cls, i), lambda i: macro(y, m, q0, cls, i), len(ids), resamples)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", choices=sorted(START), default="ft")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--runs", default=None, help="folder holding fold0, fold1, ... (default artifacts/runs/audit_ft_<start>)")
    ap.add_argument("--dappscan-manifest", default="data/raw/dappscan/manifest.jsonl")
    ap.add_argument("--wild-holdout", default="data/raw/wild_holdout42/manifest.jsonl")
    ap.add_argument("--min-effect", type=float, default=0.03)
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--output", default=None)
    a = ap.parse_args()
    runs = Path(a.runs or f"artifacts/runs/audit_ft_{a.start}")
    S = START[a.start]
    start_thr = thresholds(S["thresholds"])
    start_forge = load(S["forge"])
    res = {"start": a.start, "folds": a.folds, "min_effect": a.min_effect, "resamples": a.resamples, "forge": {}, "dappscan": {}, "curated": {}, "wild": {}}

    # ---- A. FORGE, pooled over the held-out folds
    Y, M, P_model, P_start_own, P_start_re, P_text, fold_auroc = [], [], [], [], [], [], []
    for k in range(a.folds):
        run = runs / f"fold{k}"
        frozen = json.load(open(f"data/frozen_splits/forge_fold{k}.json"))
        test = load(run / "eval_in_domain_predictions.jsonl")
        ids = sorted(c for c in test if c in start_forge)
        thr_k = thresholds(run / "thresholds.json")
        y, m, s = arrays(test, ids); _, _, s0 = arrays(start_forge, ids)
        val_ids = [c for c in frozen["splits"]["val"] if c in start_forge]
        yv, mv, sv = arrays(start_forge, val_ids)
        thr_re = tune(yv, mv, sv)
        Y.append(y); M.append(m); P_model.append((s >= thr_k).astype(int)); P_start_own.append((s0 >= start_thr).astype(int)); P_start_re.append((s0 >= thr_re).astype(int))
        text_path = run / "fair_baselines_test_predictions.jsonl"
        if text_path.exists():
            td = load(text_path); fb = json.load(open(run / "fair_baselines.json"))
            tt = fb["sets"]["test"]["methods"]["tfidf_logreg"]["thresholds"]; tt = np.array([float(tt[v]) for v in V])
            _, _, st = arrays(td, ids, key="tfidf_logreg")
            P_text.append((st >= tt).astype(int))
        cls_k = classes_with(y, m, 5)
        fold_auroc.append({"fold": k, "n": len(ids), "model_mean_auroc": round(mean_auroc(y, m, s, cls_k), 4), "start_mean_auroc": round(mean_auroc(y, m, s0, cls_k), 4),
                           "per_class": {V[j]: {"model": auroc(y[:, j][m[:, j]], s[:, j][m[:, j]]), "start": auroc(y[:, j][m[:, j]], s0[:, j][m[:, j]])} for j in cls_k},
                           "thresholds": {V[j]: float(thr_k[j]) for j in range(len(V))}, "start_rethresholded": {V[j]: float(thr_re[j]) for j in range(len(V))}})
    y, m = np.concatenate(Y), np.concatenate(M)
    pm, po, pr = np.concatenate(P_model), np.concatenate(P_start_own), np.concatenate(P_start_re)
    cls = classes_with(y, m, 10)
    F = res["forge"]
    F.update(n=int(len(y)), classes=[V[j] for j in cls], macro_f1=round(macro(y, m, pm, cls), 4), start_macro_f1_own_thresholds=round(macro(y, m, po, cls), 4),
             start_macro_f1_rethresholded=round(macro(y, m, pr, cls), 4), folds=fold_auroc,
             model_minus_start_rethresholded=paired(lambda i: macro(y, m, pm, cls, i), lambda i: macro(y, m, pr, cls, i), len(y), a.resamples),
             model_minus_start_own=paired(lambda i: macro(y, m, pm, cls, i), lambda i: macro(y, m, po, cls, i), len(y), a.resamples),
             per_class={V[j]: {"positives": int(y[:, j][m[:, j]].sum()), "f1": round(f1(y[:, j][m[:, j]], pm[:, j][m[:, j]]), 4), "start_rethresholded_f1": round(f1(y[:, j][m[:, j]], pr[:, j][m[:, j]]), 4)} for j in range(len(V))})
    if len(P_text) == a.folds:
        pt = np.concatenate(P_text)
        F["text_macro_f1"] = round(macro(y, m, pt, cls), 4)
        F["model_minus_text"] = paired(lambda i: macro(y, m, pm, cls, i), lambda i: macro(y, m, pt, cls, i), len(y), a.resamples)
        for j in range(len(V)):
            F["per_class"][V[j]]["text_f1"] = round(f1(y[:, j][m[:, j]], pt[:, j][m[:, j]]), 4)

    # ---- B, C, D per fold model
    project = {}
    for line in open(a.dappscan_manifest, encoding="utf-8"):
        r = json.loads(line); project[r["contract_id"]] = str(r.get("project") or r["contract_id"])
    wild_split = {}
    for line in open(a.wild_holdout, encoding="utf-8"):
        r = json.loads(line); wild_split[r["contract_id"]] = r.get("holdout_split")
    start_dapp, start_cur = load(S["dappscan"]), load(S["curated"])
    start_wt, start_wv = load(S["wild_test"]), load(S["wild_val"])
    wv0 = sorted(c for c in start_wv if wild_split.get(c) == "val")
    thr_w0 = tune(*arrays(start_wv, wv0)) if wv0 else start_thr
    for k in range(a.folds):
        run = runs / f"fold{k}"; thr_k = thresholds(run / "thresholds.json")
        res["dappscan"][f"fold{k}"] = external("dappscan", load(run / "cross_dappscan_predictions.jsonl"), thr_k, start_dapp, start_thr, 10, a.resamples, groups=project)
        res["curated"][f"fold{k}"] = external("curated", load(run / "cross_smartbugs_curated_predictions.jsonl"), thr_k, start_cur, start_thr, 1, a.resamples)
        wd = load(run / "cross_wild_holdout42_predictions.jsonl")
        vi = sorted(c for c in wd if wild_split.get(c) == "val"); ti = sorted(c for c in wd if wild_split.get(c) == "test" and c in start_wt)
        thr_w = tune(*arrays(wd, vi))
        yt, mt, st = arrays(wd, ti); _, _, st0 = arrays(start_wt, ti)
        cw = classes_with(yt, mt, 10); pw, pw0 = (st >= thr_w).astype(int), (st0 >= thr_w0).astype(int)
        res["wild"][f"fold{k}"] = {"n": len(ti), "classes": [V[j] for j in cw], "macro_f1": round(macro(yt, mt, pw, cw), 4), "start_macro_f1": round(macro(yt, mt, pw0, cw), 4),
                                   "mean_auroc": round(mean_auroc(yt, mt, st, cw), 4), "start_mean_auroc": round(mean_auroc(yt, mt, st0, cw), 4),
                                   "paired": paired(lambda i: macro(yt, mt, pw, cw, i), lambda i: macro(yt, mt, pw0, cw, i), len(ti), a.resamples)}

    # ---- verdicts under the rule written before the runs
    d = F["model_minus_start_rethresholded"]
    learn = d["delta"] >= a.min_effect and d["ci"][0] > 0
    dt = F.get("model_minus_text")
    graph = None if dt is None else ("ahead of the text classifier" if (dt["delta"] >= a.min_effect and dt["ci"][0] > 0) else ("behind the text classifier" if dt["ci"][1] < 0 else "matched by the text classifier"))
    trans = all(res["dappscan"][f"fold{k}"]["paired_mean_auroc"]["ci"][0] > 0 and res["dappscan"][f"fold{k}"]["paired_f1_project_thresholds"]["ci"][0] > 0 for k in range(a.folds))
    cost = [res["wild"][f"fold{k}"]["paired"] for k in range(a.folds)]
    res["verdict"] = {"A_learnable_on_held_out_forge": bool(learn), "A_against_text": graph, "B_transfers_to_dappscan_in_every_fold": bool(trans),
                      "D_loss_on_wild_in_any_fold": bool(any(c["ci"][1] < 0 for c in cost)), "adopted": bool(learn and trans)}
    out = Path(a.output or runs / "summary.json"); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")

    print(f"A FORGE held-out, pooled (n = {F['n']:,}; classes {len(cls)}): audit-trained {F['macro_f1']:.3f} | start, re-thresholded {F['start_macro_f1_rethresholded']:.3f} | start, own thresholds {F['start_macro_f1_own_thresholds']:.3f}"
          + (f" | text classifier {F['text_macro_f1']:.3f}" if dt else ""))
    print(f"    audit-trained minus start re-thresholded {d['delta']:+.3f} ({d['ci'][0]:+.3f} to {d['ci'][1]:+.3f})" + (f"; minus text {dt['delta']:+.3f} ({dt['ci'][0]:+.3f} to {dt['ci'][1]:+.3f})" if dt else ""))
    for v, q in F["per_class"].items():
        print(f"      {v:18s} pos {q['positives']:4d}  F1 {q['f1']:.3f}  start {q['start_rethresholded_f1']:.3f}" + (f"  text {q['text_f1']:.3f}" if "text_f1" in q else ""))
    for name, label in (("dappscan", "B DAppSCAN"), ("curated", "C Curated")):
        for k in range(a.folds):
            e = res[name][f"fold{k}"]; pa = e["paired_mean_auroc"]; pf = e.get("paired_f1_project_thresholds") or e["paired_f1_carried_thresholds"]
            print(f"{label} fold {k}: mean AUROC {e['mean_auroc']:.3f} vs {e['start_mean_auroc']:.3f} ({pa['delta']:+.3f}, {pa['ci'][0]:+.3f} to {pa['ci'][1]:+.3f}); macro-F1 "
                  + (f"{e['macro_f1_project_thresholds']:.3f} vs {e['start_macro_f1_project_thresholds']:.3f} at per-project thresholds" if "macro_f1_project_thresholds" in e else f"{e['macro_f1']:.3f} vs {e['start_macro_f1']:.3f}")
                  + f" ({pf['delta']:+.3f}, {pf['ci'][0]:+.3f} to {pf['ci'][1]:+.3f})")
    for k in range(a.folds):
        e = res["wild"][f"fold{k}"]
        print(f"D wild test fold {k}: {e['macro_f1']:.3f} vs {e['start_macro_f1']:.3f} ({e['paired']['delta']:+.3f}, {e['paired']['ci'][0]:+.3f} to {e['paired']['ci'][1]:+.3f}); mean AUROC {e['mean_auroc']:.3f} vs {e['start_mean_auroc']:.3f}")
    print("VERDICT", json.dumps(res["verdict"]))
    print("written", out)


if __name__ == "__main__":
    main()
