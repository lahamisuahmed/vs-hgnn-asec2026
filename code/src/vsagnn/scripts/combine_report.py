"""What the graph model adds to the text classifier (docs/OPTIMISATION_STAGE.md, section 14).

Reads prediction dumps that already exist (no training, no fitting) and answers two questions on the same contracts:

  1  class by class, where is VS-GNN ahead of the text classifier (TF-IDF features with logistic regression) and where behind;
  2  do the two models find the same vulnerable contracts, i.e. is an unfitted combination of the two better than either.

Each model is taken at its own thresholds tuned on its own validation contracts (the ``fair_baselines.json`` of the run).
The combination is the mean of the two margins, ((p_graph - t_graph) + (p_text - t_text)) / 2, positive when at least
zero; nothing is tuned. Every comparison is a paired contract-level bootstrap on the same contracts.

    python -m vsagnn.scripts.combine_report --output artifacts/runs/combine_text_graph/summary.json [--sets forge,dappscan,wild,curated]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .audit_ft_report import V, auroc, load

RUNS = Path("artifacts/runs")
WILD_RUNS = {"seed42": "wild_cpu_seed42_continued", "seed1": "wild_mac_seed1", "seed2": "wild_mac_seed2", "seed3": "wild_mac_seed3"}
TEXT = "tfidf_logreg"
MIN_EFFECT = 0.01


def sig(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def thr_array(t):
    t = t.get("thresholds", t)
    return np.array([float(t[v]) for v in V])


def margins(rows, ids, key, thr):
    """Sigmoid output minus the model's own threshold, per contract and class."""
    return sig([[rows[c][key][v] for v in V] for c in ids]).reshape(len(ids), len(V)) - thr


def labels(rows, ids):
    y = np.array([[rows[c]["y"][v] for v in V] for c in ids], dtype=int).reshape(len(ids), len(V))
    m = np.array([[rows[c]["mask"][v] for v in V] for c in ids], dtype=bool).reshape(len(ids), len(V))
    return y, m


def combine(mg, mt):
    return (mg + mt) / 2.0


def _counts(y, m, pred):
    """Per-contract indicator matrices of true positives, false positives and false negatives (masked)."""
    p = pred.astype(bool); pos = (y == 1) & m; neg = (y == 0) & m
    return (pos & p).astype(float), (neg & p).astype(float), (pos & ~p).astype(float)


def _f1_from(tp, fp, fn):
    den = 2 * tp + fp + fn
    return np.where(tp > 0, 2 * tp / np.where(den > 0, den, 1), 0.0)


def _macro(f1s, pos, cls):
    keep = [j for j in cls if pos[j] > 0]
    return float(np.mean(f1s[keep])) if keep else float("nan")


def _ci(d0, d):
    return {"delta": round(float(d0), 4), "ci": [round(float(np.nanpercentile(d, 2.5)), 4), round(float(np.nanpercentile(d, 97.5)), 4)]}


def _mean_auroc(y, m, s, cls, idx):
    vals = [auroc(y[idx, j][m[idx, j]], s[idx, j][m[idx, j]]) for j in cls]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else float("nan")


def compare(y, m, mg, mt, min_pos, resamples, with_auroc=True, seed=0):
    """VS-GNN (margins mg), the text classifier (mt) and their combination on the same contracts."""
    n = len(y); mc = combine(mg, mt)
    names = ("graph", "text", "combined")
    preds = {"graph": mg >= 0, "text": mt >= 0, "combined": mc >= 0}
    cnt = {k: _counts(y, m, p) for k, p in preds.items()}
    posm = ((y == 1) & m).astype(float)
    pos = posm.sum(0); cls = [j for j in range(len(V)) if pos[j] >= min_pos]

    def stats(w):
        out = {}
        for k in names:
            tp, fp, fn = (w @ c for c in cnt[k])
            out[k] = _f1_from(tp, fp, fn)
        return out, w @ posm

    f_full, _ = stats(np.ones(n))
    macro_full = {k: _macro(f_full[k], pos, cls) for k in names}
    rng = np.random.default_rng(seed)
    pairs = (("combined", "text"), ("combined", "graph"), ("graph", "text"))
    d_macro = {p: np.empty(resamples) for p in pairs}; d_cls = np.empty((resamples, len(V)))
    for b in range(resamples):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        f, pb = stats(w)
        mac = {k: _macro(f[k], pb, cls) for k in names}
        for a_, b_ in pairs:
            d_macro[(a_, b_)][b] = mac[a_] - mac[b_]
        d_cls[b] = f["graph"] - f["text"]
    out = {"n": int(n), "classes": [V[j] for j in cls], "macro_f1": {k: round(macro_full[k], 4) for k in names},
           "paired_macro_f1": {f"{a_}_minus_{b_}": _ci(macro_full[a_] - macro_full[b_], d_macro[(a_, b_)]) for a_, b_ in pairs}, "per_class": {}}
    pg, pt = preds["graph"], preds["text"]
    for j, v in enumerate(V):
        if pos[j] == 0:
            continue
        tp_rows = (y[:, j] == 1) & m[:, j]; neg_rows = (y[:, j] == 0) & m[:, j]
        out["per_class"][v] = {
            "positives": int(pos[j]), "in_macro": j in cls,
            "f1": {k: round(float(f_full[k][j]), 4) for k in names},
            "graph_minus_text": _ci(f_full["graph"][j] - f_full["text"][j], d_cls[:, j]),
            "true_positives_found_by": {"both": int((tp_rows & pg[:, j] & pt[:, j]).sum()), "graph_only": int((tp_rows & pg[:, j] & ~pt[:, j]).sum()),
                                        "text_only": int((tp_rows & ~pg[:, j] & pt[:, j]).sum()), "neither": int((tp_rows & ~pg[:, j] & ~pt[:, j]).sum())},
            "false_alarms": {"graph": int((neg_rows & pg[:, j]).sum()), "text": int((neg_rows & pt[:, j]).sum()), "combined": int((neg_rows & preds["combined"][:, j]).sum())},
        }
    if with_auroc:
        scores = {"graph": mg, "text": mt, "combined": mc}
        full = np.arange(n); a_full = {k: _mean_auroc(y, m, s, cls, full) for k, s in scores.items()}
        r2 = max(200, resamples // 4); rng2 = np.random.default_rng(seed + 1)
        d = {p: np.empty(r2) for p in pairs[:2]}
        for b in range(r2):
            bi = rng2.integers(0, n, n); a = {k: _mean_auroc(y, m, s, cls, bi) for k, s in scores.items()}
            for a_, b_ in pairs[:2]:
                d[(a_, b_)][b] = a[a_] - a[b_]
        out["mean_auroc"] = {k: round(a_full[k], 4) for k in names}
        out["paired_mean_auroc"] = {f"{a_}_minus_{b_}": _ci(a_full[a_] - a_full[b_], d[(a_, b_)]) for a_, b_ in pairs[:2]}
    return out


def reading(entries):
    """The rule of section 14 over the models scored on one set."""
    def verdict(key):
        ds = [e["paired_macro_f1"][key] for e in entries]
        ahead = sum(1 for q in ds if q["delta"] >= MIN_EFFECT and q["ci"][0] > 0)
        behind = sum(1 for q in ds if q["ci"][1] < 0)
        return bool(ahead * 2 > len(ds) and behind == 0), ahead, behind
    adds, a1, b1 = verdict("combined_minus_text")
    both, a2, b2 = verdict("combined_minus_graph")
    return {"models": len(entries), "graph_adds_to_text": adds, "combined_ahead_of_text_on": a1, "combined_behind_text_on": b1,
            "combined_better_than_both": bool(adds and both), "combined_ahead_of_graph_on": a2, "combined_behind_graph_on": b2}


def _fair(run):
    return json.load(open(run / "fair_baselines.json"))["sets"]


def _from_fair_dump(run, set_name, dump_name):
    rows = load(run / dump_name); ids = sorted(c for c in rows if "model" in rows[c] and TEXT in rows[c])
    meth = _fair(run)[set_name]["methods"]
    tg, tt = thr_array(meth["model"]["thresholds"]) if "thresholds" in meth["model"] else thr_array(json.load(open(run / "thresholds.json"))), thr_array(meth[TEXT]["thresholds"])
    y, m = labels(rows, ids)
    return y, m, margins(rows, ids, "model", tg), margins(rows, ids, TEXT, tt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", default="forge,dappscan,wild,curated")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--audit-runs", default=str(RUNS / "audit_ft_ft"))
    ap.add_argument("--resamples", type=int, default=2000)
    ap.add_argument("--output", default=str(RUNS / "combine_text_graph" / "summary.json"))
    a = ap.parse_args()
    out_path = Path(a.output); out_path.parent.mkdir(parents=True, exist_ok=True)
    res = json.load(open(out_path)) if out_path.exists() else {}
    res.update(rule={"combination": "mean of the two margins (sigmoid output minus own validation threshold), positive at zero or above", "min_effect": MIN_EFFECT, "resamples": a.resamples})
    audit = Path(a.audit_runs); want = set(a.sets.split(","))

    if "forge" in want:
        parts = [_from_fair_dump(audit / f"fold{k}", "test", "fair_baselines_test_predictions.jsonl") for k in range(a.folds)]
        y, m, mg, mt = (np.concatenate([p[i] for p in parts]) for i in range(4))
        res["forge_pooled"] = compare(y, m, mg, mt, 10, a.resamples, with_auroc=False)
        res["forge_folds"] = {f"fold{k}": compare(*parts[k], 5, a.resamples) for k in range(a.folds)}
        res["forge_reading"] = reading([res["forge_pooled"]])
    if "dappscan" in want:
        res["dappscan"] = {}
        for k in range(a.folds):
            run = audit / f"fold{k}"
            g, t = load(run / "cross_dappscan_predictions.jsonl"), load(run / "fair_baselines_dappscan_predictions.jsonl")
            ids = sorted(c for c in g if c in t and g[c]["y"] == t[c]["y"])
            y, m = labels(g, ids)
            tg = thr_array(json.load(open(run / "thresholds.json"))); tt = thr_array(_fair(run)["dappscan"]["methods"][TEXT]["thresholds"])
            e = compare(y, m, margins(g, ids, "model", tg), margins(t, ids, TEXT, tt), 10, a.resamples)
            e["dropped_for_label_mismatch_or_missing"] = len(g) - len(ids)
            res["dappscan"][f"fold{k}"] = e
        res["dappscan_reading"] = reading(list(res["dappscan"].values()))
    for name, set_name, dump in (("wild", "test", "fair_baselines_test_predictions.jsonl"), ("curated", "smartbugs", "fair_baselines_smartbugs_predictions.jsonl")):
        if name in want:
            res[name] = {s: compare(*_from_fair_dump(RUNS / r, set_name, dump), 1, a.resamples) for s, r in WILD_RUNS.items()}
            res[f"{name}_reading"] = reading(list(res[name].values()))
    out_path.write_text(json.dumps(res, indent=1), encoding="utf-8")

    lines = []

    def show(title, e):
        f, p = e["macro_f1"], e["paired_macro_f1"]
        q = lambda k: f"{p[k]['delta']:+.3f} ({p[k]['ci'][0]:+.3f} to {p[k]['ci'][1]:+.3f})"
        s = f"{title} (n = {e['n']:,}; classes {len(e['classes'])}): VS-GNN {f['graph']:.3f} | text {f['text']:.3f} | combined {f['combined']:.3f}; combined minus text {q('combined_minus_text')}; combined minus VS-GNN {q('combined_minus_graph')}"
        if "mean_auroc" in e:
            r, rp = e["mean_auroc"], e["paired_mean_auroc"]
            s += f"\n    mean AUROC: VS-GNN {r['graph']:.3f} | text {r['text']:.3f} | combined {r['combined']:.3f}; combined minus text {rp['combined_minus_text']['delta']:+.3f} ({rp['combined_minus_text']['ci'][0]:+.3f} to {rp['combined_minus_text']['ci'][1]:+.3f}); combined minus VS-GNN {rp['combined_minus_graph']['delta']:+.3f} ({rp['combined_minus_graph']['ci'][0]:+.3f} to {rp['combined_minus_graph']['ci'][1]:+.3f})"
        lines.append(s)

    def show_classes(e):
        for v, c in e["per_class"].items():
            d, t = c["graph_minus_text"], c["true_positives_found_by"]
            lines.append(f"      {v:18s} pos {c['positives']:5d}  VS-GNN {c['f1']['graph']:.3f}  text {c['f1']['text']:.3f}  combined {c['f1']['combined']:.3f}  VS-GNN minus text {d['delta']:+.3f} ({d['ci'][0]:+.3f} to {d['ci'][1]:+.3f})"
                         f"  found by both {t['both']}, VS-GNN only {t['graph_only']}, text only {t['text_only']}, neither {t['neither']}")

    if "forge_pooled" in res:
        show("FORGE held-out, pooled", res["forge_pooled"]); show_classes(res["forge_pooled"])
        for k, e in res["forge_folds"].items():
            show(f"  FORGE {k}", e)
        lines.append("  READING " + json.dumps(res["forge_reading"]))
    for name, label in (("dappscan", "DAppSCAN"), ("wild", "Wild test"), ("curated", "Curated")):
        if name in res:
            for k, e in res[name].items():
                show(f"{label} {k}", e); show_classes(e)
            lines.append("  READING " + json.dumps(res[f"{name}_reading"]))
    text = "\n".join(lines)
    out_path.with_suffix(".txt").write_text(text + "\n", encoding="utf-8")
    print(text); print("written", out_path)


if __name__ == "__main__":
    main()
