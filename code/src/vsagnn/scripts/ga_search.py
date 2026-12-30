"""Hyperparameter optimisation of the optimised VS-GNN with a genetic algorithm, against random
search with the same budget (the "named optimiser" of the thesis title, Section 4.14).

Fitness of a candidate = best validation macro-F1 (tuned thresholds) of a short proxy run:
fine-tuning from a given checkpoint for a few epochs on a random subset of the training split,
validated on a random subset of the validation split. Every candidate is a full training
config written under --out/cands/<id>.yaml, run with ``python -m vsagnn.scripts.train``; the
result is appended to --out/<method>_results.jsonl, so the search resumes after interruption.

Search space (7 genes):
    gamma            focal focusing parameter          {1.0, 2.0, 3.0}
    max_boost        balanced-sampling draw cap        {1.0, 2.0, 4.0, 6.0}   (1.0 = off)
    power            balanced-sampling exponent        {0.25, 0.5, 1.0}
    lr               learning rate                     {1e-4, 3e-4, 1e-3}
    dropout                                            {0.1, 0.2, 0.3}
    dive_weight      loss weight of DIVE contracts     {0.5, 1.0, 2.0}
    generation       compiler-generation feature       {0, 1}

GA: population P, G generations, tournament selection (size 2), uniform crossover, per-gene
mutation probability 0.2, elitism 2; budget = P * G evaluations. Random search: the same
number of uniformly sampled candidates. Both use the same seed stream so the comparison is
paired on budget.

Usage:
    vsagnn-ga-search --base-config configs/opt_full_seed42.yaml --init-from artifacts_opt_full_seed42/checkpoints/best.pt \
        --out artifacts/runs/opt_ga --population 8 --generations 5 --epochs 3 --train-limit 3000 --val-limit 3000 --method both
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import yaml

SPACE = {
    "gamma": [1.0, 2.0, 3.0],
    "max_boost": [1.0, 2.0, 4.0, 6.0],
    "power": [0.25, 0.5, 1.0],
    "lr": [1e-4, 3e-4, 1e-3],
    "dropout": [0.1, 0.2, 0.3],
    "dive_weight": [0.5, 1.0, 2.0],
    "generation": [0, 1],
}
GENES = list(SPACE)


def cand_id(genes: dict) -> str:
    return hashlib.sha1(json.dumps({k: genes[k] for k in GENES}, sort_keys=True).encode()).hexdigest()[:10]


def make_config(base: dict, genes: dict, a, cid: str) -> dict:
    c = copy.deepcopy(base)
    out = f"{a.out}/cands/{cid}"
    c["paths"].update(output_dir=out, checkpoint_dir=f"{out}/checkpoints", report_dir=f"{out}/reports")
    c["data"]["train_limit"] = a.train_limit
    c["data"]["val_limit"] = a.val_limit
    c["training"]["epochs"] = a.epochs
    c["training"]["patience"] = max(2, a.epochs)
    c["training"]["init_from"] = a.init_from
    c["training"]["lr"] = float(genes["lr"])
    c["model"]["dropout"] = float(genes["dropout"])
    c["model"]["generation_feature"] = bool(genes["generation"])
    c["training"]["loss"] = {"type": "bce", "gamma": float(genes["gamma"]), "per_class": {"access_control": "focal", "front_running": "focal", "denial_of_service": "focal"}}
    c["training"]["balanced_sampling"] = {"enabled": genes["max_boost"] > 1.0, "classes": ["access_control", "front_running", "denial_of_service"], "power": float(genes["power"]), "max_boost": float(genes["max_boost"])}
    c["training"]["source_weights"] = {"dive": float(genes["dive_weight"]), "wild": 1.0}
    c["seed"] = a.seed
    return c


def evaluate(genes: dict, base: dict, a, results: dict, log) -> float:
    cid = cand_id(genes)
    if cid in results:
        return results[cid]["fitness"]
    cfg = make_config(base, genes, a, cid)
    Path(f"{a.out}/cands").mkdir(parents=True, exist_ok=True)
    cfg_path = f"{a.out}/cands/{cid}.yaml"
    Path(cfg_path).write_text(yaml.safe_dump(cfg, sort_keys=False))
    hist_path = Path(cfg["paths"]["output_dir"]) / "history.json"
    if not hist_path.exists():
        env = dict(os.environ)
        cmd = [sys.executable, "-m", "vsagnn.scripts.train", "--config", cfg_path, "--dataset", cfg["data"]["dataset"]]
        with open(f"{a.out}/cands/{cid}.log", "w") as fh:
            subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, check=False)
    if not hist_path.exists():
        fitness = float("nan")
    else:
        hist = json.load(open(hist_path))
        fitness = max(float(h["macro_f1_tuned"]) for h in hist)
        # the candidate's checkpoints are not needed after scoring (17 MB each)
        for f in ("best.pt", "last.pt"):
            p = Path(cfg["paths"]["checkpoint_dir"]) / f
            if p.exists():
                p.unlink()
    results[cid] = {"id": cid, "genes": genes, "fitness": fitness}
    with open(log, "a") as fh:
        fh.write(json.dumps(results[cid]) + "\n")
    print(f"  {cid} {genes} -> {fitness:.4f}", flush=True)
    return fitness


def random_genes(rng: random.Random) -> dict:
    return {k: rng.choice(v) for k, v in SPACE.items()}


def run_ga(base, a, rng):
    log = f"{a.out}/ga_results.jsonl"
    results = {json.loads(l)["id"]: json.loads(l) for l in open(log)} if Path(log).exists() else {}
    pop = [random_genes(rng) for _ in range(a.population)]
    history = []
    evals = 0
    for gen in range(a.generations):
        print(f"[GA] generation {gen + 1}/{a.generations}", flush=True)
        scored = []
        for g in pop:
            f = evaluate(g, base, a, results, log); evals += 1
            scored.append((f if f == f else -1.0, g))
            history.append({"eval": evals, "fitness": f, "best_so_far": max(x[0] for x in scored) if gen == 0 else max(max(x[0] for x in scored), history[-1]["best_so_far"])})
        scored.sort(key=lambda x: -x[0])
        elite = [g for _, g in scored[:2]]
        children = list(elite)
        while len(children) < a.population:
            def pick():
                i, j = rng.sample(range(len(scored)), 2)
                return scored[i][1] if scored[i][0] >= scored[j][0] else scored[j][1]
            p1, p2 = pick(), pick()
            child = {k: (p1[k] if rng.random() < 0.5 else p2[k]) for k in GENES}
            for k in GENES:
                if rng.random() < 0.2:
                    child[k] = rng.choice(SPACE[k])
            children.append(child)
        pop = children
    best = max(results.values(), key=lambda r: (r["fitness"] if r["fitness"] == r["fitness"] else -1))
    return {"best": best, "history": history, "evaluations": evals, "unique_candidates": len(results)}


def run_random(base, a, rng):
    log = f"{a.out}/random_results.jsonl"
    results = {json.loads(l)["id"]: json.loads(l) for l in open(log)} if Path(log).exists() else {}
    budget = a.population * a.generations
    history = []; best_so_far = -1.0
    print(f"[random] {budget} candidates", flush=True)
    for i in range(budget):
        g = random_genes(rng)
        f = evaluate(g, base, a, results, log)
        best_so_far = max(best_so_far, f if f == f else -1.0)
        history.append({"eval": i + 1, "fitness": f, "best_so_far": best_so_far})
    best = max(results.values(), key=lambda r: (r["fitness"] if r["fitness"] == r["fitness"] else -1))
    return {"best": best, "history": history, "evaluations": budget, "unique_candidates": len(results)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-config", required=True)
    ap.add_argument("--init-from", required=True, help="checkpoint every proxy run fine-tunes from")
    ap.add_argument("--out", required=True)
    ap.add_argument("--method", choices=["ga", "random", "both"], default="both")
    ap.add_argument("--population", type=int, default=8)
    ap.add_argument("--generations", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--train-limit", type=int, default=3000)
    ap.add_argument("--val-limit", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    base = yaml.safe_load(open(a.base_config))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    summary = {"space": SPACE, "budget": a.population * a.generations, "epochs": a.epochs, "train_limit": a.train_limit, "val_limit": a.val_limit, "init_from": a.init_from, "seed": a.seed}
    if a.method in ("ga", "both"):
        summary["ga"] = run_ga(base, a, random.Random(a.seed))
    if a.method in ("random", "both"):
        summary["random"] = run_random(base, a, random.Random(a.seed + 1))
    best_key = max((k for k in ("ga", "random") if k in summary), key=lambda k: summary[k]["best"]["fitness"])
    best = summary[best_key]["best"]
    summary["winner"] = best_key
    # full-training config for the winner: no subsampling, full epochs, fine-tune from the same checkpoint
    full = make_config(base, best["genes"], a, "best")
    full["paths"].update(output_dir="artifacts_opt_ga_seed42", checkpoint_dir="artifacts_opt_ga_seed42/checkpoints", report_dir="artifacts_opt_ga_seed42/reports")
    full["data"].pop("train_limit", None); full["data"].pop("val_limit", None)
    full["training"]["epochs"] = base["training"].get("epochs", 40); full["training"]["patience"] = base["training"].get("patience", 8)
    Path(f"{a.out}/best_config.yaml").write_text(f"# Winner of the {best_key} search ({best['id']}), fitness {best['fitness']:.4f}; full fine-tuning config\n" + yaml.safe_dump(full, sort_keys=False))
    Path(f"{a.out}/summary.json").write_text(json.dumps(summary, indent=1))
    print("BEST", best_key, best, "-> configs written to", f"{a.out}/best_config.yaml")


if __name__ == "__main__":
    main()
