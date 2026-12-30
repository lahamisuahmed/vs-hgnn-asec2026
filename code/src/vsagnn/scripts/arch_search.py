"""Search over the settings of the base model that were never tuned (optimisation stage, part 5b).

Random search with successive halving on one split, objective: validation macro-F1 at tuned thresholds. The hand-set
default is a candidate in every stage, so that the search is always read against it, and it is trained three times with
different initialisation seeds at the first budget, which measures how much two trainings of one configuration differ at
that budget (the noise floor a lead has to exceed). The test split is read only for the finalists, at the end.

Space (324 configurations)
    hidden_dim   width of the encoder and the heads     {64, 128, 256}
    num_layers   relational graph convolution layers    {2, 3, 4}
    num_heads    attention heads per class module       {1, 2, 4, 8}
    lr           learning rate                          {0.0003, 0.001, 0.003}
    dropout                                             {0.1, 0.2, 0.3}

Stages (defaults; every training is resumable and a later stage continues the same training, so nothing is retrained)
    1  N1 configurations (the default and N1 - 1 drawn at random) for E1 epochs; the default twice more with other
       initialisation seeds
    2  the best N2 of them and the default, continued to E2 epochs
    3  the best N3 of those and the default, continued to the cap of E3 epochs with early stopping (patience 8)
    4  the finalists on the test split and on SmartBugs-Curated, each paired with the default on the same contracts

Rule (docs/OPTIMISATION_STAGE.md, section 13, written before the run): a configuration is adopted only if it beats the
default on the test split by at least 0.01 macro-F1 with an interval excluding zero (and is then confirmed on the three
further splits); otherwise the defaults are within the training noise of the best configuration in the space, and the
smallest configuration not distinguishable from the best is reported.

    python -m vsagnn.scripts.arch_search --base-config configs/colab_arch_base.yaml --out <runs>/arch_search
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
import time
from pathlib import Path

import yaml

SPACE = {
    "hidden_dim": [64, 128, 256],
    "num_layers": [2, 3, 4],
    "num_heads": [1, 2, 4, 8],
    "lr": [3e-4, 1e-3, 3e-3],
    "dropout": [0.1, 0.2, 0.3],
}
GENES = list(SPACE)
DEFAULT = {"hidden_dim": 128, "num_layers": 3, "num_heads": 4, "lr": 1e-3, "dropout": 0.2}


def cand_id(genes: dict, init_seed: int | None = None) -> str:
    key = json.dumps({k: genes[k] for k in GENES}, sort_keys=True) + (f"|init{init_seed}" if init_seed is not None else "")
    return hashlib.sha1(key.encode()).hexdigest()[:10]


def draw(n: int, seed: int) -> list[dict]:
    """The default first, then n - 1 distinct configurations drawn uniformly from the space."""
    rng = random.Random(seed)
    out, seen = [dict(DEFAULT)], {cand_id(DEFAULT)}
    while len(out) < n:
        g = {k: rng.choice(v) for k, v in SPACE.items()}
        if cand_id(g) not in seen:
            seen.add(cand_id(g)); out.append(g)
    return out


def make_config(base: dict, genes: dict, out: str, cid: str, epochs: int, patience: int, init_seed: int | None) -> dict:
    c = copy.deepcopy(base)
    d = f"{out}/cands/{cid}"
    c["paths"].update(output_dir=d, checkpoint_dir=f"{d}/checkpoints", report_dir=f"{d}/reports")
    c["data"]["dataset"] = "wild"
    c["data"].pop("train_limit", None); c["data"].pop("val_limit", None)
    c["model"].update(hidden_dim=int(genes["hidden_dim"]), num_layers=int(genes["num_layers"]), num_heads=int(genes["num_heads"]), dropout=float(genes["dropout"]), variant="vshgnn")
    c["model"].pop("generation_feature", None)
    c["training"].update(lr=float(genes["lr"]), epochs=int(epochs), patience=int(patience))
    c["training"].pop("init_from", None)
    if init_seed is not None:
        c["training"]["init_seed"] = int(init_seed)   # initialisation and batch order only; the split stays the frozen one
    return c


def history_of(out: str, cid: str) -> list:
    """The epochs trained so far: history.json when a training call returned, else the state saved after every epoch."""
    d = Path(f"{out}/cands/{cid}")
    last = d / "checkpoints" / "last.pt"
    if last.exists():
        try:
            import torch
            return list(torch.load(last, map_location="cpu", weights_only=False)["history"])
        except Exception:
            pass
    h = d / "history.json"
    return json.load(open(h)) if h.exists() else []


def stopped(out: str, cid: str) -> bool:
    last = Path(f"{out}/cands/{cid}/checkpoints/last.pt")
    if not last.exists():
        return False
    import torch
    return bool(torch.load(last, map_location="cpu", weights_only=False).get("stopped"))


def fitness(history: list, epochs: int) -> float:
    vals = [float(r["macro_f1_tuned"]) for r in history if int(r.get("epoch", 0)) <= epochs]
    return max(vals) if vals else float("nan")


def train_to(base: dict, genes: dict, a, epochs: int, patience: int, init_seed: int | None = None) -> dict:
    cid = cand_id(genes, init_seed)
    Path(f"{a.out}/cands").mkdir(parents=True, exist_ok=True)
    cfg = make_config(base, genes, a.out, cid, epochs, patience, init_seed)
    cfg_path = f"{a.out}/cands/{cid}.yaml"
    Path(cfg_path).write_text(yaml.safe_dump(cfg, sort_keys=False))
    h = history_of(a.out, cid)
    t0 = time.time()
    if len(h) < epochs and not stopped(a.out, cid):
        print(f"  {cid} {genes}{'' if init_seed is None else f' init {init_seed}'}: training to epoch {epochs} (has {len(h)})", flush=True)
        with open(f"{a.out}/cands/{cid}.log", "a") as fh:
            subprocess.run([sys.executable, "-m", "vsagnn.scripts.train", "--config", cfg_path, "--dataset", "wild", "--model-variant", "vshgnn"], stdout=fh, stderr=subprocess.STDOUT, env=dict(os.environ), check=False)
        h = history_of(a.out, cid)
        if len(h) < epochs and not stopped(a.out, cid):
            tail = "".join(open(f"{a.out}/cands/{cid}.log", errors="replace").readlines()[-15:])
            raise RuntimeError(f"training of {cid} stopped at epoch {len(h)} of {epochs} (session limit or error); run the search again to resume.\n{tail}")
    f = fitness(h, epochs)
    row = {"id": cid, "genes": genes, "init_seed": init_seed, "epochs": min(len(h), epochs), "fitness": f, "best_epoch": max(h, key=lambda r: r["macro_f1_tuned"])["epoch"] if h else None,
           "stopped_early": stopped(a.out, cid), "minutes": round((time.time() - t0) / 60, 1), "config": cfg_path}
    print(f"  {cid} -> validation macro-F1 {f:.4f} after {row['epochs']} epochs", flush=True)
    return row


def parameters(out: str, cid: str) -> int | None:
    p = Path(f"{out}/cands/{cid}/checkpoints/best.pt")
    if not p.exists():
        return None
    import torch
    return int(sum(v.numel() for v in torch.load(p, map_location="cpu", weights_only=False)["model_state_dict"].values()))


def drop_checkpoints(out: str, cid: str):
    for f in ("last.pt", "best.pt"):
        p = Path(f"{out}/cands/{cid}/checkpoints/{f}")
        if p.exists():
            p.unlink()


def run(cmd: list, log: str):
    with open(log, "a") as fh:
        r = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, env=dict(os.environ), check=False)
    if r.returncode != 0:
        raise RuntimeError(f"command failed: {' '.join(cmd)}\n" + "".join(open(log, errors="replace").readlines()[-15:]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-config", required=True, help="the seed-42 thesis configuration (frozen split, device and loader options set)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=7, help="seed of the random draw of configurations")
    ap.add_argument("--n1", type=int, default=18); ap.add_argument("--e1", type=int, default=5)
    ap.add_argument("--n2", type=int, default=6); ap.add_argument("--e2", type=int, default=15)
    ap.add_argument("--n3", type=int, default=2); ap.add_argument("--e3", type=int, default=80)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--noise-seeds", type=int, nargs="*", default=[101, 102])
    ap.add_argument("--stop-after", type=int, default=4, help="last stage to run (1 to 4)")
    ap.add_argument("--min-effect", type=float, default=0.01)
    a = ap.parse_args()
    base = yaml.safe_load(open(a.base_config))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    summary = {"space": SPACE, "default": DEFAULT, "draw_seed": a.seed, "stages": {"1": [a.n1, a.e1], "2": [a.n2, a.e2], "3": [a.n3, a.e3]}, "patience_final": a.patience, "min_effect": a.min_effect}
    did = cand_id(DEFAULT)

    def save():
        Path(f"{a.out}/summary.json").write_text(json.dumps(summary, indent=1))

    # ---- stage 1
    print(f"[stage 1] {a.n1} configurations for {a.e1} epochs, and the default with {len(a.noise_seeds)} further initialisations", flush=True)
    cands = draw(a.n1, a.seed)
    s1 = [train_to(base, g, a, a.e1, a.e1 + 1) for g in cands]
    noise = [train_to(base, DEFAULT, a, a.e1, a.e1 + 1, init_seed=s) for s in a.noise_seeds]
    reps = [r["fitness"] for r in s1 if r["id"] == did] + [r["fitness"] for r in noise]
    floor = max(reps) - min(reps)
    s1.sort(key=lambda r: -r["fitness"])
    summary["stage1"] = {"ranking": s1, "default_replicates": reps, "noise_floor": round(floor, 4), "ahead_of_default_beyond_noise": [r["id"] for r in s1 if r["id"] != did and r["fitness"] - max(reps) > floor]}
    save()
    print(f"[stage 1] default {reps[0]:.4f} (replicates {', '.join(f'{x:.4f}' for x in reps[1:])}; noise floor {floor:.4f}); best {s1[0]['fitness']:.4f} {s1[0]['genes']}", flush=True)
    for r in noise:
        drop_checkpoints(a.out, r["id"])
    if a.stop_after < 2:
        return
    keep2 = [r["genes"] for r in s1 if r["id"] != did][: a.n2] + [dict(DEFAULT)]
    for r in s1:
        if r["genes"] not in keep2:
            drop_checkpoints(a.out, r["id"])

    # ---- stage 2
    print(f"[stage 2] the best {a.n2} and the default continued to {a.e2} epochs", flush=True)
    s2 = sorted([train_to(base, g, a, a.e2, a.e2 + 1) for g in keep2], key=lambda r: -r["fitness"])
    summary["stage2"] = {"ranking": s2}
    save()
    if a.stop_after < 3:
        return
    keep3 = [r["genes"] for r in s2 if r["id"] != did][: a.n3] + [dict(DEFAULT)]
    for r in s2:
        if r["genes"] not in keep3:
            drop_checkpoints(a.out, r["id"])

    # ---- stage 3
    print(f"[stage 3] the best {a.n3} and the default continued to the cap of {a.e3} epochs (patience {a.patience})", flush=True)
    s3 = sorted([train_to(base, g, a, a.e3, a.patience) for g in keep3], key=lambda r: -r["fitness"])
    for r in s3:
        r["parameters"] = parameters(a.out, r["id"])
    summary["stage3"] = {"ranking": s3, "winner_on_validation": s3[0]["id"], "winner_is_default": s3[0]["id"] == did}
    save()
    if a.stop_after < 4:
        return

    # ---- stage 4: the finalists on the test split and on SmartBugs-Curated, paired with the default
    print("[stage 4] finalists on the test split and on SmartBugs-Curated", flush=True)
    for r in s3:
        d = f"{a.out}/cands/{r['id']}"; ck = f"{d}/checkpoints/best.pt"; log = f"{d}.eval.log"
        if not Path(f"{d}/eval_in_domain.json").exists():
            run([sys.executable, "-m", "vsagnn.scripts.evaluate", "--config", r["config"], "--checkpoint", ck, "--dataset", "wild", "--output", f"{d}/eval_in_domain.json"], log)
        thr = f"{d}/reports/thresholds.json"
        if not Path(f"{d}/cross_smartbugs_curated.json").exists():
            run([sys.executable, "-m", "vsagnn.scripts.evaluate", "--config", r["config"], "--checkpoint", ck, "--dataset", "wild", "--test-dataset", "smartbugs", "--thresholds", thr, "--output", f"{d}/cross_smartbugs_curated.json"], log)
        r["test_macro_f1"] = json.load(open(f"{d}/eval_in_domain.json"))["macro_f1"]
        r["curated_macro_f1"] = json.load(open(f"{d}/cross_smartbugs_curated.json"))["macro_f1"]
    dd = f"{a.out}/cands/{did}"
    for r in s3:
        if r["id"] == did:
            continue
        d = f"{a.out}/cands/{r['id']}"; log = f"{d}.eval.log"
        for name, dump, rep in (("test", "eval_in_domain", "eval_in_domain"), ("curated", "cross_smartbugs_curated", "cross_smartbugs_curated")):
            outp = f"{d}/paired_vs_default_{name}.json"
            if not Path(outp).exists():
                run([sys.executable, "-m", "vsagnn.scripts.merge_predictions", "--base", f"{dd}/{dump}_predictions.jsonl", "--add", f"candidate={d}/{dump}_predictions.jsonl:{d}/reports/thresholds.json", "--output", f"{d}/merged_vs_default_{name}.jsonl"], log)
                run([sys.executable, "-m", "vsagnn.scripts.bootstrap", "--predictions", f"{d}/merged_vs_default_{name}.jsonl", "--report", f"{dd}/{rep}.json", "--output", outp, "--resamples", "2000"], log)
            q = json.load(open(outp))["paired_vs_model"]["candidate"]
            # the bootstrap reports default minus candidate; the sign is turned so that positive means the candidate is ahead
            r[f"minus_default_{name}"] = {"delta": -q["delta_macro_f1"], "ci": [-q["delta_ci95"][1], -q["delta_ci95"][0]]}
    adopted = [r for r in s3 if r["id"] != did and r["minus_default_test"]["delta"] >= a.min_effect and r["minus_default_test"]["ci"][0] > 0]
    level = [r for r in s3 if r["id"] == did or r["minus_default_test"]["ci"][0] <= 0 <= r["minus_default_test"]["ci"][1] or r["minus_default_test"]["ci"][0] > 0]
    smallest = min(level, key=lambda r: r["parameters"] or 10 ** 12)
    summary["stage4"] = {"finalists": s3, "candidates_meeting_the_rule_on_seed_42": [r["id"] for r in adopted],
                         "smallest_configuration_not_behind_the_default": {"id": smallest["id"], "genes": smallest["genes"], "parameters": smallest["parameters"]},
                         "verdict": ("a configuration beats the default on the seed-42 test split; it is to be confirmed on the three further splits before it is adopted"
                                     if adopted else "no configuration beats the default on the seed-42 test split by the minimum effect; the hand-set defaults are within the training noise of the best configuration found")}
    save()
    for r in s3:
        extra = "" if r["id"] == did else f"; minus default on test {r['minus_default_test']['delta']:+.4f} ({r['minus_default_test']['ci'][0]:+.3f} to {r['minus_default_test']['ci'][1]:+.3f})"
        print(f"RESULT {'default ' if r['id'] == did else ''}{r['id']} {r['genes']}: {r['parameters']:,} parameters, {r['epochs']} epochs, validation {r['fitness']:.4f}, test {r['test_macro_f1']:.4f}, curated {r['curated_macro_f1']:.4f}{extra}", flush=True)
    print("VERDICT", summary["stage4"]["verdict"], flush=True)


if __name__ == "__main__":
    main()
