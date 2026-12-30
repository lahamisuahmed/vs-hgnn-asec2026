from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import ConcatDataset
from torch_geometric.loader import DataLoader

from ..data.dataset import DatasetManager
from ..data.graph_builder import GraphBuilder
from ..data.types import VULNERABILITY_TYPES
from ..evaluation.baselines import (
    BaselineProfile,
    build_baseline_profile,
    fit_graph_summary_logreg_baseline,
    fit_tfidf_logreg_baseline,
    logits_from_predictions,
    predict_heuristic,
    predict_majority,
    predict_negative,
    slither_baseline_status,
    mythril_baseline_status,
    predict_stable_random,
)
from ..evaluation.metrics import compute_metrics, format_evaluation_summary, tune_thresholds
from ..models.vsagnn import RGCNMeanPoolingAblation, RGCNSharedAttentionAblation, VSHGNN
from ..utils.artifacts import write_artifact_manifest
from ..utils.config import load_config
from ..utils.logging import setup_logger


def _resolve_raw_path(cfg: dict, dataset_name: str, explicit: str | None) -> str | None:
    if explicit:
        return explicit
    raw_paths = cfg.get("data", {}).get("raw_paths", {})
    if isinstance(raw_paths, dict):
        value = raw_paths.get(dataset_name)
        if value:
            return value
    raw_dir = cfg.get("paths", {}).get("raw_dir")
    if raw_dir:
        return str(Path(raw_dir) / dataset_name)
    return None


def load_model(path: str, device: str, in_dim: int, num_relations: int):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    variant = cfg.get("model", {}).get("variant", "vshgnn")
    common = {
        "in_dim": in_dim,
        "hidden_dim": cfg["model"]["hidden_dim"],
        "num_layers": cfg["model"]["num_layers"],
        "num_relations": num_relations,
        "dropout": cfg["model"]["dropout"],
    }
    if variant == "base_gnn":
        model = RGCNMeanPoolingAblation(**common)
    elif variant == "base_gnn_matched":
        model = RGCNMeanPoolingAblation(**common, head_type="mlp")
    elif variant == "shared_attention":
        model = RGCNSharedAttentionAblation(**common, num_heads=cfg["model"].get("num_heads", 4))
    elif variant == "shared_attention_matched":
        model = RGCNSharedAttentionAblation(**common, num_heads=cfg["model"].get("matched_num_heads", 32), score_dim=cfg["model"].get("matched_score_dim", 896), head_type="mlp")
    else:
        gen_dim = 6 if cfg["model"].get("generation_feature", False) else 0
        model = VSHGNN(**common, num_heads=cfg["model"].get("num_heads", 4), gen_dim=gen_dim)
    model.load_state_dict(ckpt["model_state_dict"])
    return model.to(device).eval(), ckpt


def _as_list(value, n: int) -> list:
    """String attributes of a batched PyG object arrive as a list (one per graph) or, for a
    single graph, as a scalar; normalise to a list of length n."""
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value] * n


def _coerce_scalar(value):
    if isinstance(value, list):
        return value[0] if value else ""
    return value


def _logit_tensor(predictions: dict[str, int]) -> dict[str, torch.Tensor]:
    return {v: torch.tensor([10.0 if int(flag) else -10.0]) for v, flag in predictions.items()}


def _build_baseline_logits(
    baseline_name: str,
    *,
    source_code: str,
    contract_id: str,
    profile: BaselineProfile,
    seed: int,
) -> dict[str, torch.Tensor]:
    if baseline_name == "heuristic":
        return _logit_tensor(predict_heuristic(source_code))
    if baseline_name == "majority":
        return _logit_tensor(predict_majority(profile))
    if baseline_name == "negative":
        return _logit_tensor(predict_negative())
    if baseline_name == "stable_random":
        return _logit_tensor(predict_stable_random(contract_id, profile, seed=seed))
    raise ValueError(f"Unknown baseline '{baseline_name}'")


@torch.no_grad()
def _collect_model_outputs(model, dataset, *, device: str, batch_size: int = 32):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    preds = {v: [] for v in VULNERABILITY_TYPES}
    targets = {v: [] for v in VULNERABILITY_TYPES}
    for batch in loader:
        batch = batch.to(device)
        out, _ = model(batch)
        y = batch.y if batch.y.ndim > 1 else batch.y.unsqueeze(0)
        m = getattr(batch, "y_mask", None)
        m = torch.ones_like(y) if m is None else (m if m.ndim > 1 else m.unsqueeze(0))
        for i, v in enumerate(VULNERABILITY_TYPES):
            keep = (m[:, i] > 0).cpu()
            preds[v].append(out[v].detach().cpu()[keep])
            targets[v].append(y[:, i].detach().cpu()[keep])
    return {k: torch.cat(v) for k, v in preds.items()}, {k: torch.cat(v) for k, v in targets.items()}


def dump_split_predictions(model, dataset, *, device: str, path: Path, batch_size: int = 32) -> Path:
    """Write one JSON line per contract of ``dataset`` (labels, masks, model logits), the same
    row format as ``_write_predictions`` but for any split. Used to dump the validation split so
    that post-hoc calibration (``vsagnn.scripts.calibrate``) can be fitted without re-running
    inference."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    with torch.no_grad(), path.open("w", encoding="utf-8") as fh:
        for batch in loader:
            batch = batch.to(device)
            out, _ = model(batch)
            n = int(batch.num_graphs)
            ids = _as_list(getattr(batch, "contract_id", ""), n)
            y = batch.y if batch.y.ndim > 1 else batch.y.unsqueeze(0)
            m = getattr(batch, "y_mask", None)
            m = torch.ones_like(y) if m is None else (m if m.ndim > 1 else m.unsqueeze(0))
            for g in range(n):
                row = {"contract_id": str(ids[g] or ""),
                       "y": {v: int(y[g, i].item()) for i, v in enumerate(VULNERABILITY_TYPES)},
                       "mask": {v: int(m[g, i].item()) for i, v in enumerate(VULNERABILITY_TYPES)},
                       "model": {v: float(out[v][g].item()) for v in VULNERABILITY_TYPES}}
                fh.write(json.dumps(row) + "\n")
    return path


def _write_predictions(path: Path, scored_ids, targets, masks, preds, baseline_preds, trainable_logits) -> Path:
    """One JSON line per scored contract: labels, masks and every method's logit per class.

    Lets confidence intervals and paired comparisons be computed later (``vsagnn.scripts.bootstrap``)
    without re-running inference.
    """
    with path.open("w", encoding="utf-8") as fh:
        for row_idx, contract_id in enumerate(scored_ids):
            row = {
                "contract_id": contract_id,
                "y": {v: int(targets[v][row_idx].item()) for v in VULNERABILITY_TYPES},
                "mask": {v: int(masks[v][row_idx].item()) for v in VULNERABILITY_TYPES},
                "model": {v: float(preds[v][row_idx].item()) for v in VULNERABILITY_TYPES},
            }
            for baseline_name, per_class in baseline_preds.items():
                row[baseline_name] = {v: float(per_class[v][row_idx].item()) for v in VULNERABILITY_TYPES}
            for baseline_name, raw_logits in trainable_logits.items():
                row[baseline_name] = {v: float(raw_logits[v][row_idx]) for v in VULNERABILITY_TYPES}
            fh.write(json.dumps(row) + "\n")
    return path


def _run_standard_evaluation(
    *,
    model,
    ckpt: dict,
    prepared: dict,
    cfg: dict,
    effective_dataset: str,
    report_dir: Path,
    output_dir: Path,
    checkpoint_path: str,
    logger,
    output_path: Path | None = None,
) -> None:
    """Full evaluation on the same dataset the model was trained on."""
    test_ds = prepared["datasets"]["test"]
    val_ds = prepared["datasets"]["val"]
    loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    profile = build_baseline_profile(prepared["records"]["train"])
    val_preds, val_targets = _collect_model_outputs(model, val_ds, device=cfg["device"])
    thresholds = tune_thresholds(val_preds, val_targets)
    if output_path is not None:
        val_dump = Path(output_path).with_name(Path(output_path).stem + "_val_predictions.jsonl")
        dump_split_predictions(model, val_ds, device=cfg["device"], path=val_dump)
        logger.info("validation predictions written to %s", val_dump)

    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "thresholds.json").write_text(
        json.dumps({"thresholds": thresholds, "source": "validation"}, indent=2),
        encoding="utf-8",
    )

    baseline_names = ["heuristic", "majority", "negative", "stable_random"]
    preds = {v: [] for v in VULNERABILITY_TYPES}
    targets = {v: [] for v in VULNERABILITY_TYPES}
    baseline_preds = {name: {v: [] for v in VULNERABILITY_TYPES} for name in baseline_names}
    masks = {v: [] for v in VULNERABILITY_TYPES}
    scored_ids: list[str] = []  # contracts that actually have a graph, in loader order

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(cfg["device"])
            out, _ = model(batch)
            n_graphs = int(batch.num_graphs)
            sources = _as_list(getattr(batch, "source_code", ""), n_graphs)
            ids = _as_list(getattr(batch, "contract_id", ""), n_graphs)
            y = batch.y if batch.y.ndim > 1 else batch.y.unsqueeze(0)
            m = getattr(batch, "y_mask", None)
            m = torch.ones_like(y) if m is None else (m if m.ndim > 1 else m.unsqueeze(0))
            for i, v in enumerate(VULNERABILITY_TYPES):
                preds[v].append(out[v].detach().cpu().reshape(-1))
                targets[v].append(y[:, i].detach().cpu())
                masks[v].append(m[:, i].detach().cpu())
            for g in range(n_graphs):
                contract_id = str(ids[g] or "")
                scored_ids.append(contract_id)
                for baseline_name in baseline_names:
                    baseline_logits = _build_baseline_logits(
                        baseline_name,
                        source_code=sources[g] or "",
                        contract_id=contract_id,
                        profile=profile,
                        seed=cfg["seed"],
                    )
                    for v in VULNERABILITY_TYPES:
                        baseline_preds[baseline_name][v].append(baseline_logits[v].detach().cpu())

    # Per-class masks: uncertain (masked) labels are dropped from scoring for every method alike.
    keep = {v: torch.cat(masks[v]) > 0 for v in VULNERABILITY_TYPES}

    def _masked(d: dict[str, list[torch.Tensor]] | dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {v: (torch.cat(d[v]) if isinstance(d[v], list) else d[v])[keep[v]] for v in VULNERABILITY_TYPES}

    cat_targets = _masked(targets)
    excluded_classes = {v for v in VULNERABILITY_TYPES if cat_targets[v].sum() == 0}
    metrics = compute_metrics(
        _masked(preds),
        cat_targets,
        threshold=thresholds,
        excluded_classes=excluded_classes,
    )
    metrics["scored_contracts"] = len(scored_ids)

    baseline_suite = {}
    comparison = []
    for baseline_name in baseline_names:
        baseline_metrics = compute_metrics(_masked(baseline_preds[baseline_name]), cat_targets, excluded_classes=excluded_classes)
        baseline_suite[baseline_name] = {
            "note": {
                "heuristic": "Rule-based source-code scan",
                "majority": "Predicts the train-split majority label per class",
                "negative": "Always predicts the clean class",
                "stable_random": "Deterministic prevalence-weighted random baseline",
            }[baseline_name],
            "metrics": baseline_metrics,
        }
        comparison.append(
            {
                "baseline": baseline_name,
                "macro_f1": baseline_metrics["macro_f1"],
                "delta_macro_f1": metrics["macro_f1"] - baseline_metrics["macro_f1"],
                "note": baseline_suite[baseline_name]["note"],
            }
        )

    train_records = prepared["records"]["train"]
    # Only the records that produced a graph, in the same order the model was scored in
    # (compile failures drop out of the graph dataset but not of the record list).
    by_id = {r.contract_id: r for r in test_ds.records}
    test_records = [by_id[cid] for cid in scored_ids if cid in by_id]
    if len(test_records) != len(scored_ids):
        missing = [cid for cid in scored_ids if cid not in by_id]
        raise RuntimeError(
            f"{len(missing)} scored graphs carry a contract id that is not in the test records "
            f"(first: {missing[:5]}); the graph pool and the split index disagree on identity")
    trainable_baselines = {
        "tfidf_logreg": (
            "TF-IDF Solidity token n-grams with one-vs-rest logistic regression",
            fit_tfidf_logreg_baseline(train_records, seed=cfg["seed"]),
        ),
        "graph_summary_logreg": (
            "AST/graph-inspired source summary counts with one-vs-rest logistic regression",
            fit_graph_summary_logreg_baseline(train_records, seed=cfg["seed"]),
        ),
    }
    trainable_logits: dict[str, dict] = {}
    for baseline_name, (note, baseline_model) in trainable_baselines.items():
        raw_logits = baseline_model.predict_logits(test_records)
        trainable_logits[baseline_name] = raw_logits
        baseline_metrics = compute_metrics(
            _masked({v: torch.tensor(raw_logits[v], dtype=torch.float) for v in VULNERABILITY_TYPES}),
            cat_targets,
            excluded_classes=excluded_classes,
        )
        baseline_suite[baseline_name] = {"note": note, "metrics": baseline_metrics}
        comparison.append(
            {
                "baseline": baseline_name,
                "macro_f1": baseline_metrics["macro_f1"],
                "delta_macro_f1": metrics["macro_f1"] - baseline_metrics["macro_f1"],
                "note": note,
            }
        )

    baseline_suite["slither"] = {
        "note": "Optional Slither analyzer baseline",
        **slither_baseline_status(),
        "metrics": {},
    }
    baseline_suite["mythril"] = {
        "note": "Optional Mythril symbolic-execution baseline",
        **mythril_baseline_status(),
        "metrics": {},
    }
    baseline_suite["rgcn_mean_pooling_ablation"] = {
        "note": "RGCN mean-pooling ablation architecture is implemented; evaluation requires a separately trained ablation checkpoint",
        "status": "skipped",
        "reason": "No ablation checkpoint argument is part of the preserved CLI",
        "metrics": {},
    }
    baseline_suite["rgcn_shared_attention_ablation"] = {
        "note": "RGCN shared-attention ablation architecture is implemented; evaluation requires a separately trained ablation checkpoint",
        "status": "skipped",
        "reason": "No ablation checkpoint argument is part of the preserved CLI",
        "metrics": {},
    }

    metrics["dataset_name"] = effective_dataset
    metrics["selected_vulnerabilities"] = VULNERABILITY_TYPES
    metrics["sample_count"] = len(test_ds)
    metrics["thresholds"] = thresholds
    metrics["baseline_note"] = baseline_suite["heuristic"]["note"]
    metrics["baseline_macro_f1"] = baseline_suite["heuristic"]["metrics"]["macro_f1"]
    metrics["baseline_details"] = baseline_suite["heuristic"]["metrics"]
    metrics["baseline_suite"] = baseline_suite
    metrics["comparison"] = comparison
    metrics["train_prevalence"] = profile.prevalence
    metrics["train_majority"] = profile.majority

    output_path = Path(output_path) if output_path else report_dir / "evaluation.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Per-contract scores for every method, so that confidence intervals and paired tests can be
    # computed afterwards (see vsagnn.scripts.bootstrap) without re-running inference.
    pred_path = _write_predictions(
        output_path.with_name(output_path.stem + "_predictions.jsonl"),
        scored_ids,
        {v: torch.cat(targets[v]) for v in VULNERABILITY_TYPES},
        {v: torch.cat(masks[v]) for v in VULNERABILITY_TYPES},
        {v: torch.cat(preds[v]) for v in VULNERABILITY_TYPES},
        {b: {v: torch.cat(baseline_preds[b][v]) for v in VULNERABILITY_TYPES} for b in baseline_preds},
        trainable_logits,
    )
    logger.info("per-contract predictions written to %s", pred_path)

    summary = format_evaluation_summary(metrics)
    logger.info("evaluation complete on dataset=%s\n%s", effective_dataset, summary)
    print(summary)

    write_artifact_manifest(
        output_dir,
        config=cfg,
        seed=cfg["seed"],
        dataset_paths=[prepared["manifest_path"]],
        extra={"stage": "evaluate", "dataset": effective_dataset, "checkpoint": checkpoint_path},
    )


def _run_cross_dataset_evaluation(
    *,
    model,
    ckpt: dict,
    train_dataset: str,
    test_dataset: str,
    thresholds: dict[str, float],
    prepared_test: dict,
    cfg: dict,
    output_path: Path,
    output_dir: Path,
    logger,
) -> None:
    """Evaluate a checkpoint trained on one dataset against another dataset's test split.

    Thresholds are taken from the checkpoint's own training-dataset validation run
    (passed in as ``thresholds``), so no data from the test dataset contaminates the
    threshold selection.  Trainable baselines are omitted because fitting them on the
    test dataset's internal train split would not constitute a meaningful comparison.
    """
    if test_dataset != train_dataset:
        # The model saw nothing from this dataset, so every contract is a legitimate
        # held-out sample; restricting to its 20% "test" split would only shrink n.
        test_ds = ConcatDataset([prepared_test["datasets"][k] for k in ("train", "val", "test")])
    else:
        test_ds = prepared_test["datasets"]["test"]
    loader = DataLoader(test_ds, batch_size=32, shuffle=False)

    preds = {v: [] for v in VULNERABILITY_TYPES}
    targets = {v: [] for v in VULNERABILITY_TYPES}
    baseline_names = ["heuristic", "negative", "stable_random"]
    # majority baseline uses training-dataset prevalence stored in the checkpoint; when
    # a training BaselineProfile is not available we use the test-dataset profile.
    test_profile = build_baseline_profile(prepared_test["records"]["train"])
    baseline_preds = {name: {v: [] for v in VULNERABILITY_TYPES} for name in baseline_names}
    masks = {v: [] for v in VULNERABILITY_TYPES}
    scored_ids: list[str] = []  # contracts that actually have a graph, in loader order

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(cfg["device"])
            out, _ = model(batch)
            n_graphs = int(batch.num_graphs)
            sources = _as_list(getattr(batch, "source_code", ""), n_graphs)
            ids = _as_list(getattr(batch, "contract_id", ""), n_graphs)
            y = batch.y if batch.y.ndim > 1 else batch.y.unsqueeze(0)
            m = getattr(batch, "y_mask", None)
            m = torch.ones_like(y) if m is None else (m if m.ndim > 1 else m.unsqueeze(0))
            for i, v in enumerate(VULNERABILITY_TYPES):
                preds[v].append(out[v].detach().cpu().reshape(-1))
                targets[v].append(y[:, i].detach().cpu())
                masks[v].append(m[:, i].detach().cpu())
            for g in range(n_graphs):
                contract_id = str(ids[g] or "")
                scored_ids.append(contract_id)
                for baseline_name in baseline_names:
                    baseline_logits = _build_baseline_logits(
                        baseline_name,
                        source_code=sources[g] or "",
                        contract_id=contract_id,
                        profile=test_profile,
                        seed=cfg["seed"],
                    )
                    for v in VULNERABILITY_TYPES:
                        baseline_preds[baseline_name][v].append(baseline_logits[v].detach().cpu())

    # Per-class masks: uncertain (masked) labels are dropped from scoring for every method alike.
    keep = {v: torch.cat(masks[v]) > 0 for v in VULNERABILITY_TYPES}

    def _masked(d: dict[str, list[torch.Tensor]] | dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {v: (torch.cat(d[v]) if isinstance(d[v], list) else d[v])[keep[v]] for v in VULNERABILITY_TYPES}

    cat_targets = _masked(targets)
    excluded_classes = {v for v in VULNERABILITY_TYPES if cat_targets[v].sum() == 0}
    metrics = compute_metrics(
        _masked(preds),
        cat_targets,
        threshold=thresholds,
        excluded_classes=excluded_classes,
    )
    metrics["scored_contracts"] = len(scored_ids)

    baseline_suite: dict[str, dict] = {}
    comparison = []
    for baseline_name in baseline_names:
        baseline_metrics = compute_metrics(_masked(baseline_preds[baseline_name]), cat_targets, excluded_classes=excluded_classes)
        notes = {
            "heuristic": "Rule-based source-code scan",
            "negative": "Always predicts the clean class",
            "stable_random": "Deterministic prevalence-weighted random baseline (test-dataset prevalence)",
        }
        baseline_suite[baseline_name] = {"note": notes[baseline_name], "metrics": baseline_metrics}
        comparison.append(
            {
                "baseline": baseline_name,
                "macro_f1": baseline_metrics["macro_f1"],
                "delta_macro_f1": metrics["macro_f1"] - baseline_metrics["macro_f1"],
                "note": notes[baseline_name],
            }
        )

    metrics["evaluation_mode"] = "cross_dataset"
    metrics["train_dataset"] = train_dataset
    metrics["test_dataset"] = test_dataset
    metrics["selected_vulnerabilities"] = VULNERABILITY_TYPES
    metrics["sample_count"] = len(test_ds)
    metrics["thresholds"] = thresholds
    metrics["thresholds_source"] = f"validation split of training dataset ({train_dataset})"
    metrics["baseline_suite"] = baseline_suite
    metrics["comparison"] = comparison
    metrics["test_prevalence"] = test_profile.prevalence

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _write_predictions(
        output_path.with_name(output_path.stem + "_predictions.jsonl"),
        scored_ids,
        {v: torch.cat(targets[v]) for v in VULNERABILITY_TYPES},
        {v: torch.cat(masks[v]) for v in VULNERABILITY_TYPES},
        {v: torch.cat(preds[v]) for v in VULNERABILITY_TYPES},
        {b: {v: torch.cat(baseline_preds[b][v]) for v in VULNERABILITY_TYPES} for b in baseline_preds},
        {},
    )

    summary = format_evaluation_summary(metrics)
    logger.info(
        "cross-dataset evaluation complete train=%s test=%s output=%s\n%s",
        train_dataset,
        test_dataset,
        output_path,
        summary,
    )
    print(summary)

    write_artifact_manifest(
        output_dir,
        config=cfg,
        seed=cfg["seed"],
        dataset_paths=[prepared_test["manifest_path"]],
        extra={
            "stage": "evaluate_cross_dataset",
            "train_dataset": train_dataset,
            "test_dataset": test_dataset,
        },
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--test-dataset", default=None, dest="test_dataset",
                        help="Evaluate the checkpoint on a different dataset than the one it was trained on.")
    parser.add_argument("--output", default=None,
                        help="Override the output path for the cross-dataset report JSON.")
    parser.add_argument("--raw-path", default=None)
    parser.add_argument("--test-raw-path", default=None, dest="test_raw_path",
                        help="Raw path of the --test-dataset (defaults to the config's raw_paths entry or raw_dir/<name>).")
    parser.add_argument("--thresholds", default=None,
                        help="thresholds.json from an in-domain evaluation; skips rebuilding the training split for cross-dataset runs.")
    parser.add_argument("--allow-network", action="store_true")
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if str(cfg.get("device", "cpu")).lower() == "auto":
        cfg["device"] = "cpu"  # evaluation always runs on the CPU (cheap, and bit-for-bit reproducible)
    output_dir = Path(cfg["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("vsagnn.eval", log_file=str(output_dir / "eval.log"))
    dm = DatasetManager(cfg["paths"]["data_dir"])

    dataset_name = (args.dataset or cfg.get("data", {}).get("dataset", "smartbugs")).lower()
    effective_dataset = "demo" if (args.demo or dataset_name == "demo") else dataset_name

    if args.test_dataset is not None:
        # ------------------------------------------------------------------ #
        # Cross-dataset evaluation path                                       #
        # ------------------------------------------------------------------ #
        test_dataset_name = args.test_dataset.lower()

        # Derive train dataset from the checkpoint config (ground truth source).
        ckpt_raw = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        train_dataset_name = ckpt_raw["config"].get("data", {}).get("dataset", effective_dataset).lower()

        if args.thresholds:
            # Thresholds already tuned on the training dataset's validation split (thresholds.json
            # written by the in-domain evaluation): skips rebuilding the training split entirely.
            saved = json.loads(Path(args.thresholds).read_text(encoding="utf-8"))
            thresholds = {v: float(x) for v, x in (saved.get("thresholds") or saved).items()}
            model, ckpt = load_model(
                args.checkpoint,
                cfg["device"],
                GraphBuilder().output_dim,
                GraphBuilder().num_relations,
            )
            logger.info("using saved validation thresholds from %s", args.thresholds)
        else:
            # Prepare the training-dataset val split so we can compute thresholds on it.
            train_raw_path = _resolve_raw_path(cfg, train_dataset_name, args.raw_path if effective_dataset == train_dataset_name else None)
            if train_raw_path is None and train_dataset_name != "demo":
                raise FileNotFoundError(f"No raw path configured for training dataset '{train_dataset_name}'")
            prepared_train = dm.prepare_benchmark(
                train_dataset_name,
                train_raw_path,
                output_dir,
                test_ratio=cfg["data"]["test_ratio"],
                val_ratio=cfg["data"]["val_ratio"],
                seed=cfg["seed"],
                graph_builder=GraphBuilder(),
                frozen_split=cfg.get("data", {}).get("frozen_split"),
                allow_network=args.allow_network,
            )

            # Load model using the training dataset's feature dimensions.
            sample_train = prepared_train["datasets"]["val"][0]
            model, ckpt = load_model(
                args.checkpoint,
                cfg["device"],
                sample_train.x.size(1),
                GraphBuilder().num_relations,
            )

            # Tune thresholds on the training dataset's validation split.
            val_preds, val_targets = _collect_model_outputs(
                model, prepared_train["datasets"]["val"], device=cfg["device"]
            )
            thresholds = tune_thresholds(val_preds, val_targets)

        # Prepare the test dataset.
        test_raw_path = _resolve_raw_path(cfg, test_dataset_name, args.test_raw_path)
        if test_raw_path is None:
            raise FileNotFoundError(f"No raw path configured for test dataset '{test_dataset_name}'")
        prepared_test = dm.prepare_benchmark(
            test_dataset_name,
            test_raw_path,
            output_dir,
            test_ratio=cfg["data"]["test_ratio"],
            val_ratio=cfg["data"]["val_ratio"],
            seed=cfg["seed"],
            graph_builder=GraphBuilder(),
            frozen_split=cfg.get("data", {}).get("frozen_split"),
            allow_network=args.allow_network,
        )

        report_dir = Path(cfg["paths"]["report_dir"])
        if args.output:
            cross_output_path = Path(args.output)
        else:
            cross_output_path = report_dir / f"cross_dataset_{train_dataset_name}_to_{test_dataset_name}.json"

        _run_cross_dataset_evaluation(
            model=model,
            ckpt=ckpt,
            train_dataset=train_dataset_name,
            test_dataset=test_dataset_name,
            thresholds=thresholds,
            prepared_test=prepared_test,
            cfg=cfg,
            output_path=cross_output_path,
            output_dir=output_dir,
            logger=logger,
        )
        return

    # ---------------------------------------------------------------------- #
    # Standard (same-dataset) evaluation path                                #
    # ---------------------------------------------------------------------- #
    raw_path = (
        Path(cfg["paths"]["data_dir"]) / "demo"
        if effective_dataset == "demo"
        else _resolve_raw_path(cfg, dataset_name, args.raw_path)
    )
    if raw_path is None and effective_dataset != "demo":
        raise FileNotFoundError(f"No raw path configured for dataset '{dataset_name}'")

    prepared = dm.prepare_benchmark(
        effective_dataset,
        raw_path,
        output_dir,
        test_ratio=cfg["data"]["test_ratio"],
        val_ratio=cfg["data"]["val_ratio"],
        seed=cfg["seed"],
        graph_builder=GraphBuilder(),
        frozen_split=cfg.get("data", {}).get("frozen_split"),
        allow_network=args.allow_network,
    )

    sample = prepared["datasets"]["test"][0]
    model, ckpt = load_model(args.checkpoint, cfg["device"], sample.x.size(1), GraphBuilder().num_relations)
    report_dir = Path(cfg["paths"]["report_dir"])

    _run_standard_evaluation(
        model=model,
        ckpt=ckpt,
        prepared=prepared,
        cfg=cfg,
        effective_dataset=effective_dataset,
        report_dir=report_dir,
        output_dir=output_dir,
        checkpoint_path=args.checkpoint,
        logger=logger,
        output_path=Path(args.output) if args.output else None,
    )


if __name__ == "__main__":
    main()
