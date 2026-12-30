from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from ..data.dataset import DatasetManager
from ..data.graph_builder import GraphBuilder
from ..models.vsagnn import RGCNMeanPoolingAblation, RGCNSharedAttentionAblation, VSHGNN
from ..training.trainer import Trainer
from ..utils.artifacts import write_artifact_manifest
from ..utils.config import load_config
from ..utils.logging import setup_logger


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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


def resolve_device(requested: str) -> str:
    """'auto' picks an NVIDIA GPU (CUDA) if there is one, else Apple's MPS backend when it is
    usable for this model, else CPU. For MPS a one-batch trial guards against unsupported
    kernels; failures fall back to CPU."""
    req = str(requested or "cpu").lower()
    if req != "auto":
        return req
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def build_model(variant: str, *, in_dim: int, cfg: dict, num_relations: int):
    common = {
        "in_dim": in_dim,
        "hidden_dim": cfg["model"]["hidden_dim"],
        "num_layers": cfg["model"]["num_layers"],
        "num_relations": num_relations,
        "dropout": cfg["model"]["dropout"],
    }
    if variant == "base_gnn":
        return RGCNMeanPoolingAblation(**common)
    if variant == "base_gnn_matched":              # mean pooling with the two-layer heads of VSHGNN (Sept 2026 controls)
        return RGCNMeanPoolingAblation(**common, head_type="mlp")
    if variant == "shared_attention":
        return RGCNSharedAttentionAblation(**common, num_heads=cfg["model"].get("num_heads", 4))
    if variant == "shared_attention_matched":      # one shared module, parameter-matched to the eight modules of VSHGNN
        return RGCNSharedAttentionAblation(**common, num_heads=cfg["model"].get("matched_num_heads", 32), score_dim=cfg["model"].get("matched_score_dim", 896), head_type="mlp")
    if variant == "vshgnn":
        gen_dim = 6 if cfg["model"].get("generation_feature", False) else 0
        return VSHGNN(**common, num_heads=cfg["model"].get("num_heads", 4), gen_dim=gen_dim)
    raise ValueError(f"Unknown model variant '{variant}'")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--raw-path", default=None)
    parser.add_argument("--allow-network", action="store_true")
    parser.add_argument(
        "--model-variant",
        choices=["vshgnn", "base_gnn", "shared_attention", "shared_attention_matched", "base_gnn_matched"],
        default=None,
        help="train the full VS-HGNN, the mean-pooling or shared-attention ablation, or their parameter-matched controls",
    )
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    # ``training.init_seed`` (optional) seeds the initialisation and the batch order only; ``seed`` still decides the
    # split, so that the same split can be trained more than once (noise floor of the settings search, Oct 2026).
    set_seed(int(cfg.get("training", {}).get("init_seed", cfg["seed"])))
    output_dir = Path(cfg["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("vsagnn.train", log_file=str(output_dir / "train.log"))
    dm = DatasetManager(cfg["paths"]["data_dir"])
    dataset_name = (args.dataset or cfg.get("data", {}).get("dataset", "smartbugs")).lower()
    effective_dataset = "demo" if (args.demo or dataset_name == "demo") else dataset_name
    cfg.setdefault("data", {})["dataset"] = effective_dataset  # recorded in the checkpoint; evaluate.py reads it
    raw_path = Path(cfg["paths"]["data_dir"]) / "demo" if effective_dataset == "demo" else _resolve_raw_path(cfg, dataset_name, args.raw_path)
    if raw_path is None and effective_dataset != "demo":
        raise FileNotFoundError(f"No raw path configured for dataset '{dataset_name}'")
    builder = GraphBuilder()
    prepared = dm.prepare_benchmark(
        effective_dataset,
        raw_path,
        output_dir,
        test_ratio=cfg["data"]["test_ratio"],
        val_ratio=cfg["data"]["val_ratio"],
        seed=cfg["seed"],
        graph_builder=builder,
        frozen_split=cfg.get("data", {}).get("frozen_split"),
        allow_network=args.allow_network,
    )

    train_ds = prepared["datasets"]["train"]
    val_ds = prepared["datasets"]["val"]
    # Proxy-budget searches (GA / random search) train on a random subset of the splits.
    if cfg["data"].get("train_limit"):
        train_ds.subsample(int(cfg["data"]["train_limit"]), seed=int(cfg["seed"]))
    if cfg["data"].get("val_limit"):
        val_ds.subsample(int(cfg["data"]["val_limit"]), seed=int(cfg["seed"]))
    sample = train_ds[0]
    variant = args.model_variant or cfg.get("model", {}).get("variant", "vshgnn")
    cfg.setdefault("model", {})["variant"] = variant
    model = build_model(
        variant,
        in_dim=sample.x.size(1),
        cfg=cfg,
        num_relations=builder.num_relations,
    )
    # Training-speed options (Sept 2026, see PROGRESS.md): tensor-only graph loading and
    # background loader workers; both leave the model and the optimisation unchanged.
    if cfg["data"].get("slim_graphs", False):
        train_ds.slim = True
        val_ds.slim = True
    cfg["device"] = resolve_device(cfg.get("device", "cpu"))
    if cfg["device"] == "mps":
        try:
            from torch_geometric.loader import DataLoader as _DL
            trial = next(iter(_DL([train_ds[i] for i in range(min(4, len(train_ds)))], batch_size=4))).to("mps")
            m = model.to("mps"); out, _ = m(trial)
            sum(o.float().sum() for o in out.values()).backward(); m.zero_grad(set_to_none=True)
        except Exception as exc:  # unsupported kernel on this torch build: use the CPU
            logger.warning("MPS trial batch failed (%s); falling back to CPU", str(exc)[:200])
            model = model.to("cpu"); cfg["device"] = "cpu"
    logger.info("device=%s slim_graphs=%s num_workers=%s loss=%s balanced_sampling=%s", cfg["device"], cfg["data"].get("slim_graphs", False),
                cfg["data"].get("num_workers", 0), cfg["training"].get("loss", {}), cfg["training"].get("balanced_sampling", {}))
    init_from = cfg["training"].get("init_from")
    if init_from:
        # Fine-tuning: start from another run's weights (a fresh optimizer and scheduler).
        # Heads whose input grew by the generation feature keep their trained weights on the
        # original inputs and start with zero weights on the new inputs, so the fine-tuned
        # model equals the source model at step 0.
        state = torch.load(init_from, map_location="cpu", weights_only=False)["model_state_dict"]
        own = model.state_dict(); loaded, widened, skipped = 0, 0, 0
        for k, v in state.items():
            if k not in own:
                skipped += 1; continue
            if own[k].shape == v.shape:
                own[k] = v.to(own[k].dtype); loaded += 1
            elif own[k].dim() == 2 and own[k].shape[0] == v.shape[0] and own[k].shape[1] > v.shape[1]:
                w = torch.zeros_like(own[k]); w[:, : v.shape[1]] = v; own[k] = w; widened += 1
            else:
                skipped += 1
        model.load_state_dict(own)
        logger.info("init_from %s: %d tensors loaded, %d widened for the generation feature, %d skipped", init_from, loaded, widened, skipped)
    trainer = Trainer(model, train_ds, val_ds, cfg, device=cfg["device"])
    if getattr(trainer, "sampling_weight_summary", None) is None and cfg["training"].get("balanced_sampling", {}).get("enabled"):
        trainer._balanced_sampling_weights(train_ds)
    if getattr(trainer, "sampling_weight_summary", None):
        logger.info("balanced sampling draw multipliers: %s", trainer.sampling_weight_summary)
    history = trainer.fit(cfg["training"]["epochs"])
    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    write_artifact_manifest(
        output_dir,
        config=cfg,
        seed=cfg["seed"],
        dataset_paths=[prepared["manifest_path"]],
        extra={"stage": "train", "dataset": effective_dataset, "checkpoint": str(Path(cfg["paths"]["checkpoint_dir"]) / "best.pt")},
    )
    logger.info("training complete on dataset=%s", effective_dataset)


if __name__ == "__main__":
    main()
