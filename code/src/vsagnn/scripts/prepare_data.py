from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..data.dataset import DatasetManager
from ..data.graph_builder import GraphBuilder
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
    default_raw_dir = cfg.get("paths", {}).get("raw_dir")
    if default_raw_dir:
        return str(Path(default_raw_dir) / dataset_name)
    return None


def _prepare_single_dataset(cfg: dict, logger, dataset_name: str, raw_path: str | None, output_dir: Path, seed: int, test_ratio: float, val_ratio: float, allow_network: bool) -> dict | None:
    dm = DatasetManager(cfg["paths"]["data_dir"])
    try:
        prepared = dm.prepare_benchmark(
            dataset_name,
            raw_path,
            output_dir,
            test_ratio=test_ratio,
            val_ratio=val_ratio,
            seed=seed,
            graph_builder=GraphBuilder(),
            frozen_split=cfg.get("data", {}).get("frozen_split"),
            allow_network=allow_network,
        )
    except FileNotFoundError as exc:
        logger.warning("%s", exc)
        return None
    records = prepared["records"]
    logger.info(
        "prepared %s: train=%d val=%d test=%d manifest=%s",
        dataset_name,
        len(records["train"]),
        len(records["val"]),
        len(records["test"]),
        prepared["manifest_path"],
    )
    return {
        "dataset_name": dataset_name,
        "manifest_path": str(prepared["manifest_path"]),
        "splits": {k: len(v) for k, v in records.items()},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--dataset", default=None, help="smartbugs, solidifi, messiq, etherscan, demo, or all")
    parser.add_argument("--raw-path", default=None, help="override the configured raw dataset path")
    parser.add_argument("--output-dir", default=None, help="override the configured output directory")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--test-ratio", type=float, default=None)
    parser.add_argument("--val-ratio", type=float, default=None)
    parser.add_argument("--allow-network", action="store_true")
    parser.add_argument("--demo", action="store_true", help="offline smoke test on the four bundled contracts in data/demo")
    args = parser.parse_args()

    cfg = load_config(args.config)
    output_dir = Path(args.output_dir or cfg["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("vsagnn.prepare", log_file=str(output_dir / "prepare.log"))
    seed = args.seed if args.seed is not None else cfg["seed"]
    test_ratio = args.test_ratio if args.test_ratio is not None else cfg["data"]["test_ratio"]
    val_ratio = args.val_ratio if args.val_ratio is not None else cfg["data"]["val_ratio"]

    requested = "demo" if args.demo else (args.dataset or cfg.get("data", {}).get("dataset", "smartbugs"))
    dataset_names = [name.strip().lower() for name in requested.split(",")] if requested != "all" else ["smartbugs", "solidifi", "messiq", "etherscan"]
    results = []
    for dataset_name in dataset_names:
        raw_path = _resolve_raw_path(cfg, dataset_name, args.raw_path)
        prepared = _prepare_single_dataset(
            cfg,
            logger,
            dataset_name,
            raw_path,
            output_dir,
            seed,
            test_ratio,
            val_ratio,
            args.allow_network,
        )
        if prepared:
            results.append(prepared)

    summary_path = output_dir / "prepared_datasets.json"
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_artifact_manifest(
        output_dir,
        config=cfg,
        seed=seed,
        dataset_paths=[item["manifest_path"] for item in results],
        extra={"stage": "prepare", "datasets": [item["dataset_name"] for item in results]},
    )
    logger.info("prepared dataset summary written to %s", summary_path)


if __name__ == "__main__":
    main()
