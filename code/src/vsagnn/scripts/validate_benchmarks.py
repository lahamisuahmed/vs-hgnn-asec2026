from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..data.dataset import DatasetManager
from ..data.validation import validate_benchmark_dataset, write_validation_report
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


def main():
    parser = argparse.ArgumentParser(description="Validate benchmark ingestion, labels, and deterministic splits")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--dataset", default="smartbugs,solidifi", help="Comma-separated dataset names or 'all'")
    parser.add_argument("--raw-path", default=None, help="Override the configured raw dataset path")
    parser.add_argument("--output-dir", default=None, help="Override the configured output directory")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--test-ratio", type=float, default=None)
    parser.add_argument("--val-ratio", type=float, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    output_dir = Path(args.output_dir or cfg["paths"]["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger("vsagnn.validate", log_file=str(output_dir / "validate.log"))
    seed = args.seed if args.seed is not None else cfg["seed"]
    test_ratio = args.test_ratio if args.test_ratio is not None else cfg["data"]["test_ratio"]
    val_ratio = args.val_ratio if args.val_ratio is not None else cfg["data"]["val_ratio"]

    requested = args.dataset.strip().lower()
    dataset_names = ["smartbugs", "solidifi", "messiq", "etherscan"] if requested == "all" else [name.strip() for name in requested.split(",") if name.strip()]

    manager = DatasetManager(cfg["paths"]["data_dir"])
    results = []
    for dataset_name in dataset_names:
        raw_path = _resolve_raw_path(cfg, dataset_name, args.raw_path)
        if raw_path is None:
            logger.warning("Skipping %s because no raw path could be resolved", dataset_name)
            continue
        try:
            result = validate_benchmark_dataset(
                manager,
                dataset_name,
                raw_path,
                test_ratio=test_ratio,
                val_ratio=val_ratio,
                seed=seed,
            )
        except FileNotFoundError as exc:
            logger.warning("%s", exc)
            continue
        results.append(result)
        logger.info(
            "validated %s: records=%d clean=%d vulnerable=%d",
            dataset_name,
            result["summary"]["record_count"],
            result["summary"]["clean_count"],
            result["summary"]["vulnerable_count"],
        )

    report_path = output_dir / "benchmark_validation.json"
    write_validation_report(results, report_path)
    print(report_path)


if __name__ == "__main__":
    main()
