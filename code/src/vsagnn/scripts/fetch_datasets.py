from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..data.fetch import download_benchmark_dataset
from ..utils.config import load_config
from ..utils.logging import setup_logger


def main():
    parser = argparse.ArgumentParser(description="Download and normalize benchmark datasets")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--raw-root", default=None, help="Override the configured raw dataset directory")
    parser.add_argument("--datasets", nargs="+", default=["smartbugs", "solidifi"], help="Datasets to fetch")
    parser.add_argument("--force", action="store_true", help="Redownload and rebuild manifests")
    parser.add_argument(
        "--archive-url",
        action="append",
        default=[],
        metavar="DATASET=URL",
        help="Override the download URL for one dataset; repeatable",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger = setup_logger("vsagnn.fetch", log_file=str(Path(cfg["paths"]["output_dir"]) / "fetch.log"))
    raw_root = Path(args.raw_root or cfg["paths"]["raw_dir"])
    raw_root.mkdir(parents=True, exist_ok=True)

    archive_urls = {}
    for item in args.archive_url:
        if "=" not in item:
            raise ValueError(f"Invalid --archive-url value '{item}'. Expected DATASET=URL")
        dataset, url = item.split("=", 1)
        archive_urls[dataset.strip().lower()] = url.strip()

    summaries = []
    for dataset in args.datasets:
        summary = download_benchmark_dataset(dataset, raw_root, force=args.force, archive_urls=archive_urls)
        summaries.append(summary)
        logger.info("%s", summary)

    summary_path = Path(cfg["paths"]["output_dir"]) / "dataset_downloads.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(summary_path)


if __name__ == "__main__":
    main()
