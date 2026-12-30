from __future__ import annotations

import csv
import json
from pathlib import Path

from vsagnn.data.benchmarks import load_solidifi_records
from vsagnn.data.dataset import DatasetManager
from vsagnn.data.validation import validate_benchmark_dataset
from vsagnn.scripts.validate_benchmarks import main as validate_main


def _write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def test_validate_benchmark_dataset_is_deterministic(tmp_path):
    raw_dir = tmp_path / "raw" / "smartbugs"
    rows = [
        {"contract_id": f"clean_{i}", "source_code": f"pragma solidity ^0.8.19; contract C{i} {{}}", "vulnerability_type": "clean"}
        for i in range(4)
    ] + [
        {"contract_id": "re_1", "source_code": "pragma solidity ^0.8.19; contract R {}", "vulnerability_type": "reentrancy"},
        {"contract_id": "uc_1", "source_code": "pragma solidity ^0.8.19; contract U {}", "vulnerability_type": "unchecked_call"},
    ]
    _write_manifest(raw_dir / "manifest.csv", rows)

    manager = DatasetManager(tmp_path / "workspace")
    result = validate_benchmark_dataset(
        manager,
        "smartbugs",
        raw_dir,
        test_ratio=0.2,
        val_ratio=0.2,
        seed=13,
    )
    assert result["summary"]["record_count"] == 6
    assert result["summary"]["clean_count"] == 4
    assert result["split"]["deterministic"] is True
    assert result["duplicate_contract_ids"] is False
    assert result["duplicate_source_hashes"] is False


def test_validate_cli_writes_report(tmp_path, monkeypatch):
    raw_dir = tmp_path / "raw" / "solidifi"
    rows = [
        {"contract_id": "clean_1", "source_code": "pragma solidity ^0.8.19; contract A {}", "vulnerability_type": "clean"},
        {"contract_id": "ov_1", "source_code": "pragma solidity ^0.8.19; contract B {}", "vulnerability_type": "overflow"},
        {"contract_id": "re_1", "source_code": "pragma solidity ^0.8.19; contract C {}", "vulnerability_type": "reentrancy"},
        {"contract_id": "ts_1", "source_code": "pragma solidity ^0.8.19; contract D {}", "vulnerability_type": "timestamp"},
    ]
    _write_manifest(raw_dir / "manifest.csv", rows)

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "seed: 42",
                "paths:",
                f"  data_dir: {tmp_path.as_posix()}/workspace",
                f"  output_dir: {tmp_path.as_posix()}/out",
                f"  raw_dir: {tmp_path.as_posix()}/raw",
                "data:",
                "  test_ratio: 0.2",
                "  val_ratio: 0.2",
                "  raw_paths:",
                f"    solidifi: {raw_dir.as_posix()}",
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "sys.argv",
        ["vsagnn-validate", "--config", str(config_path), "--dataset", "solidifi"],
    )
    validate_main()

    report_path = tmp_path / "out" / "benchmark_validation.json"
    assert report_path.exists()
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert payload[0]["dataset_name"] == "solidifi"
    assert payload[0]["split"]["deterministic"] is True


def test_solidifi_loader_deduplicates_repeated_source_hashes(tmp_path):
    raw_dir = tmp_path / "raw" / "solidifi"
    rows = [
        {"contract_id": "a_1", "source_code": "pragma solidity ^0.8.19; contract A {}", "vulnerability_type": "reentrancy"},
        {"contract_id": "a_2", "source_code": "pragma solidity ^0.8.19; contract A {}", "vulnerability_type": "reentrancy"},
        {"contract_id": "b_1", "source_code": "pragma solidity ^0.8.19; contract B {}", "vulnerability_type": "overflow"},
    ]
    _write_manifest(raw_dir / "manifest.csv", rows)

    records = load_solidifi_records(raw_dir)
    assert len(records) == 2
    assert any(record.metadata.get("duplicate_contract_ids") for record in records)
