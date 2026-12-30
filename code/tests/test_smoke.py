from __future__ import annotations

import csv
import json
from pathlib import Path

from vsagnn.data.benchmarks import load_etherscan_records, load_messiq_records
from vsagnn.data.dataset import ContractDataset, DatasetManager
from vsagnn.data.graph_builder import GraphBuilder


def _write_csv_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _stub_compiler(monkeypatch):
    from vsagnn.data import graph_builder as gb

    monkeypatch.setattr(gb, "choose_compiler_version", lambda source_code, default="0.8.19": "0.8.19")
    monkeypatch.setattr(
        gb,
        "compile_ast",
        lambda source_code, version: {
            "nodeType": "SourceUnit",
            "nodes": [
                {
                    "nodeType": "ContractDefinition",
                    "name": "C",
                    "nodes": [
                        {
                            "nodeType": "FunctionDefinition",
                            "name": "f",
                            "body": {"nodeType": "Block", "statements": []},
                        }
                    ],
                }
            ],
        },
    )


def test_smartbugs_loader_and_deterministic_split(tmp_path, monkeypatch):
    raw_dir = tmp_path / "raw" / "smartbugs"
    rows = [
        {"contract_id": "clean_1", "source_code": "pragma solidity ^0.8.19; contract A {}", "vulnerability_type": "clean"},
        {"contract_id": "re_1", "source_code": "pragma solidity ^0.8.19; contract B {}", "vulnerability_type": "reentrancy"},
        {"contract_id": "ts_1", "source_code": "pragma solidity ^0.8.19; contract C {}", "vulnerability_type": "timestamp"},
        {"contract_id": "dc_1", "source_code": "pragma solidity ^0.8.19; contract D {}", "vulnerability_type": "delegatecall"},
        {"contract_id": "ac_1", "source_code": "pragma solidity ^0.8.19; contract E {}", "vulnerability_type": "access_control"},
        {"contract_id": "uc_1", "source_code": "pragma solidity ^0.8.19; contract F {}", "vulnerability_type": "unchecked_call"},
    ]
    _write_csv_manifest(raw_dir / "manifest.csv", rows)

    dm = DatasetManager(tmp_path / "workspace")
    records = dm.load_records("smartbugs", raw_dir)
    assert len(records) == 6
    assert any(not any(record.labels.values()) for record in records)
    assert any(record.labels["reentrancy"] == 1 for record in records)

    split1 = dm.split_records(records, seed=7)
    split2 = dm.split_records(records, seed=7)
    assert [[r.contract_id for r in split] for split in split1] == [[r.contract_id for r in split] for split in split2]

    train, val, test = split1
    assert set(r.contract_id for r in train).isdisjoint(r.contract_id for r in val)
    assert set(r.contract_id for r in train).isdisjoint(r.contract_id for r in test)
    assert set(r.contract_id for r in val).isdisjoint(r.contract_id for r in test)


def test_dataset_cache_and_metadata(tmp_path, monkeypatch):
    _stub_compiler(monkeypatch)
    raw_dir = tmp_path / "raw" / "solidifi"
    rows = [
        {"contract_id": "clean_1", "source_code": "pragma solidity ^0.8.19; contract A {}", "vulnerability_type": "clean"},
        {"contract_id": "re_1", "source_code": "pragma solidity ^0.8.19; contract B {}", "vulnerability_type": "reentrancy"},
        {"contract_id": "ts_1", "source_code": "pragma solidity ^0.8.19; contract C {}", "vulnerability_type": "timestamp"},
        {"contract_id": "dc_1", "source_code": "pragma solidity ^0.8.19; contract D {}", "vulnerability_type": "delegatecall"},
    ]
    _write_csv_manifest(raw_dir / "manifest.csv", rows)

    dm = DatasetManager(tmp_path / "workspace")
    records = dm.load_records("solidifi", raw_dir)
    train, val, test = dm.split_records(records, seed=11)
    train_ds = ContractDataset(tmp_path / "cache" / "train", train, GraphBuilder(), dataset_name="solidifi", split_name="train")
    first = train_ds[0]
    assert first.dataset_name == "solidifi"
    assert json.loads(first.record_metadata)["dataset_name"] == "solidifi"
    assert Path(train_ds.processed_paths[0]).exists()

    train_ds_again = ContractDataset(tmp_path / "cache" / "train", train, GraphBuilder(), dataset_name="solidifi", split_name="train")
    assert train_ds.processed_paths == train_ds_again.processed_paths
    assert train_ds_again[0].contract_id == first.contract_id


def test_optional_loaders_are_safe_offline(tmp_path):
    assert load_messiq_records(tmp_path / "missing") == []
    assert load_etherscan_records(tmp_path / "missing") == []
