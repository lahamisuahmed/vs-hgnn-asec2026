from __future__ import annotations

import json
import shutil
import sys
import zipfile
from pathlib import Path

import pytest

from vsagnn.data.benchmarks import load_smartbugs_records
from vsagnn.data.fetch import _safe_extract, download_benchmark_dataset
from vsagnn.scripts.fetch_datasets import main as fetch_main


def _make_zip(zip_path: Path, entries: dict[str, str]) -> Path:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
    return zip_path


def test_safe_extract_rejects_path_traversal(tmp_path):
    archive_path = _make_zip(
        tmp_path / "bad.zip",
        {
            "../evil.sol": "pragma solidity ^0.8.19; contract Evil {}",
        },
    )
    with zipfile.ZipFile(archive_path, "r") as zipf:
        with pytest.raises(RuntimeError):
            _safe_extract(zipf, tmp_path / "target")


def test_download_benchmark_dataset_normalizes_manifest(tmp_path, monkeypatch):
    archive_path = _make_zip(
        tmp_path / "smartbugs.zip",
        {
            "smartbugs-master/samples/clean.sol": "pragma solidity ^0.8.19; contract Clean {}",
            "smartbugs-master/samples/bug.sol": "pragma solidity ^0.8.19; contract Bug {}",
            "smartbugs-master/samples/vulnerabilities.json": json.dumps(
                [
                    {
                        "name": "bug.sol",
                        "vulnerabilities": [{"category": "reentrancy"}],
                    }
                ]
            ),
        },
    )

    def fake_download(url: str, dest: Path, *, overwrite: bool = False) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(archive_path, dest)
        return dest

    monkeypatch.setattr("vsagnn.data.fetch._download_zip", fake_download)

    summary = download_benchmark_dataset("smartbugs", tmp_path / "raw", force=True)
    manifest_path = Path(summary["manifest"])
    assert manifest_path.exists()

    records = load_smartbugs_records(tmp_path / "raw" / "smartbugs")
    assert len(records) == 2
    assert any(not any(record.labels.values()) for record in records)
    assert any(record.labels["reentrancy"] == 1 for record in records)

    cached = download_benchmark_dataset("smartbugs", tmp_path / "raw")
    assert cached["status"] == "cached"


def test_fetch_cli_writes_summary_file(tmp_path, monkeypatch):
    archive_path = _make_zip(
        tmp_path / "solidifi.zip",
        {
            "SolidiFI-master/clean.sol": "pragma solidity ^0.8.19; contract Clean {}",
            "SolidiFI-master/overflow.sol": "pragma solidity ^0.8.19; contract Overflow {}",
        },
    )

    def fake_download(url: str, dest: Path, *, overwrite: bool = False) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(archive_path, dest)
        return dest

    monkeypatch.setattr("vsagnn.data.fetch._download_zip", fake_download)

    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "paths:",
                f"  output_dir: {tmp_path.as_posix()}/out",
                f"  raw_dir: {tmp_path.as_posix()}/raw",
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(sys, "argv", ["vsagnn-fetch", "--config", str(config_path), "--datasets", "solidifi", "--force"])
    fetch_main()

    summary_path = tmp_path / "out" / "dataset_downloads.json"
    assert summary_path.exists()
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload[0]["dataset"] == "solidifi"
    assert Path(payload[0]["manifest"]).exists()
