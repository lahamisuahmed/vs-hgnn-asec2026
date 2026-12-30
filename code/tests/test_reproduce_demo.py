from __future__ import annotations

import json
import shutil
from pathlib import Path

from vsagnn.scripts.prepare_data import main as prepare_main


def test_demo_prepare_pipeline_runs_without_benchmark_downloads(tmp_path, monkeypatch):
    demo_src = Path(__file__).resolve().parents[1] / "data" / "demo"
    demo_dst = tmp_path / "data" / "demo"
    shutil.copytree(demo_src, demo_dst)
    config = tmp_path / "config.yaml"
    config.write_text(
        "\n".join(
            [
                "seed: 42",
                "device: cpu",
                "paths:",
                f"  data_dir: {tmp_path.as_posix()}/data",
                f"  raw_dir: {tmp_path.as_posix()}/data/raw",
                f"  output_dir: {tmp_path.as_posix()}/artifacts",
                f"  checkpoint_dir: {tmp_path.as_posix()}/artifacts/checkpoints",
                f"  report_dir: {tmp_path.as_posix()}/artifacts/reports",
                "data:",
                "  dataset: demo",
                "  batch_size: 2",
                "  test_ratio: 0.25",
                "  val_ratio: 0.25",
                "model:",
                "  hidden_dim: 16",
                "  num_layers: 1",
                "  num_heads: 2",
                "  dropout: 0.0",
                "training:",
                "  epochs: 1",
                "  lr: 0.001",
                "  weight_decay: 0.0",
                "  patience: 1",
            ]
        ),
        encoding="utf-8",
    )

    from vsagnn.data import graph_builder as gb

    monkeypatch.setattr(gb, "choose_compiler_version", lambda source_code, default="0.8.19": "0.8.19")
    monkeypatch.setattr(
        gb,
        "compile_ast",
        lambda source_code, version: {
            "nodeType": "SourceUnit",
            "src": f"0:{len(source_code)}:0",
            "nodes": [{"nodeType": "ContractDefinition", "name": "C", "src": "0:1:0", "nodes": []}],
        },
    )
    monkeypatch.setattr("sys.argv", ["vsagnn-prepare", "--config", str(config), "--demo"])
    prepare_main()

    prepared = tmp_path / "artifacts" / "prepared_datasets.json"
    manifest = tmp_path / "artifacts" / "artifact_manifest.json"
    assert prepared.exists()
    assert manifest.exists()
    payload = json.loads(prepared.read_text(encoding="utf-8"))
    assert payload[0]["dataset_name"] == "demo"
