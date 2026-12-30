from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from ..data.graph_builder import GraphBuilder
from ..data.benchmarks import load_etherscan_records
from ..data.types import ContractRecord
from ..live.baselines import HeuristicBaseline
from ..live.etherscan import resolve_verified_source
from ..models.vsagnn import VSAGNN
from ..utils.config import load_config


def _resolve_raw_path(cfg: dict, explicit: str | None) -> str | None:
    if explicit:
        return explicit
    raw_paths = cfg.get("data", {}).get("raw_paths", {})
    if isinstance(raw_paths, dict):
        value = raw_paths.get("etherscan")
        if value:
            return value
    raw_dir = cfg.get("paths", {}).get("raw_dir")
    if raw_dir:
        return str(Path(raw_dir) / "etherscan")
    return None


def _is_offline_etherscan_hit(raw_path: str | None, address: str) -> bool:
    if not raw_path:
        return False
    records = load_etherscan_records(raw_path)
    normalized = address.strip().lower()
    for record in records:
        if normalized in {
            record.contract_id.lower(),
            (record.source_path or "").lower(),
            str(record.metadata.get("address", "")).lower(),
            str(record.metadata.get("contract_address", "")).lower(),
        }:
            return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--source", help="path to Solidity file")
    parser.add_argument("--address", help="Etherscan contract address")
    parser.add_argument("--raw-path", default=None, help="path to an offline etherscan manifest or directory")
    parser.add_argument("--allow-network", action="store_true")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", default="artifacts/reports/live_test.json")
    args = parser.parse_args()
    cfg = load_config(args.config)
    ckpt = torch.load(args.checkpoint, map_location=cfg["device"], weights_only=False)
    builder = GraphBuilder()
    model = VSAGNN(in_dim=builder.output_dim, hidden_dim=cfg["model"]["hidden_dim"], num_layers=cfg["model"]["num_layers"], num_relations=builder.num_relations, dropout=cfg["model"]["dropout"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    raw_path = _resolve_raw_path(cfg, args.raw_path)
    if args.address:
        source = resolve_verified_source(args.address, raw_path=raw_path, allow_network=args.allow_network, api_key=args.api_key)
        contract_id = args.address
        source_mode = "etherscan_offline" if _is_offline_etherscan_hit(raw_path, args.address) else "etherscan_network"
    elif args.source:
        source = Path(args.source).read_text(encoding="utf-8")
        contract_id = Path(args.source).stem
        source_mode = "source_file"
    else:
        raise SystemExit("provide --source or --address")
    record = ContractRecord(contract_id=contract_id, source_code=source, labels={})
    data = GraphBuilder().build(record)
    pred = model.predict(data)
    baseline = HeuristicBaseline().analyze(source)
    result = {
        "predictions": pred,
        "baseline": baseline,
        "contract_id": contract_id,
        "source_mode": source_mode,
        "validation_steps": [
            "resolved source from local file" if source_mode == "source_file" else "resolved source from offline etherscan manifest" if source_mode == "etherscan_offline" else "fetched verified source from Etherscan API",
            "built graph and executed model inference",
            "ran heuristic baseline for comparison",
        ],
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
