from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import requests

from ..data.benchmarks import load_etherscan_records


def _match_record_source(records, address: str) -> str | None:
    normalized = address.strip().lower()
    for record in records:
        candidates = {
            record.contract_id.lower(),
            (record.source_path or "").lower(),
            str(record.metadata.get("address", "")).lower(),
            str(record.metadata.get("contract_address", "")).lower(),
        }
        if normalized in candidates:
            return record.source_code
    return None


def resolve_verified_source(
    address: str,
    *,
    raw_path: str | Path | None = None,
    allow_network: bool = False,
    api_key: Optional[str] = None,
) -> str:
    if raw_path is not None:
        records = load_etherscan_records(raw_path)
        matched = _match_record_source(records, address)
        if matched:
            return matched
    if not allow_network:
        raise FileNotFoundError(
            f"No offline Etherscan source found for '{address}'. Provide --raw-path with a manifest or use --allow-network."
        )
    return fetch_verified_source(address, api_key=api_key)


def fetch_verified_source(address: str, api_key: Optional[str] = None) -> str:
    api_key = api_key or os.environ.get("ETHERSCAN_API_KEY")
    if not api_key:
        raise ValueError("ETHERSCAN_API_KEY is required")
    resp = requests.get(
        "https://api.etherscan.io/api",
        params={
            "module": "contract",
            "action": "getsourcecode",
            "address": address,
            "apikey": api_key,
        },
        timeout=30,
    )
    data = resp.json()
    if data.get("status") != "1" or not data.get("result"):
        raise RuntimeError("Failed to fetch verified source")
    return data["result"][0].get("SourceCode", "")
