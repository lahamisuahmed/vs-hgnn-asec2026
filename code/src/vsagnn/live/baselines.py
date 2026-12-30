from __future__ import annotations

from typing import Dict


class HeuristicBaseline:
    def analyze(self, source_code: str) -> Dict[str, int]:
        text = source_code.lower()
        return {
            "reentrancy": int("call.value" in text or "delegatecall" in text),
            "arithmetic": int("+" in text or "-" in text),
            "unchecked_call": int(".call(" in text and "require" not in text),
            "timestamp": int("block.timestamp" in text or "now" in text),
            "access_control": int("tx.origin" in text or "onlyowner" in text or "owner" in text or "delegatecall" in text),
            "front_running": int("deadline" in text or "timestamp" in text),
            "denial_of_service": int("for (" in text or "while (" in text),
            "bad_randomness": int("blockhash" in text or "block.difficulty" in text),
        }

