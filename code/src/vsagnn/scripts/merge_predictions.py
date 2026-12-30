"""Merge the prediction dumps of several runs on the *same* contracts into one file for a paired
bootstrap (``vsagnn-bootstrap``), which scores every method on the same resample.

``vsagnn-bootstrap`` applies the report's tuned thresholds to the method called ``model`` and
0.5 to every other method. So that each added run is scored at its *own* validation-tuned
operating point, its logits are shifted by logit(threshold): after the shift, "sigmoid >= 0.5"
is exactly "original sigmoid >= tuned threshold". Rankings (AUROC) are unchanged by the shift.

Usage:
    vsagnn-merge-predictions --base <ref_run>/eval_in_domain_predictions.jsonl \
        --add rare_focal=<run>/eval_in_domain_predictions.jsonl:<run>/thresholds.json \
        --output merged.jsonl [--keep tfidf_logreg]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from ..data.types import VULNERABILITY_TYPES


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="reference run's predictions (its 'model' column is kept as 'model')")
    ap.add_argument("--add", action="append", default=[], help="name=predictions.jsonl:thresholds.json (repeatable)")
    ap.add_argument("--keep", action="append", default=[], help="baseline columns of the base file to keep (default: none)")
    ap.add_argument("--output", required=True)
    a = ap.parse_args()

    base_rows = {r["contract_id"]: r for r in (json.loads(l) for l in Path(a.base).open(encoding="utf-8") if l.strip())}
    added = {}
    for spec in a.add:
        name, rest = spec.split("=", 1)
        pred_path, thr_path = rest.rsplit(":", 1)
        thr = json.loads(Path(thr_path).read_text(encoding="utf-8"))
        thr = thr.get("thresholds", thr)
        rows = {r["contract_id"]: r for r in (json.loads(l) for l in Path(pred_path).open(encoding="utf-8") if l.strip())}
        added[name] = (rows, {v: _logit(float(thr.get(v, 0.5))) for v in VULNERABILITY_TYPES})
    common = [cid for cid in base_rows if all(cid in rows for rows, _ in added.values())]
    missing = len(base_rows) - len(common)
    n_out = 0
    with Path(a.output).open("w", encoding="utf-8") as fh:
        for cid in common:
            b = base_rows[cid]
            row = {"contract_id": cid, "y": b["y"], "mask": b["mask"], "model": b["model"]}
            for k in a.keep:
                if k in b:
                    row[k] = b[k]
            ok = True
            for name, (rows, shift) in added.items():
                r = rows[cid]
                if r["y"] != b["y"]:
                    ok = False  # same contract must carry the same labels in both dumps
                    break
                row[name] = {v: float(r["model"][v]) - shift[v] for v in VULNERABILITY_TYPES}
            if not ok:
                missing += 1
                continue
            fh.write(json.dumps(row) + "\n")
            n_out += 1
    print(f"merged {n_out} contracts ({missing} of the base file's rows had no counterpart or disagreeing labels) -> {a.output}")


if __name__ == "__main__":
    main()
