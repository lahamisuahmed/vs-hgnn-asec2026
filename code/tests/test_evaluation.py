from __future__ import annotations

from vsagnn.data.types import ContractRecord, VULNERABILITY_TYPES
from vsagnn.data.parser import choose_compiler_version
from vsagnn.evaluation.baselines import (
    build_baseline_profile,
    logits_from_predictions,
    predict_majority,
    predict_negative,
    predict_stable_random,
)


def _record(contract_id: str, **labels: int) -> ContractRecord:
    full_labels = {v: int(labels.get(v, 0)) for v in VULNERABILITY_TYPES}
    return ContractRecord(
        contract_id=contract_id,
        source_code="pragma solidity ^0.8.19; contract C {}",
        labels=full_labels,
        dataset_name="smartbugs",
    )


def test_baseline_suite_is_deterministic_and_standardized():
    records = [
        _record("a", reentrancy=1),
        _record("b", reentrancy=1),
        _record("c", arithmetic=1),
        _record("d"),
    ]
    profile = build_baseline_profile(records)
    assert profile.majority["reentrancy"] == 1
    assert profile.majority["arithmetic"] == 0
    assert predict_majority(profile)["reentrancy"] == 1
    assert predict_negative()["reentrancy"] == 0
    first = predict_stable_random("abc", profile, seed=11)
    second = predict_stable_random("abc", profile, seed=11)
    assert first == second
    logits = logits_from_predictions(first)
    assert set(logits) == set(VULNERABILITY_TYPES)
    assert all(value in (-10.0, 10.0) for value in logits.values())


def test_choose_compiler_version_respects_exact_pragmas():
    source = "pragma solidity 0.4.25; contract C {}"
    assert choose_compiler_version(source) == "0.4.25"
