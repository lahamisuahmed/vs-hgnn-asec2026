from __future__ import annotations

import torch

from vsagnn.evaluation.metrics import compute_metrics


def test_metrics_report_null_auc_for_zero_positive_support():
    preds = {"reentrancy": torch.tensor([-2.0, -1.0, -3.0])}
    targets = {"reentrancy": torch.tensor([0.0, 0.0, 0.0])}
    metrics = compute_metrics(preds, targets)
    assert metrics["reentrancy_positive_support"] == 0
    assert metrics["reentrancy_negative_support"] == 3
    assert metrics["reentrancy_auroc"] is None
    assert metrics["reentrancy_auprc"] is None
    assert metrics["warnings"]
