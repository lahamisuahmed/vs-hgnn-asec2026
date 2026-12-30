from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiTaskLoss(nn.Module):
    """Sum of per-vulnerability binary cross-entropy (or focal / asymmetric) terms.

    Class imbalance is handled with ``pos_weight`` (the standard BCE re-weighting of
    the positive term, ``neg/pos``), *not* by scaling a whole class's loss: scaling the
    whole term would give a class with zero positives a weight of ~N, so the gradient
    would be dominated by heads that could only learn "always 0".
    Classes whose ``loss_weight`` is 0 (no positives in the training split) are skipped.

    Optional rare-class treatment (``training.loss`` in the config):

        loss:
          type: bce | focal | asymmetric      # default for every class
          gamma: 2.0                           # focal focusing parameter
          gamma_neg: 4.0                       # asymmetric loss: focusing on negatives
          gamma_pos: 1.0                       # asymmetric loss: focusing on positives
          per_class: {access_control: focal}   # overrides for named classes

    Focal loss (Lin et al., 2017) down-weights the many easy negatives so the gradient of a
    rare head is not dominated by them; the asymmetric loss (Ridnik et al., 2021) applies a
    stronger focusing term to negatives than to positives, which suits multi-label problems
    where positives are scarce. ``pos_weight`` is still applied when class weighting is on.
    """

    def __init__(
        self,
        vulnerability_types: List[str],
        pos_weights: Dict[str, float] | None = None,
        loss_weights: Dict[str, float] | None = None,
        loss_cfg: Dict[str, object] | None = None,
    ):
        super().__init__()
        self.vulnerability_types = vulnerability_types
        self.pos_weights = pos_weights or {}
        self.loss_weights = loss_weights or {}
        cfg = dict(loss_cfg or {})
        self.default_type = str(cfg.get("type", "bce")).lower()
        self.per_class_type = {k: str(v).lower() for k, v in (cfg.get("per_class") or {}).items()}
        self.gamma = float(cfg.get("gamma", 2.0))
        self.gamma_neg = float(cfg.get("gamma_neg", 4.0))
        self.gamma_pos = float(cfg.get("gamma_pos", 1.0))
        for t in [self.default_type, *self.per_class_type.values()]:
            if t not in ("bce", "focal", "asymmetric"):
                raise ValueError(f"unknown loss type '{t}'")

    def loss_type(self, vt: str) -> str:
        return self.per_class_type.get(vt, self.default_type)

    def _per_sample(self, kind: str, logits: torch.Tensor, target: torch.Tensor, pos_weight: torch.Tensor | None) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight, reduction="none")
        if kind == "bce":
            return bce
        p = torch.sigmoid(logits)
        p_t = p * target + (1 - p) * (1 - target)  # probability assigned to the true label
        if kind == "focal":
            return bce * (1 - p_t).clamp(min=1e-6) ** self.gamma
        gamma = self.gamma_pos * target + self.gamma_neg * (1 - target)
        return bce * (1 - p_t).clamp(min=1e-6) ** gamma

    def forward(self, predictions: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor], masks: Dict[str, torch.Tensor] | None = None) -> torch.Tensor:
        losses = []
        for vt in self.vulnerability_types:
            if vt not in predictions or vt not in targets:
                continue
            weight = float(self.loss_weights.get(vt, 1.0))
            if weight <= 0:
                continue
            logits = predictions[vt].float()
            pw = self.pos_weights.get(vt)
            pos_weight = torch.tensor(float(pw), device=logits.device) if pw is not None else None
            target = targets[vt].float()
            mask = masks.get(vt) if masks else None
            per_sample = self._per_sample(self.loss_type(vt), logits, target, pos_weight)
            if mask is not None:
                mask = mask.float().to(logits.device)
                if mask.sum() <= 0:
                    continue
                loss = (per_sample * mask).sum() / mask.sum()
            else:
                loss = per_sample.mean()
            losses.append(loss * weight)
        if not losses:
            return torch.tensor(0.0, requires_grad=True)
        return torch.stack(losses).sum()
