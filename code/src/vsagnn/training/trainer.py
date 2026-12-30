from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader
from torch_geometric.loader import DataLoader as PyGDataLoader
from tqdm import tqdm

from ..evaluation.metrics import compute_metrics, tune_thresholds
from ..data.types import VULNERABILITY_TYPES
from .losses import MultiTaskLoss


class Trainer:
    def __init__(self, model, train_ds, val_ds, config: dict, device: str = "cpu"):
        self.model = model.to(device)
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.config = config
        self.device = device
        self.optimizer = Adam(self.model.parameters(), lr=config["training"]["lr"], weight_decay=config["training"]["weight_decay"])
        pos_weights, loss_weights = self._class_weights()
        loss_cfg = config.get("training", {}).get("loss", {}) or {}
        self.criterion = MultiTaskLoss(VULNERABILITY_TYPES, pos_weights, loss_weights, loss_cfg=loss_cfg)
        self.selection_metric = str(config.get("training", {}).get("selection_metric", "macro_f1_tuned"))
        scheduler_cfg = config.get("training", {}).get("scheduler", {})
        self.scheduler = None
        if scheduler_cfg.get("enabled", False):
            self.scheduler = ReduceLROnPlateau(
                self.optimizer,
                mode="max",
                factor=float(scheduler_cfg.get("factor", 0.5)),
                patience=int(scheduler_cfg.get("patience", 1)),
                min_lr=float(scheduler_cfg.get("min_lr", 1e-6)),
            )
        self.checkpoint_dir = Path(config["paths"]["checkpoint_dir"])
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.best_macro_f1 = -1.0

    def _class_weights(self) -> tuple[Dict[str, float] | None, Dict[str, float]]:
        """Return (pos_weights, loss_weights).

        pos_weight[c] = (negatives + s) / (positives + s), clipped to ``max_pos_weight``;
        loss_weight[c] = 0 when the training split has no positive example of class c
        (the head cannot learn anything and would otherwise only push the shared encoder
        towards "always negative"). Only computed when ``training.class_weighting`` is on.
        """
        training_cfg = self.config.get("training", {})
        counts = {vt: 0 for vt in VULNERABILITY_TYPES}
        total = len(self.train_ds)
        items = getattr(self.train_ds, "_items", None)
        if items and len(items) == total:
            # Labels live in the split index; no need to load every graph from disk just to count.
            for item in items:
                labels = item.get("labels") or {}
                for vt in VULNERABILITY_TYPES:
                    counts[vt] += int(labels.get(vt, 0))
        else:
            for idx in range(total):
                y = self.train_ds[idx].y
                if y.ndim > 1:
                    y = y.squeeze(0)
                for class_idx, vt in enumerate(VULNERABILITY_TYPES):
                    counts[vt] += int(y[class_idx].item())
        loss_weights = {vt: (1.0 if counts[vt] > 0 else 0.0) for vt in VULNERABILITY_TYPES}
        self.train_positive_counts = dict(counts)
        if not training_cfg.get("class_weighting", False):
            return None, loss_weights
        smoothing = float(training_cfg.get("class_weight_smoothing", 1.0))
        max_pw = float(training_cfg.get("max_pos_weight", 20.0))
        pos_weights = {
            vt: float(min(max_pw, (total - counts[vt] + smoothing) / (counts[vt] + smoothing)))
            for vt in VULNERABILITY_TYPES
        }
        return pos_weights, loss_weights

    def _loader(self, ds, shuffle=False):
        """Batches of graphs. ``data.num_workers`` (default 0) loads graphs in background
        processes so disk reads overlap with the model's compute; ``training.balanced_sampling``
        replaces uniform shuffling of the training split with a sampler that draws contracts
        carrying a rare positive label more often (see ``_balanced_sampler``)."""
        data_cfg = self.config["data"]
        workers = int(data_cfg.get("num_workers", 0) or 0)
        kw = {"batch_size": data_cfg["batch_size"]}
        if workers > 0:
            kw.update(num_workers=workers, persistent_workers=True, prefetch_factor=4)
        sampler = self._balanced_sampler(ds) if shuffle else None
        if sampler is not None:
            return PyGDataLoader(ds, sampler=sampler, **kw)
        return PyGDataLoader(ds, shuffle=shuffle, **kw)

    def _balanced_sampling_weights(self, ds):
        """Per-contract sampling weights. A contract whose rarest *unmasked positive* label has
        training prevalence p is drawn with weight min(boost, (p_ref / p) ** power) where p_ref
        is the prevalence of the most common positive class; every other contract has weight 1.
        With power 0.5 and boost 4, a class 16x rarer than the commonest one is drawn 4x as often.
        Draws are with replacement, one epoch = len(ds) draws, so the epoch length is unchanged."""
        cfg = self.config.get("training", {}).get("balanced_sampling", {}) or {}
        if not cfg.get("enabled", False):
            return None
        items = getattr(ds, "_items", None)
        if not items or len(items) != len(ds):
            return None
        classes = list(cfg.get("classes") or VULNERABILITY_TYPES)
        power = float(cfg.get("power", 0.5))
        boost = float(cfg.get("max_boost", 4.0))
        counts = {vt: 0 for vt in VULNERABILITY_TYPES}
        for it in items:
            labels = it.get("labels") or {}
            mask = ((it.get("metadata") or {}).get("label_mask") or {})
            for vt in VULNERABILITY_TYPES:
                if int(labels.get(vt, 0)) and int(mask.get(vt, 1)):
                    counts[vt] += 1
        n = len(items)
        prev = {vt: counts[vt] / n for vt in VULNERABILITY_TYPES if counts[vt] > 0}
        if not prev:
            return None
        p_ref = max(prev.values())
        weights = []
        for it in items:
            labels = it.get("labels") or {}
            mask = ((it.get("metadata") or {}).get("label_mask") or {})
            w = 1.0
            for vt in classes:
                if vt in prev and int(labels.get(vt, 0)) and int(mask.get(vt, 1)):
                    w = max(w, min(boost, (p_ref / prev[vt]) ** power))
            weights.append(w)
        self.sampling_weight_summary = {vt: (min(boost, (p_ref / prev[vt]) ** power) if vt in prev else None) for vt in classes}
        return weights

    def _balanced_sampler(self, ds):
        weights = self._balanced_sampling_weights(ds)
        if weights is None:
            return None
        from torch.utils.data import WeightedRandomSampler
        gen = torch.Generator()
        gen.manual_seed(int(self.config.get("seed", 0)) + 1000 * int(getattr(self, "_epoch_counter", 0)))
        return WeightedRandomSampler(torch.tensor(weights, dtype=torch.double), num_samples=len(weights), replacement=True, generator=gen)

    def _label_matrix(self, batch):
        y = batch.y
        if y.ndim == 1:
            y = y.unsqueeze(0)
        return y.float()

    def _mask_matrix(self, batch):
        m = getattr(batch, "y_mask", None)
        if m is None:
            m = torch.ones_like(self._label_matrix(batch))
        if m.ndim == 1:
            m = m.unsqueeze(0)
        m = m.float()
        # Per-source loss weights (``training.source_weights: {dive: w}``): folded into the mask,
        # which the loss uses as a weighted mean, so a DIVE contract counts w times a wild one.
        sw = self.config.get("training", {}).get("source_weights") or {}
        src = getattr(batch, "src", None)
        if sw and src is not None:
            src = src.view(-1).float().to(m.device)
            w_dive = float(sw.get("dive", 1.0)); w_wild = float(sw.get("wild", 1.0))
            w = torch.where(src > 0.5, torch.full_like(src, w_dive), torch.full_like(src, w_wild))
            m = m * w.unsqueeze(-1)
        return m

    def _augment_batch(self, batch):
        aug_cfg = self.config.get("training", {}).get("augmentation", {})
        if not aug_cfg:
            return batch
        node_dropout = float(aug_cfg.get("node_dropout", 0.0))
        edge_dropout = float(aug_cfg.get("edge_dropout", 0.0))
        feature_noise = float(aug_cfg.get("feature_noise", 0.0))
        if node_dropout <= 0 and edge_dropout <= 0 and feature_noise <= 0:
            return batch

        batch = batch.clone()
        if node_dropout > 0 and batch.x.numel():
            keep_nodes = torch.rand(batch.x.size(0), device=batch.x.device) >= node_dropout
            batch.x = batch.x * keep_nodes.float().unsqueeze(-1)
        if feature_noise > 0 and batch.x.numel():
            batch.x = batch.x + torch.randn_like(batch.x) * feature_noise
        if edge_dropout > 0 and getattr(batch, "edge_index", None) is not None and batch.edge_index.numel():
            keep_edges = torch.rand(batch.edge_index.size(1), device=batch.edge_index.device) >= edge_dropout
            if keep_edges.any():
                batch.edge_index = batch.edge_index[:, keep_edges]
                batch.edge_type = batch.edge_type[keep_edges]
        return batch

    def train_epoch(self):
        self.model.train()
        total = 0.0
        loader = self._loader(self.train_ds, shuffle=True)
        for batch in tqdm(loader, desc="train", leave=False):
            batch = batch.to(self.device)
            batch = self._augment_batch(batch)
            self.optimizer.zero_grad()
            preds, _ = self.model(batch)
            y = self._label_matrix(batch)
            targets = {vt: y[:, i] for i, vt in enumerate(VULNERABILITY_TYPES)}
            m = self._mask_matrix(batch)
            masks = {vt: m[:, i] for i, vt in enumerate(VULNERABILITY_TYPES)}
            loss = self.criterion(preds, targets, masks)
            loss.backward()
            self.optimizer.step()
            total += loss.item()
        return total / max(len(loader), 1)

    @torch.no_grad()
    def validate(self):
        self.model.eval()
        loader = self._loader(self.val_ds, shuffle=False)
        all_preds = {vt: [] for vt in VULNERABILITY_TYPES}
        all_targets = {vt: [] for vt in VULNERABILITY_TYPES}
        for batch in tqdm(loader, desc="val", leave=False):
            batch = batch.to(self.device)
            preds, _ = self.model(batch)
            y = self._label_matrix(batch)
            m = self._mask_matrix(batch)
            for i, vt in enumerate(VULNERABILITY_TYPES):
                keep = m[:, i] > 0  # masked (uncertain) labels are not scored
                all_preds[vt].append(preds[vt].detach().cpu()[keep.cpu()])
                all_targets[vt].append(y[:, i].detach().cpu()[keep.cpu()])
        preds = {vt: torch.cat(v) for vt, v in all_preds.items()}
        targets = {vt: torch.cat(v) for vt, v in all_targets.items()}
        metrics = compute_metrics(preds, targets)
        tuned = compute_metrics(preds, targets, threshold=tune_thresholds(preds, targets))
        metrics["macro_f1_tuned"] = tuned["macro_f1"]
        auprcs = [metrics[f"{vt}_auprc"] for vt in VULNERABILITY_TYPES if metrics.get(f"{vt}_auprc") is not None]
        metrics["mean_auprc"] = float(sum(auprcs) / len(auprcs)) if auprcs else 0.0
        metrics["selection_score"] = float(metrics.get(self.selection_metric, metrics["macro_f1"]))
        return metrics

    def fit(self, epochs: int):
        patience = self.config["training"]["patience"]
        wait = 0
        history = []
        start_epoch = 1
        state = self._load_resume_state()
        if state is not None:
            start_epoch = int(state["epoch"]) + 1
            wait = int(state["wait"])
            history = list(state["history"])
            self.best_macro_f1 = float(state["best_score"])
            print(f"resuming from epoch {state['epoch']} (best selection score {self.best_macro_f1:.4f}, wait {wait})")
            if state.get("stopped"):
                return history
        for epoch in range(start_epoch, epochs + 1):
            self._epoch_counter = epoch
            train_loss = self.train_epoch()
            val_metrics = self.validate()
            if self.scheduler is not None:
                self.scheduler.step(float(val_metrics["selection_score"]))
            row = {"epoch": epoch, "train_loss": train_loss, **val_metrics}
            history.append(row)
            stopped = False
            if val_metrics["selection_score"] > self.best_macro_f1:
                self.best_macro_f1 = val_metrics["selection_score"]
                wait = 0
                self.save_checkpoint(epoch, row)
            else:
                wait += 1
                if wait >= patience:
                    stopped = True
            self._save_resume_state(epoch, wait, history, stopped)
            if stopped:
                break
        return history

    # ---- resume support: ``last.pt`` carries everything needed to continue after a crash ----
    def _resume_path(self) -> Path:
        return self.checkpoint_dir / "last.pt"

    def _load_resume_state(self):
        path = self._resume_path()
        if not path.exists():
            return None
        state = torch.load(path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(state["model_state_dict"])
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        if self.scheduler is not None and state.get("scheduler_state_dict"):
            self.scheduler.load_state_dict(state["scheduler_state_dict"])
        # the generator state must be a CPU byte tensor; map_location above moves it to the training device
        torch.set_rng_state(state["rng_state"].cpu())
        return state

    def _save_resume_state(self, epoch: int, wait: int, history: list, stopped: bool):
        state = {
            "epoch": epoch,
            "wait": wait,
            "history": history,
            "best_score": self.best_macro_f1,
            "stopped": stopped,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
            "rng_state": torch.get_rng_state(),
        }
        tmp = self._resume_path().with_suffix(".tmp")
        torch.save(state, tmp)
        tmp.replace(self._resume_path())

    def save_checkpoint(self, epoch: int, metrics: dict):
        ckpt = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "config": self.config,
            "metrics": metrics,
            "vulnerability_types": VULNERABILITY_TYPES,
        }
        torch.save(ckpt, self.checkpoint_dir / "best.pt")
