from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.nn import RGCNConv, global_add_pool, global_mean_pool
from torch_geometric.utils import softmax

from ..data.types import VULNERABILITY_TYPES


class VulnerabilityAttention(nn.Module):
    """Per-vulnerability multi-head node attention pooling.

    ``score_dim`` is the width of the scoring network's hidden layer (default: ``hidden_dim``). The parameter-matched
    shared-attention control of the ablation (Sept 2026) widens it so that one shared module holds as many parameters as
    the eight class-specific modules together."""

    def __init__(self, hidden_dim: int, num_heads: int, score_dim: int | None = None):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        score_dim = int(score_dim or hidden_dim)
        self.score = nn.Sequential(nn.Linear(hidden_dim, score_dim), nn.Tanh(), nn.Linear(score_dim, num_heads))
        self.merge = nn.Sequential(nn.Linear(hidden_dim * num_heads, hidden_dim), nn.ReLU())

    def forward(self, node_emb: torch.Tensor, batch: torch.Tensor | None = None):
        if batch is None:
            batch = torch.zeros(node_emb.size(0), dtype=torch.long, device=node_emb.device)
        scores = self.score(node_emb)
        weights = torch.stack([softmax(scores[:, head], batch) for head in range(self.num_heads)], dim=1)
        pooled_heads = []
        for head in range(self.num_heads):
            weighted = node_emb * weights[:, head].unsqueeze(-1)
            pooled_heads.append(global_add_pool(weighted, batch))
        pooled = torch.cat(pooled_heads, dim=-1)
        return self.merge(pooled), weights


class VSHGNN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 3,
        num_relations: int = 8,
        num_heads: int = 4,
        dropout: float = 0.2,
        gen_dim: int = 0,
    ):
        """``gen_dim`` > 0 (optimisation stage, Sept 2026) appends a graph-level one-hot of the
        contract's compiler generation (``data.gen``) to every pooled representation before its
        classifier, so a head can condition on whether arithmetic is checked by the compiler
        (Solidity >= 0.8). With gen_dim = 0 the model is unchanged."""
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.gen_dim = int(gen_dim)
        self.input = nn.Linear(in_dim, hidden_dim)
        self.convs = nn.ModuleList([RGCNConv(hidden_dim, hidden_dim, num_relations) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        self.attn = nn.ModuleDict({v: VulnerabilityAttention(hidden_dim, num_heads) for v in VULNERABILITY_TYPES})
        self.heads = nn.ModuleDict({v: nn.Sequential(nn.Linear(hidden_dim + self.gen_dim, hidden_dim // 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1)) for v in VULNERABILITY_TYPES})

    def forward(self, data: Data):
        x = self.input(data.x.float())
        edge_index = data.edge_index
        edge_type = data.edge_type
        batch = getattr(data, "batch", None)
        for conv, norm in zip(self.convs, self.norms):
            x = conv(x, edge_index, edge_type)
            x = norm(torch.relu(x))
            x = self.dropout(x)
        preds = {}
        attn = {}
        gen = None
        if self.gen_dim:
            gen = getattr(data, "gen", None)
            n_graphs = int(batch.max().item()) + 1 if batch is not None and batch.numel() else 1
            if gen is None:
                gen = torch.zeros(n_graphs, self.gen_dim, device=x.device)
                gen[:, -1] = 1.0  # unknown generation
            gen = gen.view(-1, self.gen_dim).float()
        for vuln in VULNERABILITY_TYPES:
            graph_rep, weights = self.attn[vuln](x, batch)
            if gen is not None:
                graph_rep = torch.cat([graph_rep, gen], dim=-1)
            preds[vuln] = self.heads[vuln](graph_rep).squeeze(-1)
            attn[vuln] = weights
        return preds, attn

    def predict(self, data: Data, threshold: float = 0.5) -> Dict[str, int]:
        self.eval()
        with torch.no_grad():
            preds, _ = self(data)
        return {k: int(torch.sigmoid(v).item() >= threshold) for k, v in preds.items()}


def _classification_heads(hidden_dim: int, head_type: str, dropout: float) -> nn.ModuleDict:
    """``linear``: one linear layer per class (the ablations as first run). ``mlp``: the two-layer head of VSHGNN
    (Linear, ReLU, Dropout, Linear), so that a control differs from VSHGNN in its pooling only."""
    if head_type == "mlp":
        return nn.ModuleDict({v: nn.Sequential(nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim // 2, 1)) for v in VULNERABILITY_TYPES})
    if head_type == "linear":
        return nn.ModuleDict({v: nn.Linear(hidden_dim, 1) for v in VULNERABILITY_TYPES})
    raise ValueError(f"unknown head_type '{head_type}'")


class RGCNMeanPoolingAblation(nn.Module):
    """RGCN encoder ablation using graph mean pooling instead of attention (``head_type='mlp'``: the heads of VSHGNN)."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, num_layers: int = 3, num_relations: int = 8, dropout: float = 0.2, head_type: str = "linear"):
        super().__init__()
        self.input = nn.Linear(in_dim, hidden_dim)
        self.convs = nn.ModuleList([RGCNConv(hidden_dim, hidden_dim, num_relations) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        self.heads = _classification_heads(hidden_dim, head_type, dropout)

    def forward(self, data: Data):
        x = self.input(data.x.float())
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        for conv, norm in zip(self.convs, self.norms):
            x = self.dropout(norm(torch.relu(conv(x, data.edge_index, data.edge_type))))
        pooled = global_mean_pool(x, batch)
        return {v: self.heads[v](pooled).squeeze(-1) for v in VULNERABILITY_TYPES}, {}


class RGCNSharedAttentionAblation(nn.Module):
    """RGCN encoder ablation with one shared multi-head attention pooler for all classes.

    As first run (variant ``shared_attention``): 4 heads, a scoring network of width ``hidden_dim`` and one linear layer
    per class. Parameter-matched control (variant ``shared_attention_matched``): ``num_heads`` 32 (the eight modules of
    VSHGNN hold 32 heads together), ``score_dim`` 896 and the two-layer heads of VSHGNN, which gives 1,439,272 parameters
    against VSHGNN's 1,432,104 at hidden_dim 128 and thirteen relations."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 3,
        num_relations: int = 8,
        num_heads: int = 4,
        dropout: float = 0.2,
        score_dim: int | None = None,
        head_type: str = "linear",
    ):
        super().__init__()
        self.input = nn.Linear(in_dim, hidden_dim)
        self.convs = nn.ModuleList([RGCNConv(hidden_dim, hidden_dim, num_relations) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        self.attn = VulnerabilityAttention(hidden_dim, num_heads, score_dim=score_dim)
        self.heads = _classification_heads(hidden_dim, head_type, dropout)

    def forward(self, data: Data):
        x = self.input(data.x.float())
        batch = getattr(data, "batch", None)
        for conv, norm in zip(self.convs, self.norms):
            x = self.dropout(norm(torch.relu(conv(x, data.edge_index, data.edge_type))))
        pooled, weights = self.attn(x, batch)
        return {v: self.heads[v](pooled).squeeze(-1) for v in VULNERABILITY_TYPES}, {"shared": weights}


# Backwards-compatible historical name used by existing scripts/checkpoints.
VSAGNN = VSHGNN
