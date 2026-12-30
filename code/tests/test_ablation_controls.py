"""The parameter-matched attention controls (Section 4.7): one shared attention module widened to the parameter count of
the eight class-specific modules of VSHGNN, and mean pooling with the same two-layer heads. The counts asserted here are
the ones the thesis reports for the configuration of the seed runs (hidden 128, 13 relations, 114 input features)."""
from __future__ import annotations

import torch
from torch_geometric.data import Data

from vsagnn.data.types import VULNERABILITY_TYPES
from vsagnn.models.vsagnn import RGCNMeanPoolingAblation, RGCNSharedAttentionAblation, VSHGNN

COMMON = dict(in_dim=114, hidden_dim=128, num_layers=3, num_relations=13, dropout=0.2)


def _count(model):
    return sum(p.numel() for p in model.parameters())


def _graph(in_dim=114):
    return Data(
        x=torch.randn(6, in_dim),
        edge_index=torch.tensor([[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]], dtype=torch.long),
        edge_type=torch.tensor([0, 1, 2, 3, 12], dtype=torch.long),
        y=torch.zeros(1, len(VULNERABILITY_TYPES)),
    )


def test_parameter_counts_of_the_controls():
    full = _count(VSHGNN(**COMMON, num_heads=4))
    shared = _count(RGCNSharedAttentionAblation(**COMMON, num_heads=4))
    shared_matched = _count(RGCNSharedAttentionAblation(**COMMON, num_heads=32, score_dim=896, head_type="mlp"))
    meanpool_matched = _count(RGCNMeanPoolingAblation(**COMMON, head_type="mlp"))
    assert full == 1_432_104
    assert shared == 787_724
    assert shared_matched == 1_439_272
    assert meanpool_matched == 770_568
    assert abs(shared_matched / full - 1.0) < 0.01  # matched to within one per cent


def test_controls_forward_and_return_one_score_per_class():
    data = _graph()
    for model in (
        RGCNSharedAttentionAblation(**COMMON, num_heads=32, score_dim=896, head_type="mlp"),
        RGCNMeanPoolingAblation(**COMMON, head_type="mlp"),
    ):
        model.eval()
        preds, attn = model(data)
        assert set(preds) == set(VULNERABILITY_TYPES)
        assert all(value.shape == (1,) for value in preds.values())
    shared = RGCNSharedAttentionAblation(**COMMON, num_heads=32, score_dim=896, head_type="mlp").eval()
    _, attn = shared(data)
    assert attn["shared"].shape == (6, 32)
    assert torch.allclose(attn["shared"].sum(dim=0), torch.ones(32), atol=1e-5)


def test_linear_heads_remain_the_default():
    model = RGCNSharedAttentionAblation(**COMMON, num_heads=4)
    assert all(isinstance(h, torch.nn.Linear) for h in model.heads.values())
    assert _count(model.heads) == 1_032
