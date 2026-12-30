from __future__ import annotations

import torch
from torch_geometric.data import Data

from vsagnn.data.types import VULNERABILITY_TYPES
from vsagnn.models.vsagnn import VSAGNN


def test_num_heads_controls_attention_shape():
    data = Data(
        x=torch.randn(5, 12),
        edge_index=torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], dtype=torch.long),
        edge_type=torch.zeros(4, dtype=torch.long),
        y=torch.zeros(1, len(VULNERABILITY_TYPES)),
    )
    model = VSAGNN(in_dim=12, hidden_dim=16, num_layers=1, num_relations=1, num_heads=3, dropout=0.0)
    preds, attn = model(data)
    assert set(preds) == set(VULNERABILITY_TYPES)
    assert all(value.shape == (1,) for value in preds.values())
    assert all(weights.shape == (5, 3) for weights in attn.values())
    for weights in attn.values():
        assert torch.allclose(weights.sum(dim=0), torch.ones(3), atol=1e-5)
