from __future__ import annotations

import torch
from torch import Tensor, nn
from torch_geometric.nn import TransformerConv


class EdgeAwareBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        edge_dim: int,
        heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        self.conv = TransformerConv(
            hidden_dim,
            hidden_dim // heads,
            heads=heads,
            concat=True,
            beta=True,
            edge_dim=edge_dim,
            dropout=dropout,
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, 2 * hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor) -> Tensor:
        x = self.norm1(x + self.dropout(self.conv(x, edge_index, edge_attr)))
        return self.norm2(x + self.dropout(self.ffn(x)))


def make_mlp(in_dim: int, hidden_dim: int, out_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.GELU(),
        nn.LayerNorm(hidden_dim),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, hidden_dim),
        nn.GELU(),
        nn.Linear(hidden_dim, out_dim),
    )


