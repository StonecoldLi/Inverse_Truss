from __future__ import annotations

import torch
from torch import Tensor, nn
from torch_geometric.nn import global_add_pool, global_max_pool, global_mean_pool

from .blocks import EdgeAwareBlock, make_mlp


class ForwardSurrogate(nn.Module):
    """Differentiable map from geometry/load/damage field to response."""

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        global_dim: int,
        n_modes: int = 8,
        hidden_dim: int = 128,
        num_layers: int = 5,
        heads: int = 4,
        dropout: float = 0.1,
        **_: dict,
    ) -> None:
        super().__init__()
        self.node_encoder = make_mlp(node_dim, hidden_dim, hidden_dim, dropout)
        self.blocks = nn.ModuleList(
            EdgeAwareBlock(hidden_dim, edge_dim, heads, dropout) for _ in range(num_layers)
        )
        self.displacement_head = make_mlp(hidden_dim, hidden_dim, 2, dropout)
        pooled_dim = 3 * hidden_dim + global_dim
        self.frequency_head = make_mlp(pooled_dim, hidden_dim, n_modes, dropout)

    def forward(self, data) -> dict[str, Tensor]:
        h = self.node_encoder(data.x)
        for block in self.blocks:
            h = block(h, data.edge_index, data.edge_attr)
        displacement = self.displacement_head(h) * data.free_dof
        pooled = torch.cat(
            [
                global_mean_pool(h, data.batch),
                global_max_pool(h, data.batch),
                global_add_pool(h, data.batch),
                data.global_features,
            ],
            dim=-1,
        )
        return {"displacement": displacement, "log_frequency": self.frequency_head(pooled)}


class ForwardSurrogateMLP(nn.Module):
    """Same forward outputs and input features, without graph message passing.

    Fair structural baseline for the forward surrogate (plan 4.2): identical
    node/edge/global inputs, node-encoder + displacement head only; global
    pooled node features drive the frequency head."""

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        global_dim: int,
        n_modes: int = 8,
        hidden_dim: int = 128,
        num_layers: int = 5,
        heads: int = 4,
        dropout: float = 0.1,
        **_: dict,
    ) -> None:
        super().__init__()
        self.node_encoder = make_mlp(node_dim, hidden_dim, hidden_dim, dropout)
        self.displacement_head = make_mlp(hidden_dim, hidden_dim, 2, dropout)
        pooled_dim = 3 * hidden_dim + global_dim
        self.frequency_head = make_mlp(pooled_dim, hidden_dim, n_modes, dropout)

    def forward(self, data) -> dict[str, Tensor]:
        h = self.node_encoder(data.x)
        displacement = self.displacement_head(h) * data.free_dof
        pooled = torch.cat(
            [
                global_mean_pool(h, data.batch),
                global_max_pool(h, data.batch),
                global_add_pool(h, data.batch),
                data.global_features,
            ],
            dim=-1,
        )
        return {"displacement": displacement, "log_frequency": self.frequency_head(pooled)}


