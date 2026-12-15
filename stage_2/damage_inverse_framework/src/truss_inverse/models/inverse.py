from __future__ import annotations

import torch
from torch import Tensor, nn

from .blocks import EdgeAwareBlock, make_mlp


class _EdgeDecoderMixin:
    global_encoder: nn.Module
    edge_decoder: nn.Module
    max_damage: float

    def _decode(self, data, h: Tensor) -> dict[str, Tensor]:
        source, target = data.member_index
        global_context = self.global_encoder(data.global_features)
        graph_index = data.batch[source]
        edge_features = torch.cat(
            [
                h[source] + h[target],
                torch.abs(h[source] - h[target]),
                h[source] * h[target],
                data.member_attr,
                global_context[graph_index],
            ],
            dim=-1,
        )
        raw = self.edge_decoder(edge_features)
        probability = raw[:, 0].sigmoid()
        conditional_severity = raw[:, 1].sigmoid() * self.max_damage
        return {
            "damage_logit": raw[:, 0],
            "damage_probability": probability,
            "conditional_severity": conditional_severity,
            "damage_ratio": probability * conditional_severity,
        }


class EdgeDamageGNN(nn.Module, _EdgeDecoderMixin):
    """Topology-aware member localization with a symmetric edge decoder."""

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        global_dim: int,
        hidden_dim: int = 128,
        num_layers: int = 4,
        heads: int = 4,
        dropout: float = 0.1,
        max_damage: float = 0.6,
    ) -> None:
        super().__init__()
        self.max_damage = max_damage
        self.node_encoder = make_mlp(node_dim, hidden_dim, hidden_dim, dropout)
        self.blocks = nn.ModuleList(
            EdgeAwareBlock(hidden_dim, edge_dim, heads, dropout) for _ in range(num_layers)
        )
        self.global_encoder = make_mlp(global_dim, hidden_dim, hidden_dim, dropout)
        self.edge_decoder = make_mlp(4 * hidden_dim + edge_dim, hidden_dim, 2, dropout)

    def forward(self, data) -> dict[str, Tensor]:
        h = self.node_encoder(data.x)
        for block in self.blocks:
            h = block(h, data.edge_index, data.edge_attr)
        return self._decode(data, h)


class EdgeMLPBaseline(nn.Module, _EdgeDecoderMixin):
    """Ablation baseline: identical decoder, but no neighbor message passing."""

    def __init__(
        self,
        node_dim: int,
        edge_dim: int,
        global_dim: int,
        hidden_dim: int = 128,
        dropout: float = 0.1,
        max_damage: float = 0.6,
        **_: dict,
    ) -> None:
        super().__init__()
        self.max_damage = max_damage
        self.node_encoder = make_mlp(node_dim, hidden_dim, hidden_dim, dropout)
        self.global_encoder = make_mlp(global_dim, hidden_dim, hidden_dim, dropout)
        self.edge_decoder = make_mlp(4 * hidden_dim + edge_dim, hidden_dim, 2, dropout)

    def forward(self, data) -> dict[str, Tensor]:
        return self._decode(data, self.node_encoder(data.x))

