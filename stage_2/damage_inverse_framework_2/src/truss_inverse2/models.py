from __future__ import annotations

import torch
from torch import nn

from .blocks import EdgeAwareBlock, make_mlp
from .forward import ForwardSurrogate, ForwardSurrogateMLP


class _DistributionDecoder:
    def _decode(self, data, h):
        source, target = data.member_index
        graph_id = data.batch[source]
        context = self.global_encoder(data.global_features)[graph_id]
        edge = torch.cat((h[source] + h[target],
                          torch.abs(h[source] - h[target]),
                          h[source] * h[target], data.member_attr, context), dim=-1)
        logits = self.edge_decoder(edge)
        probs = logits.softmax(dim=-1)
        expected = probs @ self.state_values
        variance = (probs * (self.state_values[None, :] - expected[:, None]).square()).sum(dim=-1)
        return {"state_logits": logits, "state_probs": probs,
                "damage_probability": 1 - probs[:, 0],
                "expected_damage": expected, "damage_std": variance.clamp_min(0).sqrt()}


class EdgeDistributionGNN(nn.Module, _DistributionDecoder):
    """Graph-context conditional categorical distribution for each physical member."""

    def __init__(self, node_dim, edge_dim, global_dim, states, hidden_dim=128,
                 num_layers=4, heads=4, dropout=0.1):
        super().__init__()
        self.register_buffer("state_values", torch.tensor(states, dtype=torch.float32))
        self.node_encoder = make_mlp(node_dim, hidden_dim, hidden_dim, dropout)
        self.blocks = nn.ModuleList(EdgeAwareBlock(hidden_dim, edge_dim, heads, dropout)
                                    for _ in range(num_layers))
        self.global_encoder = make_mlp(global_dim, hidden_dim, hidden_dim, dropout)
        self.edge_decoder = make_mlp(4 * hidden_dim + edge_dim, hidden_dim, len(states), dropout)

    def forward(self, data):
        h = self.node_encoder(data.x)
        for block in self.blocks:
            h = block(h, data.edge_index, data.edge_attr)
        return self._decode(data, h)


class EdgeDistributionMLP(nn.Module, _DistributionDecoder):
    """Same probabilistic output and input features, without graph message passing."""

    def __init__(self, node_dim, edge_dim, global_dim, states, hidden_dim=128, dropout=0.1,
                 **_):
        super().__init__()
        self.register_buffer("state_values", torch.tensor(states, dtype=torch.float32))
        self.node_encoder = make_mlp(node_dim, hidden_dim, hidden_dim, dropout)
        self.global_encoder = make_mlp(global_dim, hidden_dim, hidden_dim, dropout)
        self.edge_decoder = make_mlp(4 * hidden_dim + edge_dim, hidden_dim, len(states), dropout)

    def forward(self, data):
        return self._decode(data, self.node_encoder(data.x))


def build_model(config: dict, dimensions: dict, states):
    values = dict(config)
    name = values.pop("name")
    dimensions = dict(dimensions)
    if name != "forward_gnn":
        dimensions.pop("n_modes", None)
    if name == "distribution_gnn":
        return EdgeDistributionGNN(**dimensions, states=states, **values)
    if name == "distribution_mlp":
        return EdgeDistributionMLP(**dimensions, states=states, **values)
    if name == "forward_gnn":
        return ForwardSurrogate(**dimensions, **values)
    if name == "forward_mlp":
        return ForwardSurrogateMLP(**dimensions, **values)
    raise ValueError(f"unknown model: {name}")
