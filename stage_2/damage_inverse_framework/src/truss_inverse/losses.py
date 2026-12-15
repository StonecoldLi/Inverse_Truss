from __future__ import annotations

import torch
import torch.nn.functional as F


def inverse_loss(output: dict, data, config: dict) -> dict[str, torch.Tensor]:
    target_binary = data.y_damage_binary.float()
    target_ratio = data.y_damage.float()
    pos_weight = torch.as_tensor(
        float(config.get("positive_weight", 20.0)),
        device=target_binary.device,
        dtype=target_binary.dtype,
    )
    classification = F.binary_cross_entropy_with_logits(
        output["damage_logit"], target_binary, pos_weight=pos_weight
    )

    positive = target_binary > 0.5
    if positive.any():
        positive_severity = F.smooth_l1_loss(
            output["conditional_severity"][positive], target_ratio[positive]
        )
    else:
        positive_severity = output["conditional_severity"].sum() * 0.0
    all_edge_severity = F.smooth_l1_loss(output["damage_ratio"], target_ratio)
    sparsity = output["damage_ratio"].mean()

    total = (
        float(config.get("classification_weight", 1.0)) * classification
        + float(config.get("severity_weight", 4.0)) * positive_severity
        + float(config.get("all_edge_weight", 1.0)) * all_edge_severity
        + float(config.get("sparsity_weight", 0.01)) * sparsity
    )
    return {
        "loss": total,
        "classification": classification.detach(),
        "positive_severity": positive_severity.detach(),
        "all_edge_severity": all_edge_severity.detach(),
        "sparsity": sparsity.detach(),
    }


def forward_loss(output: dict, data, config: dict) -> dict[str, torch.Tensor]:
    free = data.free_dof > 0.5
    displacement = F.smooth_l1_loss(
        output["displacement"][free], data.y_disp[free], beta=float(config.get("huber_beta", 0.1))
    )
    frequency = F.smooth_l1_loss(
        output["log_frequency"], data.y_freq, beta=float(config.get("huber_beta", 0.1))
    )
    adjacent_difference = output["log_frequency"][:, :-1] - output["log_frequency"][:, 1:]
    monotonic = torch.relu(adjacent_difference + float(config.get("mode_margin", 1e-4))).mean()
    total = (
        float(config.get("displacement_weight", 1.0)) * displacement
        + float(config.get("frequency_weight", 1.0)) * frequency
        + float(config.get("monotonic_weight", 0.05)) * monotonic
    )
    return {
        "loss": total,
        "displacement": displacement.detach(),
        "frequency": frequency.detach(),
        "monotonic": monotonic.detach(),
    }

