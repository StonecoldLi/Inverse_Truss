from __future__ import annotations

import numpy as np
import torch


def invert_with_surrogate(model, data, states, *, steps=250, restarts=4,
                          learning_rate=0.08, prior_damage=0.04,
                          displacement_sigma=0.02, log_frequency_sigma=0.01,
                          kl_weight=0.1, seed=20260915):
    """Mean-field categorical variational search through a frozen forward model.

    Returned values are optimization-derived plausibilities, NOT automatically
    calibrated probabilities. The likelihood scales must be estimated on held-out
    forward predictions before interpreting them probabilistically.
    """
    if not 0 < prior_damage < 1 or displacement_sigma <= 0 or log_frequency_sigma <= 0:
        raise ValueError("invalid prior or likelihood scale")
    if steps < 1 or restarts < 1:
        raise ValueError("steps and restarts must be positive")
    device = data.x.device
    state_values = torch.as_tensor(states, dtype=torch.float32, device=device)
    n_members = int(data.member_index.shape[1])
    prior = torch.full((len(states),), prior_damage / (len(states) - 1), device=device)
    prior[0] = 1 - prior_damage
    log_prior = prior.log()
    base_forward = data.edge_attr[:n_members, :3].detach()
    base_reverse = data.edge_attr[n_members:, :3].detach()
    candidate = data.clone()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    torch.manual_seed(seed)
    solutions = []
    energies = []
    for _ in range(restarts):
        logits = torch.nn.Parameter(log_prior[None, :].expand(n_members, -1).clone()
                                    + 0.25 * torch.randn(n_members, len(states), device=device))
        optimizer = torch.optim.Adam([logits], lr=learning_rate)
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            probabilities = logits.softmax(dim=-1)
            expected = probabilities @ state_values
            candidate.edge_attr = torch.cat((torch.cat((base_forward, expected[:, None]), dim=-1),
                                             torch.cat((base_reverse, expected[:, None]), dim=-1)), dim=0)
            candidate.member_attr = torch.cat((base_forward, expected[:, None]), dim=-1)
            response = model(candidate)
            free = data.free_dof > 0.5
            displacement_fit = (((response["displacement"][free] - data.y_disp[free])
                                 / displacement_sigma) ** 2).mean()
            frequency_fit = (((response["log_frequency"] - data.y_freq)
                              / log_frequency_sigma) ** 2).mean()
            kl = (probabilities * (probabilities.clamp_min(1e-12).log() - log_prior)).sum()
            loss = 0.5 * (displacement_fit + frequency_fit) + kl_weight * kl
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            solutions.append(logits.softmax(dim=-1).cpu().numpy())
            energies.append(float(loss))
    energies = np.asarray(energies)
    weights = np.exp(-(energies - energies.min()))
    weights /= weights.sum()
    return np.tensordot(weights, np.stack(solutions), axes=(0, 0)), {
        "restart_objectives": energies.tolist(), "restart_weights": weights.tolist(),
        "interpretation": "uncalibrated surrogate-optimization plausibility"
    }
