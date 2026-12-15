from __future__ import annotations

import torch
import torch.nn.functional as F


def apply_temperature(output, states, temperature):
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    logits = output["state_logits"] / temperature
    probs = logits.softmax(dim=-1)
    state_values = torch.as_tensor(states, device=probs.device, dtype=probs.dtype)
    expected = probs @ state_values
    variance = (probs * (state_values[None, :] - expected[:, None]).square()).sum(dim=-1)
    return {**output, "state_logits": logits, "state_probs": probs,
            "damage_probability": 1 - probs[:, 0], "expected_damage": expected,
            "damage_std": variance.clamp_min(0).sqrt()}


def fit_temperature(model, val_loader, device):
    """Fit one positive scalar on held-out validation logits via proper NLL."""
    model.eval()
    logits = []
    labels = []
    with torch.no_grad():
        for batch in val_loader:
            batch = batch.to(device)
            logits.append(model(batch)["state_logits"].detach())
            labels.append(batch.y_state.detach())
    all_logits = torch.cat(logits, dim=0)
    all_labels = torch.cat(labels, dim=0)
    log_t = torch.nn.Parameter(torch.zeros((), device=device))
    optimizer = torch.optim.LBFGS([log_t], lr=0.2, max_iter=80, line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(all_logits / log_t.exp(), all_labels)
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = float(log_t.detach().exp().clamp(0.05, 20))
    raw_nll = float(F.cross_entropy(all_logits, all_labels))
    calibrated_nll = float(F.cross_entropy(all_logits / temperature, all_labels))
    if calibrated_nll > raw_nll:
        return 1.0, {"raw_val_nll": raw_nll, "calibrated_val_nll": raw_nll}
    return temperature, {"raw_val_nll": raw_nll, "calibrated_val_nll": calibrated_nll}
