from __future__ import annotations

import torch
import torch.nn.functional as F


def inverse_loss(output, data, config):
    logits = output["state_logits"]
    target = data.y_state.long()
    nll = F.cross_entropy(logits, target)
    one_hot = F.one_hot(target, logits.shape[-1]).float()
    brier = (output["state_probs"] - one_hot).square().sum(dim=-1).mean()
    scores = output["damage_probability"]
    graph_id = data.batch[data.member_index[0]]
    ranking_terms = []
    for i in range(int(data.num_graphs)):
        mask = graph_id == i
        pos = scores[mask & (target > 0)]
        neg = scores[mask & (target == 0)]
        if pos.numel() and neg.numel():
            ranking_terms.append(F.softplus(neg[None, :] - pos[:, None]).mean())
    ranking = torch.stack(ranking_terms).mean() if ranking_terms else logits.sum() * 0
    total = (float(config.get("nll_weight", 1.0)) * nll
             + float(config.get("brier_weight", 0.2)) * brier
             + float(config.get("ranking_weight", 0.2)) * ranking)
    return {"loss": total, "nll": nll.detach(), "brier": brier.detach(),
            "ranking": ranking.detach()}


def forward_loss(output, data, config):
    free = data.free_dof > 0.5
    disp = F.smooth_l1_loss(output["displacement"][free], data.y_disp[free],
                            beta=float(config.get("huber_beta", 0.1)))
    freq = F.smooth_l1_loss(output["log_frequency"], data.y_freq,
                            beta=float(config.get("huber_beta", 0.1)))
    total = float(config.get("displacement_weight", 1)) * disp + float(config.get("frequency_weight", 1)) * freq
    return {"loss": total, "displacement": disp.detach(), "frequency": freq.detach()}
