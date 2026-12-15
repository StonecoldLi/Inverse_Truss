from __future__ import annotations

import numpy as np


def quantiles(probs, states, levels=(0.05, 0.5, 0.95)):
    probs = np.asarray(probs)
    states = np.asarray(states)
    cdf = probs.cumsum(axis=-1)
    return np.stack([states[np.argmax(cdf >= level, axis=-1)] for level in levels], axis=-1)


def _curve_scores(y, scores):
    y = np.asarray(y, dtype=bool)
    scores = np.asarray(scores)
    positives = int(y.sum())
    negatives = len(y) - positives
    if not positives or not negatives:
        return None, None
    order = np.argsort(-scores, kind="mergesort")
    sorted_y = y[order]
    sorted_scores = scores[order]
    ends = np.r_[np.flatnonzero(np.diff(sorted_scores) != 0), len(y) - 1]
    tp = np.cumsum(sorted_y)[ends]
    fp = (ends + 1) - tp
    recall = tp / positives
    precision = tp / (ends + 1)
    ap = float(np.sum(np.diff(np.r_[0, recall]) * precision))
    fpr = np.r_[0, fp / negatives]
    tpr = np.r_[0, recall]
    auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
    return ap, auc


def summarize_inverse(case_outputs, states, threshold=0.5):
    """Pool all physical-member predictions; case_outputs preserves graph boundaries."""
    ps = np.concatenate([row["probs"] for row in case_outputs])
    ys = np.concatenate([row["states"] for row in case_outputs]).astype(int)
    state_values = np.asarray(states)
    damage_y = ys > 0
    p_damage = 1 - ps[:, 0]
    expected = ps @ state_values
    truth = state_values[ys]
    per_member_nll = -np.log(np.clip(ps[np.arange(len(ys)), ys], 1e-12, 1))
    nll = per_member_nll.mean()
    brier = np.mean(np.sum((ps - np.eye(len(states))[ys]) ** 2, axis=1))
    ap, auc = _curve_scores(damage_y, p_damage)
    pred = p_damage >= threshold
    tp = int((pred & damage_y).sum())
    fp = int((pred & ~damage_y).sum())
    fn = int((~pred & damage_y).sum())
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    ece = 0.0
    for left in np.linspace(0, 1, 11)[:-1]:
        right = left + 0.1
        mask = (p_damage >= left) & ((p_damage < right) if right < 1 else (p_damage <= right))
        if mask.any():
            ece += mask.mean() * abs(float(p_damage[mask].mean() - damage_y[mask].mean()))
    q = quantiles(ps, states)
    topk = []
    for row in case_outputs:
        labels = row["states"] > 0
        n_pos = int(labels.sum())
        if n_pos:
            p = 1 - row["probs"][:, 0]
            topk.append(float(labels[np.argsort(-p)[:n_pos]].mean()))
    return {
        "case_count": len(case_outputs), "member_count": len(ys),
        "positive_member_fraction": float(damage_y.mean()),
        "state_nll": float(nll), "state_brier": float(brier),
        "state_nll_damaged": float(per_member_nll[damage_y].mean()) if damage_y.any() else None,
        "damage_binary_brier": float(np.mean((p_damage - damage_y) ** 2)),
        "damage_average_precision": ap, "damage_auroc": auc,
        "damage_ece_10bin": float(ece),
        "expected_damage_mae_all": float(np.abs(expected - truth).mean()),
        "expected_damage_mae_damaged": float(np.abs(expected[damage_y] - truth[damage_y]).mean()) if damage_y.any() else None,
        "interval_90_coverage": float(np.mean((truth >= q[:, 0]) & (truth <= q[:, 2]))),
        "topk_recall_at_true_count": float(np.mean(topk)) if topk else None,
        "threshold": threshold, "precision_at_threshold": precision,
        "recall_at_threshold": recall,
        "f1_at_threshold": 2 * precision * recall / max(precision + recall, 1e-12),
        "false_positives_at_threshold": fp, "false_negatives_at_threshold": fn,
    }
