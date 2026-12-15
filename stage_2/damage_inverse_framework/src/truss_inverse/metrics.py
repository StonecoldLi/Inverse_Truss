from __future__ import annotations

import torch


def inverse_batch_statistics(output: dict, data, threshold: float = 0.5) -> dict[str, float]:
    target = data.y_damage_binary.bool()
    prediction = output["damage_probability"] >= threshold
    tp = int((prediction & target).sum())
    fp = int((prediction & ~target).sum())
    fn = int((~prediction & target).sum())
    tn = int((~prediction & ~target).sum())
    severity_abs_error = float(torch.abs(output["damage_ratio"] - data.y_damage).sum())
    member_graph = data.batch[data.member_index[0]]
    graph_count = int(member_graph.max()) + 1
    exact_graphs = 0
    topk_recall_sum = 0.0
    for graph_id in range(graph_count):
        graph_mask = member_graph == graph_id
        graph_target = target[graph_mask]
        graph_prediction = prediction[graph_mask]
        exact_graphs += int(torch.equal(graph_target, graph_prediction))
        positives = int(graph_target.sum())
        if positives:
            scores = output["damage_probability"][graph_mask]
            top_indices = torch.topk(scores, k=positives).indices
            topk_recall_sum += float(graph_target[top_indices].float().mean())
        else:
            topk_recall_sum += float(not graph_prediction.any())
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "severity_abs_error_sum": severity_abs_error,
        "edge_count": int(target.numel()),
        "exact_graphs": exact_graphs,
        "topk_recall_sum": topk_recall_sum,
        "graph_count": graph_count,
    }


def finalize_inverse_statistics(stats: dict[str, float]) -> dict[str, float]:
    tp, fp, fn = stats["tp"], stats["fp"], stats["fn"]
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    return {
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "edge_accuracy": (tp + stats["tn"]) / max(tp + fp + fn + stats["tn"], 1),
        "damage_mae": stats["severity_abs_error_sum"] / max(stats["edge_count"], 1),
        "exact_graph_accuracy": stats["exact_graphs"] / max(stats["graph_count"], 1),
        "topk_localization_recall": stats["topk_recall_sum"] / max(stats["graph_count"], 1),
    }


def add_statistics(total: dict[str, float], update: dict[str, float]) -> None:
    for key, value in update.items():
        total[key] = total.get(key, 0.0) + value
