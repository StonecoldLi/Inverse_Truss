"""Per-geometry-group bootstrap CIs for a distributional inverse checkpoint.

Statistics unit: complete geometry group (frozen caliber from stage 0).
For each group, aggregate per-case metrics across its variant cases, then
bootstrap over groups (2000 resamples, fixed seed) to get 95% percentile CIs.

Per-case metrics:
  - damage AP (cases with >=1 damaged member only)
  - Top-k recall @ true damage count (cases with damage only)
  - F1 @ threshold 0.5 (all cases; no-damage/no-alarm counts as 1.0)
  - damaged-member expected MAE (cases with damage only)

Usage:
    python damage_inverse_framework_2/scripts/compute_group_cis.py \
        --checkpoint <best.pt> --dataset-root <root> --split <split.json> \
        --partition target_test --output <out.json>
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from truss_inverse2.calibration import apply_temperature
from truss_inverse2.dataset import FeatureConfig, TrussV2Dataset
from truss_inverse2.io import scan_index
from truss_inverse2.splits import load_split
from truss_inverse2.training import load_checkpoint, loader

BOOTSTRAP_SEED = 20261030
N_BOOT = 2000


def average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    order = np.argsort(-scores, kind="stable")
    labels = labels[order]
    n_pos = int(labels.sum())
    if n_pos == 0:
        return float("nan")
    cum = np.cumsum(labels)
    precision = cum / np.arange(1, len(labels) + 1)
    return float((precision * labels).sum() / n_pos)


def f1_case(scores: np.ndarray, labels: np.ndarray, threshold: float) -> float:
    pred = scores >= threshold
    tp = int((pred & (labels == 1)).sum())
    fp = int((pred & (labels == 0)).sum())
    fn = int((~pred & (labels == 1)).sum())
    if tp + fp + fn == 0:
        return 1.0
    return 2 * tp / (2 * tp + fp + fn)


def topk_case(scores: np.ndarray, labels: np.ndarray) -> float:
    k = int(labels.sum())
    if k == 0:
        return float("nan")
    top = np.argsort(-scores, kind="stable")[:k]
    return float(labels[top].sum() / k)


def mae_case(scores: np.ndarray, labels: np.ndarray) -> float:
    mask = labels > 0
    if not mask.any():
        return float("nan")
    return float(np.abs(scores[mask] - labels[mask]).mean())


def bootstrap_ci(values: np.ndarray, seed: int, n_boot: int):
    rng = np.random.default_rng(seed)
    means = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(values), len(values))
        means.append(float(values[idx].mean()))
    means = np.asarray(means)
    return float(values.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--partition", default="target_test")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    model.eval()
    features = FeatureConfig.from_dict(dict(checkpoint["config"]["features"]))
    ids = load_split(args.split).get(args.partition)
    if not ids:
        raise ValueError(f"partition {args.partition!r} absent or empty")
    records = scan_index(args.dataset_root)
    dataset = TrussV2Dataset(records, ids, features)
    case_groups: list[tuple[int, int]] = [  # (case_id, geometry_group_id)
        (r.case_id, r.geometry_group_id) for r in dataset.records
    ]
    per_case: dict[int, dict] = {}
    with torch.no_grad():
        for batch in loader(dataset, 32):
            batch = batch.to(device)
            result = apply_temperature(model(batch), features.states,
                                       checkpoint.get("temperature", 1.0))
            p_damage = (1.0 - result["state_probs"][:, 0]).cpu().numpy()
            expected = result["expected_damage"].cpu().numpy()
            y_damage = batch.y_damage.cpu().numpy()
            graph_of_member = batch.batch[batch.member_index[0]].cpu().numpy()
            case_ids = batch.case_id.cpu().numpy()
            for g in range(batch.num_graphs):
                mask = graph_of_member == g
                cid = int(case_ids[g])
                scores = p_damage[mask]
                labels = y_damage[mask]  # damage ratio > 0 is damaged
                bin_labels = (labels > 0).astype(np.int64)
                exp = expected[mask]
                per_case[cid] = {
                    "ap": average_precision(scores, bin_labels),
                    "topk": topk_case(scores, bin_labels),
                    "f1": f1_case(scores, bin_labels, args.threshold),
                    "mae": mae_case(exp, labels),
                    "n_damaged": int(bin_labels.sum()),
                }
    groups: dict[int, list[dict]] = defaultdict(list)
    for cid, gid in case_groups:
        if cid in per_case:
            groups[gid].append(per_case[cid])
    report: dict = {"group_count": len(groups), "case_count": len(per_case),
                    "bootstrap_seed": BOOTSTRAP_SEED, "n_boot": N_BOOT, "ci": {}}
    for name in ("ap", "topk", "f1", "mae"):
        group_vals = []
        for gid, cases in groups.items():
            vals = [c[name] for c in cases if not np.isnan(c[name])]
            if vals:
                group_vals.append(float(np.mean(vals)))
        if group_vals:
            mean, lo, hi = bootstrap_ci(np.asarray(group_vals), BOOTSTRAP_SEED, N_BOOT)
            report["ci"][name] = {"mean": mean, "ci95_low": lo, "ci95_high": hi,
                                  "groups_used": len(group_vals)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["ci"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
