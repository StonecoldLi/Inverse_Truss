from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from truss_inverse2.calibration import apply_temperature
from truss_inverse2.dataset import FeatureConfig, TrussV2Dataset
from truss_inverse2.io import scan_index
from truss_inverse2.metrics import quantiles
from truss_inverse2.training import load_checkpoint


def write_distribution_csv(path, member_ids, probabilities, states, true_ratios=None):
    probabilities = np.asarray(probabilities)
    states = np.asarray(states)
    expected = probabilities @ states
    std = np.sqrt((probabilities * (states[None, :] - expected[:, None]) ** 2).sum(axis=1))
    qs = quantiles(probabilities, states)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["element_id", "p_damage", "expected_damage", "damage_std", "q05", "q50", "q95"]
    fields += [f"p_state_{value:.2f}" for value in states]
    if true_ratios is not None:
        fields.append("true_damage_ratio")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for i, member_id in enumerate(member_ids):
            row = [int(member_id), float(1 - probabilities[i, 0]), float(expected[i]),
                   float(std[i]), *[float(x) for x in qs[i]], *[float(x) for x in probabilities[i]]]
            if true_ratios is not None:
                row.append(float(true_ratios[i]))
            writer.writerow(row)


def main():
    parser = argparse.ArgumentParser(description="Export per-member damage distributions")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--case-id", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--include-truth", action="store_true", help="Only for simulated validation")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    if checkpoint["config"]["features"]["task"] != "inverse":
        raise ValueError("predict needs a direct inverse model")
    model.eval()
    features = FeatureConfig.from_dict(checkpoint["config"]["features"])
    data = TrussV2Dataset(scan_index(args.dataset_root), [args.case_id], features)[0].to(device)
    data.batch = torch.zeros(data.num_nodes, dtype=torch.long, device=device)
    with torch.no_grad():
        result = apply_temperature(model(data), features.states,
                                   checkpoint.get("temperature", 1.0))
    write_distribution_csv(args.output, data.member_id.cpu().numpy(),
                           result["state_probs"].cpu().numpy(), features.states,
                           data.y_damage.cpu().numpy() if args.include_truth else None)
    print(f"Wrote {data.member_id.numel()} member distributions to {args.output}")


if __name__ == "__main__":
    main()
