from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from truss_inverse.dataset import FeatureConfig, TrussGraphDataset
from truss_inverse.io import scan_index
from truss_inverse.training import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict member damage with a direct inverse model")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--case-id", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sensor-fraction", type=float)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    if checkpoint["config"]["features"]["task"] != "inverse":
        raise ValueError("truss-predict requires a direct inverse checkpoint")
    model.eval()
    records = scan_index(args.dataset_root)
    feature_values = dict(checkpoint["config"]["features"])
    if args.sensor_fraction is not None:
        feature_values["sensor_fraction_min"] = args.sensor_fraction
        feature_values["sensor_fraction_max"] = args.sensor_fraction
    features = FeatureConfig.from_dict(feature_values)
    data = TrussGraphDataset(records, [args.case_id], features)[0].to(device)
    data.batch = torch.zeros(data.num_nodes, dtype=torch.long, device=device)
    with torch.no_grad():
        output = model(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            ["element_id", "damage_probability", "estimated_damage_ratio", "true_damage_ratio"]
        )
        for member_id, probability, estimate, truth in zip(
            data.member_id,
            output["damage_probability"],
            output["damage_ratio"],
            data.y_damage,
        ):
            writer.writerow([int(member_id), float(probability), float(estimate), float(truth)])
    print(f"Prediction written to {args.output}")


if __name__ == "__main__":
    main()
