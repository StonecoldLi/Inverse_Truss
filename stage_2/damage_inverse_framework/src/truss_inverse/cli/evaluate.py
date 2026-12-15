from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch_geometric.loader import DataLoader

from truss_inverse.dataset import FeatureConfig, TrussGraphDataset
from truss_inverse.io import scan_index
from truss_inverse.splits import load_split
from truss_inverse.training import evaluate, load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on any saved split partition")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--partition", default="test")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--sensor-fraction", type=float)
    parser.add_argument("--displacement-noise-std", type=float)
    parser.add_argument("--frequency-noise-std", type=float)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    config = checkpoint["config"]
    split = load_split(args.split)
    if not split.get(args.partition):
        raise ValueError(f"Partition {args.partition!r} is empty or absent")
    records = scan_index(args.dataset_root)
    feature_values = dict(config["features"])
    if args.sensor_fraction is not None:
        feature_values["sensor_fraction_min"] = args.sensor_fraction
        feature_values["sensor_fraction_max"] = args.sensor_fraction
    if args.displacement_noise_std is not None:
        feature_values["displacement_noise_std"] = args.displacement_noise_std
    if args.frequency_noise_std is not None:
        feature_values["frequency_noise_std"] = args.frequency_noise_std
    features = FeatureConfig.from_dict(feature_values)
    dataset = TrussGraphDataset(records, split[args.partition], features)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    metrics = evaluate(model, loader, features.task, config["loss"], device)
    result = {
        "checkpoint": str(args.checkpoint),
        "split": str(args.split),
        "partition": args.partition,
        "case_count": len(dataset),
        "metrics": metrics,
    }
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
