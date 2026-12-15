from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from truss_inverse2.calibration import apply_temperature
from truss_inverse2.dataset import FeatureConfig, TrussV2Dataset
from truss_inverse2.io import scan_index
from truss_inverse2.metrics import summarize_inverse
from truss_inverse2.splits import load_split
from truss_inverse2.training import load_checkpoint, loader


def main():
    parser = argparse.ArgumentParser(description="Evaluate a distributional inverse checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--partition", default="test")
    parser.add_argument("--max-cases", type=int, help="Use same first N IDs as surrogate evaluation; exploratory only")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--sensor-fraction", type=float)
    parser.add_argument("--displacement-noise-std", type=float)
    parser.add_argument("--frequency-noise-std", type=float)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.max_cases is not None and args.max_cases < 1:
        parser.error("--max-cases must be positive")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    model.eval()
    values = dict(checkpoint["config"]["features"])
    if values["task"] != "inverse":
        raise ValueError("evaluate requires a direct inverse checkpoint")
    if args.sensor_fraction is not None:
        values["sensor_fraction_min"] = args.sensor_fraction
        values["sensor_fraction_max"] = args.sensor_fraction
    for name in ("displacement_noise_std", "frequency_noise_std"):
        value = getattr(args, name)
        if value is not None:
            values[name] = value
    features = FeatureConfig.from_dict(values)
    ids = load_split(args.split).get(args.partition)
    if not ids:
        raise ValueError(f"partition {args.partition!r} absent or empty")
    ids = ids[:args.max_cases] if args.max_cases is not None else ids
    records = scan_index(args.dataset_root)
    dataset = TrussV2Dataset(records, ids, features)
    cases = []
    with torch.no_grad():
        for batch in loader(dataset, args.batch_size):
            batch = batch.to(device)
            result = apply_temperature(model(batch), features.states,
                                       checkpoint.get("temperature", 1.0))
            graph_of_member = batch.batch[batch.member_index[0]]
            for g in range(batch.num_graphs):
                mask = graph_of_member == g
                cases.append({"probs": result["state_probs"][mask].cpu().numpy(),
                              "states": batch.y_state[mask].cpu().numpy()})
    metrics = summarize_inverse(cases, features.states, args.threshold)
    report = {"checkpoint": str(args.checkpoint), "split": str(args.split),
              "partition": args.partition, "temperature": checkpoint.get("temperature", 1.0),
              "case_ids": ids if args.max_cases else None,
              "metrics": metrics,
              "note": "Probability metrics are primary; threshold metrics are diagnostic."}
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
