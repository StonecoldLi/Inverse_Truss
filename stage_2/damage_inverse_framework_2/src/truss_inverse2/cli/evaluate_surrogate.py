from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from truss_inverse2.dataset import FeatureConfig, TrussV2Dataset
from truss_inverse2.io import scan_index
from truss_inverse2.metrics import summarize_inverse
from truss_inverse2.splits import load_split
from truss_inverse2.surrogate_inversion import invert_with_surrogate
from truss_inverse2.training import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description="Costly surrogate-inversion evaluation")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--partition", default="test")
    parser.add_argument("--max-cases", type=int, help="Exploration only; report selected IDs")
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--restarts", type=int, default=4)
    parser.add_argument("--displacement-sigma", type=float, required=True)
    parser.add_argument("--log-frequency-sigma", type=float, required=True)
    parser.add_argument("--prior-damage", type=float, default=0.04)
    parser.add_argument("--kl-weight", type=float, default=0.1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.max_cases is not None and args.max_cases < 1:
        parser.error("--max-cases must be positive")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    if checkpoint["config"]["features"]["task"] != "forward":
        raise ValueError("forward checkpoint required")
    features = FeatureConfig.from_dict(checkpoint["config"]["features"])
    ids = load_split(args.split).get(args.partition)
    if not ids:
        raise ValueError(f"empty partition: {args.partition}")
    ids = ids[:args.max_cases] if args.max_cases is not None else ids
    dataset = TrussV2Dataset(scan_index(args.dataset_root), ids, features)
    cases = []
    for i, case_id in enumerate(ids):
        data = dataset[i].to(device)
        data.batch = torch.zeros(data.num_nodes, dtype=torch.long, device=device)
        probs, _ = invert_with_surrogate(model, data, features.states, steps=args.steps,
                                         restarts=args.restarts, displacement_sigma=args.displacement_sigma,
                                         log_frequency_sigma=args.log_frequency_sigma,
                                         prior_damage=args.prior_damage, kl_weight=args.kl_weight,
                                         seed=20260915 + case_id)
        cases.append({"probs": probs, "states": data.y_state.cpu().numpy()})
        if (i + 1) % 10 == 0:
            print(f"Inverted {i + 1}/{len(ids)} cases", flush=True)
    result = {"checkpoint": str(args.checkpoint), "case_ids": ids,
              "metrics": summarize_inverse(cases, features.states),
              "warning": "Uncalibrated variational plausibility; compare with direct model cautiously."}
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
