from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from truss_inverse2.cli.predict import write_distribution_csv
from truss_inverse2.dataset import FeatureConfig, TrussV2Dataset
from truss_inverse2.io import scan_index
from truss_inverse2.surrogate_inversion import invert_with_surrogate
from truss_inverse2.training import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description="Invert response through a trained forward GNN")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--case-id", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--restarts", type=int, default=4)
    parser.add_argument("--displacement-sigma", type=float, required=True,
                        help="Held-out forward residual SD in normalized displacement units")
    parser.add_argument("--log-frequency-sigma", type=float, required=True,
                        help="Held-out forward residual SD in log-frequency units")
    parser.add_argument("--prior-damage", type=float, default=0.04)
    parser.add_argument("--kl-weight", type=float, default=0.1)
    parser.add_argument("--include-truth", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    if checkpoint["config"]["features"]["task"] != "forward":
        raise ValueError("surrogate inversion requires a forward_gnn checkpoint")
    features = FeatureConfig.from_dict(checkpoint["config"]["features"])
    data = TrussV2Dataset(scan_index(args.dataset_root), [args.case_id], features)[0].to(device)
    data.batch = torch.zeros(data.num_nodes, dtype=torch.long, device=device)
    probabilities, details = invert_with_surrogate(
        model, data, features.states, steps=args.steps, restarts=args.restarts,
        prior_damage=args.prior_damage, displacement_sigma=args.displacement_sigma,
        log_frequency_sigma=args.log_frequency_sigma, kl_weight=args.kl_weight)
    write_distribution_csv(args.output, data.member_id.cpu().numpy(), probabilities,
                           features.states, data.y_damage.cpu().numpy() if args.include_truth else None)
    args.output.with_suffix(".diagnostics.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    print(f"Wrote heuristic member distributions to {args.output}; inspect diagnostics and calibration warning.")


if __name__ == "__main__":
    main()
