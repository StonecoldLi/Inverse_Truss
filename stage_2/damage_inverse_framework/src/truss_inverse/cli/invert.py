from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from truss_inverse.dataset import FeatureConfig, TrussGraphDataset
from truss_inverse.io import scan_index
from truss_inverse.training import load_checkpoint, seed_everything


def _objective(model, base_data, target_disp, target_freq, sensor_dof, config, seed):
    torch.manual_seed(seed)
    n_members = base_data.member_attr.shape[0]
    maximum = float(config["max_damage"])
    damage = torch.nn.Parameter(torch.rand(n_members, device=base_data.x.device) * 0.02)
    optimizer = torch.optim.Adam([damage], lr=float(config["learning_rate"]))
    best = (float("inf"), None)
    geometry_attr = base_data.member_attr[:, :-1].detach()

    for _ in range(int(config["steps"])):
        optimizer.zero_grad(set_to_none=True)
        candidate = base_data.clone()
        member_attr = torch.cat([geometry_attr, damage[:, None]], dim=1)
        candidate.member_attr = member_attr
        candidate.edge_attr = torch.cat([member_attr, member_attr], dim=0)
        prediction = model(candidate)
        displacement_error = torch.mean(
            (prediction["displacement"][sensor_dof] - target_disp[sensor_dof]) ** 2
        )
        frequency_error = torch.mean((prediction["log_frequency"] - target_freq) ** 2)
        temperature = float(config["sparsity_temperature"])
        sparsity = torch.mean(1.0 - torch.exp(-damage / temperature))
        known_levels = damage.new_tensor([0.0, 0.1, 0.2, 0.3, 0.5])
        level_prior = torch.min(
            (damage[:, None] - known_levels[None, :]) ** 2, dim=1
        ).values.mean()
        loss = (
            float(config["displacement_weight"]) * displacement_error
            + float(config["frequency_weight"]) * frequency_error
            + float(config["sparsity_weight"]) * sparsity
            + float(config["level_prior_weight"]) * level_prior
        )
        value = float(loss.detach())
        if value < best[0]:
            best = (value, damage.detach().clone())
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            damage.clamp_(0.0, maximum)
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description="Invert member damage using a trained forward surrogate")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--case-id", type=int, required=True, help="ANSYS case used as a synthetic observation")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sensor-fraction", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--restarts", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--max-damage", type=float, default=0.6)
    parser.add_argument("--displacement-weight", type=float, default=1.0)
    parser.add_argument("--frequency-weight", type=float, default=1.0)
    parser.add_argument("--sparsity-weight", type=float, default=0.02)
    parser.add_argument("--sparsity-temperature", type=float, default=0.02)
    parser.add_argument("--level-prior-weight", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=20260915)
    args = parser.parse_args()
    if not 0 < args.sensor_fraction <= 1:
        raise ValueError("sensor-fraction must be in (0, 1]")
    if args.steps < 1 or args.restarts < 1 or args.sparsity_temperature <= 0:
        raise ValueError("steps/restarts/temperature must be positive")

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if checkpoint["config"]["features"]["task"] != "forward":
        raise ValueError("Gradient inversion requires a forward-surrogate checkpoint")

    records = scan_index(args.dataset_root)
    feature_config = FeatureConfig.from_dict(checkpoint["config"]["features"])
    data = TrussGraphDataset(records, [args.case_id], feature_config)[0].to(device)
    data.batch = torch.zeros(data.num_nodes, dtype=torch.long, device=device)
    rng = np.random.default_rng(args.seed + args.case_id)
    candidates = torch.flatnonzero(torch.any(data.free_dof > 0.5, dim=1)).cpu().numpy()
    count = max(2, int(round(args.sensor_fraction * len(candidates))))
    selected = rng.choice(candidates, size=min(count, len(candidates)), replace=False)
    node_mask = torch.zeros(data.num_nodes, dtype=torch.bool, device=device)
    node_mask[torch.as_tensor(selected, device=device)] = True
    sensor_dof = node_mask[:, None] & data.free_dof.bool()

    objective_config = vars(args)
    results = [
        _objective(
            model,
            data,
            data.y_disp,
            data.y_freq,
            sensor_dof,
            objective_config,
            args.seed + restart,
        )
        for restart in range(args.restarts)
    ]
    results.sort(key=lambda item: item[0])
    best_loss, best_damage = results[0]
    restart_damage = torch.stack([item[1] for item in results])
    restart_mean = restart_damage.mean(dim=0)
    restart_std = restart_damage.std(dim=0, unbiased=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "element_id",
                "best_damage_ratio",
                "restart_mean",
                "restart_std",
                "true_damage_ratio",
            ]
        )
        for member_id, estimate, mean, std, truth in zip(
            data.member_id, best_damage, restart_mean, restart_std, data.y_damage
        ):
            writer.writerow(
                [int(member_id), float(estimate), float(mean), float(std), float(truth)]
            )
    print(f"Best objective={best_loss:.6g}; result written to {args.output}")


if __name__ == "__main__":
    main()
