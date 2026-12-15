from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from truss_inverse2.dataset import FeatureConfig, TrussV2Dataset
from truss_inverse2.io import scan_index
from truss_inverse2.splits import load_split
from truss_inverse2.training import load_checkpoint, loader


def main():
    parser = argparse.ArgumentParser(description="Validate forward surrogate before inversion")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--partition", default="test")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint(args.checkpoint, device)
    if checkpoint["config"]["features"]["task"] != "forward":
        raise ValueError("checkpoint must be forward_gnn")
    model.eval()
    features = FeatureConfig.from_dict(checkpoint["config"]["features"])
    ids = load_split(args.split).get(args.partition)
    if not ids:
        raise ValueError(f"empty partition: {args.partition}")
    dataset = TrussV2Dataset(scan_index(args.dataset_root), ids, features)
    disp_sq = freq_sq = disp_abs = freq_abs = 0.0
    n_disp = n_freq = 0
    with torch.no_grad():
        for batch in loader(dataset, args.batch_size):
            batch = batch.to(device)
            output = model(batch)
            free = batch.free_dof > 0.5
            de = output["displacement"][free] - batch.y_disp[free]
            fe = output["log_frequency"] - batch.y_freq
            disp_sq += float(de.square().sum())
            freq_sq += float(fe.square().sum())
            disp_abs += float(de.abs().sum())
            freq_abs += float(fe.abs().sum())
            n_disp += de.numel()
            n_freq += fe.numel()
    metrics = {"normalized_displacement_rmse": (disp_sq / max(n_disp, 1)) ** 0.5,
               "normalized_displacement_mae": disp_abs / max(n_disp, 1),
               "log_frequency_rmse": (freq_sq / max(n_freq, 1)) ** 0.5,
               "log_frequency_mae": freq_abs / max(n_freq, 1),
               "case_count": len(dataset)}
    rendered = json.dumps(metrics, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
