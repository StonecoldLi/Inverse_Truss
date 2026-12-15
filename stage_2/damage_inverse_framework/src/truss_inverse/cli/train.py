from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from truss_inverse.dataset import FeatureConfig, TrussGraphDataset
from truss_inverse.io import scan_index
from truss_inverse.splits import load_split
from truss_inverse.training import (
    build_model,
    fit,
    freeze_for_transfer,
    infer_dimensions,
    load_checkpoint,
    make_loaders,
    save_checkpoint,
    seed_everything,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train an inverse model or forward surrogate")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    dataset_root = args.dataset_root or Path(config["dataset_root"])
    split_path = args.split or Path(config["split_path"])
    output_path = args.output or Path(config["output_checkpoint"])
    split = load_split(split_path)
    train_key = config.get("split_keys", {}).get("train", "train")
    val_key = config.get("split_keys", {}).get("val", "val")
    if not split.get(train_key) or not split.get(val_key):
        raise ValueError(f"Split keys {train_key!r}/{val_key!r} are empty or absent")

    seed = int(config.get("seed", 20260915))
    seed_everything(seed)
    records = scan_index(dataset_root)
    feature_config = FeatureConfig.from_dict(config["features"])
    train_dataset = TrussGraphDataset(records, split[train_key], feature_config)
    val_dataset = TrussGraphDataset(records, split[val_key], feature_config)
    dimensions = infer_dimensions(train_dataset[0])
    train_loader, val_loader = make_loaders(train_dataset, val_dataset, config["training"])
    requested_device = config.get("device", "auto")
    if requested_device == "auto":
        requested_device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested_device)

    init_checkpoint = config.get("init_checkpoint")
    if init_checkpoint:
        model, checkpoint = load_checkpoint(init_checkpoint, device)
        if checkpoint["dimensions"] != dimensions:
            raise ValueError("Pretrained checkpoint feature dimensions do not match target data")
        freeze_for_transfer(model, config.get("transfer_strategy", "all"))
    else:
        model = build_model(feature_config.task, config["model"], dimensions)

    model, history = fit(
        model,
        train_loader,
        val_loader,
        feature_config.task,
        config["training"],
        config["loss"],
        device,
    )
    save_checkpoint(output_path, model, config, dimensions, history)
    print(f"Best checkpoint written to {output_path}")


if __name__ == "__main__":
    main()
