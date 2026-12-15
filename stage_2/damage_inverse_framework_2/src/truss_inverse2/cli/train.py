from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from truss_inverse2.dataset import FeatureConfig, TrussV2Dataset
from truss_inverse2.calibration import fit_temperature
from truss_inverse2.io import scan_index
from truss_inverse2.models import build_model
from truss_inverse2.splits import load_split
from truss_inverse2.training import fit, infer_dimensions, loader, save_checkpoint, seed_everything


def main():
    parser = argparse.ArgumentParser(description="Train probabilistic inverse or forward surrogate")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path)
    parser.add_argument("--split", type=Path)
    parser.add_argument("--train-key")
    parser.add_argument("--val-key")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    dataset_root = args.dataset_root or Path(config["dataset_root"])
    split_path = args.split or Path(config["split_path"])
    output = args.output or Path(config["output_checkpoint"])
    split = load_split(split_path)
    keys = config.get("split_keys", {"train": "train", "val": "val"})
    keys = {"train": args.train_key or keys["train"], "val": args.val_key or keys["val"]}
    config["dataset_root"] = str(dataset_root)
    config["split_path"] = str(split_path)
    config["output_checkpoint"] = str(output)
    config["split_keys"] = keys
    if not split.get(keys["train"]) or not split.get(keys["val"]):
        raise ValueError(f"empty train/val partition: {keys}")
    seed_everything(int(config.get("seed", 20260915)))
    records = scan_index(dataset_root)
    features = FeatureConfig.from_dict(config["features"])
    train_set = TrussV2Dataset(records, split[keys["train"]], features)
    val_set = TrussV2Dataset(records, split[keys["val"]], features)
    dimensions = infer_dimensions(train_set[0])
    device = torch.device(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    model = build_model(config["model"], dimensions, features.states)
    settings = config["training"]
    train_loader = loader(train_set, settings.get("batch_size", 32), True, settings.get("num_workers", 0))
    val_loader = loader(val_set, settings.get("batch_size", 32), False, settings.get("num_workers", 0))
    model, history = fit(model, train_loader, val_loader, features.task, settings, config["loss"], device)
    temperature = 1.0
    calibration = None
    if features.task == "inverse":
        temperature, calibration = fit_temperature(model, val_loader, device)
        print(f"Validation temperature={temperature:.4f}; NLL={calibration}")
    save_checkpoint(output, model, config, dimensions, history, split_path,
                    temperature=temperature, calibration=calibration)
    print(f"Best validation checkpoint: {output}")


if __name__ == "__main__":
    main()
