from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from .losses import forward_loss, inverse_loss
from .models import build_model


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def infer_dimensions(data):
    return {"node_dim": int(data.x.shape[1]), "edge_dim": int(data.edge_attr.shape[1]),
            "global_dim": int(data.global_features.shape[1]), "n_modes": int(data.y_freq.shape[1])}


def loader(dataset, batch_size, shuffle=False, num_workers=0):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers, persistent_workers=num_workers > 0)


def epoch(model, batches, task, loss_config, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = {}
    count = 0
    for data in batches:
        data = data.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            output = model(data)
            values = inverse_loss(output, data, loss_config) if task == "inverse" else forward_loss(output, data, loss_config)
            if training:
                values["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(loss_config.get("grad_clip", 5)))
                optimizer.step()
        weight = int(data.num_graphs)
        for key, value in values.items():
            totals[key] = totals.get(key, 0.0) + float(value.detach()) * weight
        count += weight
    return {key: value / max(count, 1) for key, value in totals.items()}


def fit(model, train_loader, val_loader, task, training_config, loss_config, device):
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(training_config.get("learning_rate", 1e-3)),
                                  weight_decay=float(training_config.get("weight_decay", 1e-5)))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=int(training_config.get("lr_patience", 10)))
    selection = "nll" if task == "inverse" else "loss"
    best = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    stale = 0
    history = []
    for step in range(1, int(training_config.get("epochs", 200)) + 1):
        train = epoch(model, train_loader, task, loss_config, device, optimizer)
        val = epoch(model, val_loader, task, loss_config, device)
        scheduler.step(val[selection])
        row = {"epoch": step, "train": train, "val": val, "learning_rate": optimizer.param_groups[0]["lr"]}
        history.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
        if val[selection] < best:
            best = val[selection]
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= int(training_config.get("early_stopping_patience", 30)):
            break
    model.load_state_dict(best_state)
    return model, history


def save_checkpoint(path, model, config, dimensions, history, split_path, temperature=1.0,
                    calibration=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format_version": 2, "model_state": model.state_dict(), "config": config,
                "dimensions": dimensions, "history": history, "split_path": str(split_path),
                "temperature": temperature, "calibration": calibration}, path)
    path.with_name("history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


def load_checkpoint(path, device):
    # Only load checkpoints from a trusted source: torch serialization uses pickle.
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        # PyTorch 1.12 has no weights_only argument.
        checkpoint = torch.load(path, map_location=device)
    if checkpoint.get("format_version") != 2:
        raise ValueError("checkpoint is not a framework_2 checkpoint")
    config = checkpoint["config"]
    model = build_model(config["model"], checkpoint["dimensions"], config["features"]["states"])
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device), checkpoint
