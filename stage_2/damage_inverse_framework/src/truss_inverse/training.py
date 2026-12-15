from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch_geometric.loader import DataLoader

from .losses import forward_loss, inverse_loss
from .metrics import add_statistics, finalize_inverse_statistics, inverse_batch_statistics
from .models import EdgeDamageGNN, EdgeMLPBaseline, ForwardSurrogate


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def infer_dimensions(sample) -> dict[str, int]:
    return {
        "node_dim": int(sample.x.shape[1]),
        "edge_dim": int(sample.edge_attr.shape[1]),
        "global_dim": int(sample.global_features.shape[1]),
        "n_modes": int(sample.y_freq.shape[1]),
    }


def build_model(task: str, model_config: dict, dimensions: dict[str, int]) -> nn.Module:
    config = dict(model_config)
    name = config.pop("name")
    kwargs = {**dimensions, **config}
    if task == "inverse":
        kwargs.pop("n_modes", None)
        if name == "edge_gnn":
            return EdgeDamageGNN(**kwargs)
        if name == "edge_mlp":
            return EdgeMLPBaseline(**kwargs)
    elif task == "forward" and name == "forward_gnn":
        return ForwardSurrogate(**kwargs)
    raise ValueError(f"Unsupported task/model combination: {task}/{name}")


def make_loaders(train_dataset, val_dataset, config: dict) -> tuple[DataLoader, DataLoader]:
    workers = int(config.get("num_workers", 0))
    common = {
        "batch_size": int(config.get("batch_size", 32)),
        "num_workers": workers,
        "pin_memory": bool(config.get("pin_memory", torch.cuda.is_available())),
        "persistent_workers": workers > 0,
    }
    return (
        DataLoader(train_dataset, shuffle=True, **common),
        DataLoader(val_dataset, shuffle=False, **common),
    )


def _run_epoch(model, loader, task: str, loss_config: dict, device, optimizer=None) -> dict:
    training = optimizer is not None
    model.train(training)
    loss_totals: dict[str, float] = {}
    inverse_stats: dict[str, float] = {}
    batches = 0
    for data in loader:
        data = data.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            output = model(data)
            losses = (
                inverse_loss(output, data, loss_config)
                if task == "inverse"
                else forward_loss(output, data, loss_config)
            )
            if training:
                losses["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(loss_config.get("grad_clip", 5.0)))
                optimizer.step()
        for key, value in losses.items():
            loss_totals[key] = loss_totals.get(key, 0.0) + float(value)
        if task == "inverse":
            add_statistics(inverse_stats, inverse_batch_statistics(output, data))
        batches += 1
    result = {key: value / max(batches, 1) for key, value in loss_totals.items()}
    if task == "inverse":
        result.update(finalize_inverse_statistics(inverse_stats))
    return result


def evaluate(model, loader, task: str, loss_config: dict, device) -> dict:
    return _run_epoch(model, loader, task, loss_config, device, optimizer=None)


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    task: str,
    training_config: dict,
    loss_config: dict,
    device: torch.device,
) -> tuple[nn.Module, list[dict]]:
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=float(training_config.get("learning_rate", 1e-3)),
        weight_decay=float(training_config.get("weight_decay", 1e-5)),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=int(training_config.get("lr_patience", 10))
    )
    best_state = copy.deepcopy(model.state_dict())
    best_loss = float("inf")
    stale = 0
    history: list[dict] = []
    for epoch in range(1, int(training_config.get("epochs", 300)) + 1):
        train_metrics = _run_epoch(model, train_loader, task, loss_config, device, optimizer)
        val_metrics = _run_epoch(model, val_loader, task, loss_config, device)
        scheduler.step(val_metrics["loss"])
        row = {"epoch": epoch, "train": train_metrics, "val": val_metrics}
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))
        if val_metrics["loss"] < best_loss:
            best_loss = val_metrics["loss"]
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= int(training_config.get("early_stopping_patience", 35)):
            break
    model.load_state_dict(best_state)
    return model, history


def freeze_for_transfer(model: nn.Module, strategy: str) -> None:
    if strategy == "all":
        return
    if strategy not in {"decoder_only", "last_block"}:
        raise ValueError("freeze strategy must be all, decoder_only, or last_block")
    for parameter in model.parameters():
        parameter.requires_grad = False
    trainable_names = ("edge_decoder", "frequency_head", "displacement_head", "global_encoder")
    if strategy == "last_block":
        if not hasattr(model, "blocks"):
            raise ValueError("last_block transfer requires a message-passing model")
        trainable_names += ("blocks.%d" % (len(model.blocks) - 1),)
    for name, parameter in model.named_parameters():
        if name.startswith(trainable_names):
            parameter.requires_grad = True


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    config: dict,
    dimensions: dict,
    history: list[dict],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "config": config,
            "dimensions": dimensions,
            "history": history,
        },
        path,
    )


def load_checkpoint(path: str | Path, device: torch.device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    task = checkpoint["config"]["features"]["task"]
    model = build_model(task, checkpoint["config"]["model"], checkpoint["dimensions"])
    model.load_state_dict(checkpoint["model_state"])
    return model.to(device), checkpoint
