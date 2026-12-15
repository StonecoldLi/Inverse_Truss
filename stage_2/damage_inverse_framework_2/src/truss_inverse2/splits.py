from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from .io import CaseInfo


def _group_records(records: Iterable[CaseInfo]) -> dict[tuple[int, int], list[CaseInfo]]:
    groups: dict[tuple[int, int], list[CaseInfo]] = defaultdict(list)
    for record in records:
        groups[record.group_key].append(record)
    return dict(groups)


def _ids(groups: dict, keys: Iterable[tuple[int, int]]) -> list[int]:
    return sorted(record.case_id for key in keys for record in groups[key])


def interpolation_split(
    records: Iterable[CaseInfo],
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 20260915,
) -> dict:
    """Stratify by topology and split whole geometry groups to prevent pair leakage."""
    groups = _group_records(records)
    by_type: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for key in groups:
        by_type[key[0]].append(key)

    split_keys = {"train": [], "val": [], "test": []}
    rng = random.Random(seed)
    for structure_type, keys in sorted(by_type.items()):
        keys = sorted(keys)
        rng.shuffle(keys)
        n_test = max(1, round(len(keys) * test_fraction))
        n_val = max(1, round(len(keys) * val_fraction))
        split_keys["test"].extend(keys[:n_test])
        split_keys["val"].extend(keys[n_test : n_test + n_val])
        split_keys["train"].extend(keys[n_test + n_val :])

    return {
        "protocol": "grouped_interpolation",
        "seed": seed,
        "group_key": ["structure_type", "geometry_group_id"],
        **{name: _ids(groups, keys) for name, keys in split_keys.items()},
    }


def topology_transfer_split(
    records: Iterable[CaseInfo],
    target_structure_type: int,
    fine_tune_groups: int = 0,
    source_val_fraction: float = 0.1,
    target_val_groups: int = 10,
    seed: int = 20260915,
) -> dict:
    """Leave one topology out, optionally exposing a few complete target groups."""
    groups = _group_records(records)
    source = sorted(key for key in groups if key[0] != target_structure_type)
    target = sorted(key for key in groups if key[0] == target_structure_type)
    if not target:
        raise ValueError(f"No cases for target structure type {target_structure_type}")

    rng = random.Random(seed + target_structure_type)
    rng.shuffle(source)
    rng.shuffle(target)
    n_source_val = max(1, round(len(source) * source_val_fraction))
    if fine_tune_groups + target_val_groups >= len(target):
        raise ValueError("fine_tune_groups + target_val_groups leaves no target test groups")

    target_fine_tune = target[:fine_tune_groups]
    target_val = target[fine_tune_groups : fine_tune_groups + target_val_groups]
    target_test = target[fine_tune_groups + target_val_groups :]
    return {
        "protocol": "topology_transfer",
        "seed": seed,
        "target_structure_type": target_structure_type,
        "group_key": ["structure_type", "geometry_group_id"],
        "source_train": _ids(groups, source[n_source_val:]),
        "source_val": _ids(groups, source[:n_source_val]),
        "target_fine_tune": _ids(groups, target_fine_tune),
        "target_val": _ids(groups, target_val),
        "target_test": _ids(groups, target_test),
    }


def save_split(split: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8")


def load_split(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


