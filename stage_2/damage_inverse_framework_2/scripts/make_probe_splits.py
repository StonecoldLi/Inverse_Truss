"""Create 30% source-group probe splits for the six topology_transfer splits.

Per plan 1.2: single-seed probe on ~30% of source geometry groups (stratified
by structure type) before committing to full source_train runs. Source_val and
all target partitions are kept unchanged; the probe split keeps the original
protocol/seed/target_structure_type/group_key fields.

Usage:
    python damage_inverse_framework_2/scripts/make_probe_splits.py
"""
from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from truss_inverse2.io import scan_index
from truss_inverse2.splits import load_split

WORKSPACE = Path(__file__).resolve().parents[2]
DATASET_ROOT = WORKSPACE / "test_1" / "dataset_v2"
SPLITS_DIR = WORKSPACE / "damage_inverse_framework_2" / "splits"
OUT_DIR = SPLITS_DIR / "probe30"
FRACTION = 0.30
SEED = 20261029


def main() -> None:
    records = scan_index(DATASET_ROOT)
    by_id = {r.case_id: r for r in records}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = []
    for k in range(1, 7):
        src = SPLITS_DIR / f"topology_{k}_transfer.json"
        split = load_split(src)
        source_train_ids = split["source_train"]
        groups: dict[tuple[int, int], list[int]] = defaultdict(list)
        for cid in source_train_ids:
            groups[by_id[cid].group_key].append(cid)
        rng = random.Random(SEED + k)
        keep_ids: list[int] = []
        by_type: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for key in groups:
            by_type[key[0]].append(key)
        for st, keys in sorted(by_type.items()):
            keys_sorted = sorted(keys)
            rng.shuffle(keys_sorted)
            n_keep = max(1, round(len(keys_sorted) * FRACTION))
            for key in keys_sorted[:n_keep]:
                keep_ids.extend(groups[key])
        keep_ids.sort()
        probe = dict(split)
        probe["source_train"] = keep_ids
        probe["probe"] = {
            "source_train_fraction_of_groups": FRACTION,
            "source_train_cases": len(keep_ids),
            "source_train_groups": int(len(keep_ids) / 8),
            "probe_seed": SEED + k,
            "parent_split": src.name,
        }
        out = OUT_DIR / f"topology_{k}_transfer_probe30.json"
        out.write_text(json.dumps(probe, ensure_ascii=False, indent=2), encoding="utf-8")
        n_full_groups = len(groups)
        summary.append(
            f"topology {k}: {len(keep_ids)} train cases ({len(keep_ids)//8} groups kept "
            f"of {n_full_groups}) -> {out.name}"
        )
        # sanity: kept cases must not belong to target topology
        bad = [cid for cid in keep_ids if by_id[cid].structure_type == k]
        if bad:
            raise SystemExit(f"topology {k}: leaked target cases into source_train: {bad[:5]}")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
