from __future__ import annotations

import argparse
from pathlib import Path

from truss_inverse.io import scan_index
from truss_inverse.splits import interpolation_split, save_split, topology_transfer_split


def main() -> None:
    parser = argparse.ArgumentParser(description="Create leakage-safe train/validation/test splits")
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--seed", type=int, default=20260915)
    parser.add_argument("--fine-tune-groups", type=int, default=10)
    parser.add_argument("--target-val-groups", type=int, default=10)
    args = parser.parse_args()

    records = scan_index(args.dataset_root)
    save_split(interpolation_split(records, seed=args.seed), args.output_dir / "interpolation.json")
    for target_type in range(1, 7):
        split = topology_transfer_split(
            records,
            target_structure_type=target_type,
            fine_tune_groups=args.fine_tune_groups,
            target_val_groups=args.target_val_groups,
            seed=args.seed,
        )
        save_split(split, args.output_dir / f"topology_{target_type}_transfer.json")
    print(f"Wrote grouped interpolation and six topology-transfer protocols to {args.output_dir}")


if __name__ == "__main__":
    main()

