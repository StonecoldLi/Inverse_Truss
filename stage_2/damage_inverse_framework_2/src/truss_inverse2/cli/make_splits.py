from __future__ import annotations

import argparse
from pathlib import Path

from truss_inverse2.io import scan_index
from truss_inverse2.splits import interpolation_split, save_split, topology_transfer_split


def main():
    parser = argparse.ArgumentParser(description="Create v2 group-disjoint splits")
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--seed", type=int, default=20260915)
    parser.add_argument("--fine-tune-groups", type=int, default=10)
    parser.add_argument("--target-val-groups", type=int, default=10)
    args = parser.parse_args()
    records = scan_index(args.dataset_root)
    save_split(interpolation_split(records, seed=args.seed), args.output_dir / "interpolation.json")
    for structure_type in sorted({r.structure_type for r in records}):
        split = topology_transfer_split(records, structure_type, args.fine_tune_groups,
                                        target_val_groups=args.target_val_groups, seed=args.seed)
        save_split(split, args.output_dir / f"topology_{structure_type}_transfer.json")
    print(f"Wrote grouped interpolation and topology transfer splits to {args.output_dir}")


if __name__ == "__main__":
    main()
