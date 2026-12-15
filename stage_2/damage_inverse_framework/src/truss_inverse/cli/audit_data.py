from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from truss_inverse.io import load_case_arrays, scan_index


def audit(dataset_root: Path, deep: bool = False) -> dict:
    records = scan_index(dataset_root, require_complete=True)
    groups: dict[tuple[int, int], list] = defaultdict(list)
    for record in records:
        groups[record.group_key].append(record)

    issues: list[str] = []
    for key, group in groups.items():
        variants = sorted(record.damage_variant for record in group)
        if variants != [1, 2, 3, 4, 5]:
            issues.append(f"group {key} variants={variants}")
        expected_damage = [0, 1, 1, 2, 3]
        actual_damage = [r.n_damage for r in sorted(group, key=lambda item: item.damage_variant)]
        if actual_damage != expected_damage:
            issues.append(f"group {key} damage_counts={actual_damage}")

    damage_levels: Counter[str] = Counter()
    mode_failures = 0
    deep_pair_failures = 0
    for key, group in groups.items():
        ordered = sorted(group, key=lambda item: item.damage_variant)
        reference = None
        for record in ordered:
            arrays = load_case_arrays(record, n_modes=8)
            levels = arrays["damage"]["damage_ratio"]
            for value in levels[levels > 0]:
                damage_levels[f"{float(value):.2f}"] += 1
            frequencies = arrays["modal"]["frequency_hz"]
            if np.any(frequencies <= 0) or np.any(np.diff(frequencies) <= 0):
                mode_failures += 1
            if deep:
                signature = (
                    arrays["nodes"]["node_id"],
                    arrays["nodes"]["x"],
                    arrays["nodes"]["z"],
                    arrays["nodes"]["load_fx"],
                    arrays["nodes"]["load_fz"],
                    arrays["elements"]["node_i"],
                    arrays["elements"]["node_j"],
                )
                if reference is None:
                    reference = signature
                elif not all(np.allclose(a, b, rtol=1e-9, atol=1e-12) for a, b in zip(reference, signature)):
                    deep_pair_failures += 1

    schema_path = dataset_root / "dataset_schema.txt"
    schema_blank = not schema_path.exists() or not schema_path.read_text(encoding="utf-8").strip()
    manifest_path = dataset_root / "dataset_manifest.txt"
    manifest_rows = 0
    if manifest_path.exists():
        with manifest_path.open("r", encoding="utf-8") as stream:
            manifest_rows = sum(bool(line.strip()) for line in stream)
    return {
        "dataset_root": str(dataset_root.resolve()),
        "case_count": len(records),
        "group_count": len(groups),
        "cases_by_structure_type": dict(sorted(Counter(r.structure_type for r in records).items())),
        "groups_by_structure_type": dict(sorted(Counter(key[0] for key in groups).items())),
        "cases_by_damage_variant": dict(sorted(Counter(r.damage_variant for r in records).items())),
        "cases_by_damage_count": dict(sorted(Counter(r.n_damage for r in records).items())),
        "node_count_range": [min(r.n_nodes for r in records), max(r.n_nodes for r in records)],
        "element_count_range": [min(r.n_elements for r in records), max(r.n_elements for r in records)],
        "damage_level_member_occurrences": dict(sorted(damage_levels.items())),
        "nonpositive_or_unsorted_modal_cases": mode_failures,
        "deep_pair_failures": deep_pair_failures if deep else None,
        "blank_dataset_schema": schema_blank,
        "manifest_row_count": manifest_rows,
        "manifest_matches_case_directories": manifest_rows == len(records),
        "metadata_pairing_issues": issues[:50],
        "passed": not issues and mode_failures == 0 and (not deep or deep_pair_failures == 0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the ANSYS truss dataset")
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--deep", action="store_true", help="also compare geometry/load arrays within pairs")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit(args.dataset_root, args.deep)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
