from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from truss_inverse2.constants import DEFAULT_STATES
from truss_inverse2.io import healthy_case_map, load_case_arrays, scan_index


def main():
    parser = argparse.ArgumentParser(description="Audit the v2 case structure and labels")
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--deep", action="store_true", help="Parse every case's tables")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    records = scan_index(args.dataset_root)
    groups = defaultdict(list)
    for record in records:
        groups[record.group_key].append(record)
    healthy_case_map(records)
    issues = []
    for key, group in groups.items():
        variants = {r.damage_variant for r in group}
        if variants != set(range(1, 9)):
            issues.append(f"group {key}: variants {sorted(variants)}")
    inspected = records if args.deep else records[::max(1, len(records) // 100)]
    damage_levels = Counter()
    for record in inspected:
        arrays = load_case_arrays(record)
        ratio = arrays["elements"]["damage_ratio"]
        damaged = ratio[ratio > 1e-8]
        if len(damaged) != record.n_damage:
            issues.append(f"case {record.case_id}: element/metadata damage count mismatch")
        label = arrays["damage"]
        label_ids = label["member_id"][label["member_id"] > 0].astype(int)
        actual_ids = arrays["elements"]["element_id"][ratio > 1e-8].astype(int)
        if sorted(label_ids) != sorted(actual_ids):
            issues.append(f"case {record.case_id}: damage_label/element mismatch")
        else:
            lookup = dict(zip(arrays["elements"]["element_id"].astype(int), ratio))
            for member_id, label_ratio in zip(label["member_id"].astype(int), label["damage_ratio"]):
                if member_id > 0 and not np.isclose(lookup[member_id], label_ratio, atol=1e-5):
                    issues.append(f"case {record.case_id}: damage_label ratio mismatch")
        for value in damaged:
            if min(abs(value - x) for x in DEFAULT_STATES) > 1e-4:
                issues.append(f"case {record.case_id}: unknown damage level {value}")
            damage_levels[f"{value:.2f}"] += 1
    report = {
        "dataset_root": str(args.dataset_root), "case_count": len(records),
        "group_count": len(groups), "structure_types": dict(Counter(r.structure_type for r in records)),
        "variant_counts": dict(Counter(r.damage_variant for r in records)),
        "damage_count_cases": dict(Counter(r.n_damage for r in records)),
        "inspected_cases": len(inspected), "positive_member_levels_in_inspected_cases": dict(damage_levels),
        "issues": issues[:100], "issue_count": len(issues),
        "manifest_note": "Case folders are authoritative; top-level APDL manifest/schema may be incomplete in GUI execution.",
    }
    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    if issues:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
