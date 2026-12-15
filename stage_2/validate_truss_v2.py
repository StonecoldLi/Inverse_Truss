"""Validate the text dataset produced by Truss_GNN_Dataset_Generator_Enhanced_v2.inp.

Usage: python validate_truss_v2.py PATH_TO_DATASET_V2 --expected-cases 48
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


AREA0 = 3.0e-4
E0 = 2.10e11
RATIOS = {0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50}
VARIANT_DAMAGE_COUNT = {1: 0, 2: 1, 3: 1, 4: 1, 5: 2, 6: 2, 7: 3, 8: 3}


def check(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def table(path: Path, ncols: int) -> list[list[float]]:
    check(path.is_file(), f"Missing file: {path}")
    lines = path.read_text(encoding="utf-8").splitlines()
    check(bool(lines), f"Empty file: {path}")
    result = []
    for number, line in enumerate(lines[1:], 2):
        if not line.strip():
            continue
        fields = line.split()
        check(len(fields) == ncols, f"{path}:{number}: expected {ncols} fields, got {len(fields)}")
        values = [float(value) for value in fields]
        check(all(math.isfinite(value) for value in values), f"{path}:{number}: non-finite value")
        result.append(values)
    return result


def same_float(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=2e-6, abs_tol=1e-12)


def share_node(a: int, b: int, ends: dict[int, set[int]]) -> bool:
    return bool(ends[a] & ends[b])


def connected(ids: list[int], ends: dict[int, set[int]]) -> bool:
    reached = {ids[0]}
    while True:
        new = reached | {other for old in reached for other in ids if share_node(old, other, ends)}
        if new == reached:
            return len(reached) == len(ids)
        reached = new


def validate(root: Path, expected_cases: int | None) -> dict:
    check(root.is_dir(), f"Dataset folder does not exist: {root}")
    schema_path = root / "dataset_schema.txt"
    check(schema_path.is_file(), "Missing dataset_schema.txt")
    schema = schema_path.read_text(encoding="utf-8")
    check("V2 variants" in schema, "Dataset schema does not describe v2 variants")
    mixed_triple8 = "odd groups = adjacent pair" in schema
    manifest = table(root / "dataset_manifest.txt", 11)
    check(bool(manifest), "No completed cases in manifest")
    if expected_cases is not None:
        check(len(manifest) == expected_cases, f"Expected {expected_cases} cases, found {len(manifest)}")

    case_ids: set[int] = set()
    groups: dict[tuple[int, int], dict[int, tuple]] = defaultdict(dict)
    count_by_type = Counter()
    severity = Counter()
    coverage: dict[tuple[int, int], set[int]] = defaultdict(set)
    multi_combinations: dict[int, set[tuple[int, ...]]] = defaultdict(set)
    load_locations: dict[int, set[tuple[int, ...]]] = defaultdict(set)

    for row in manifest:
        cid, typ, _, group, variant, ndamage, nload, nnode, nelem, nmodes, status = map(round, row)
        check(cid not in case_ids, f"Duplicate case {cid}")
        case_ids.add(cid)
        check(typ in range(1, 7), f"Case {cid}: invalid topology")
        check(variant in VARIANT_DAMAGE_COUNT, f"Case {cid}: invalid variant")
        check(ndamage == VARIANT_DAMAGE_COUNT[variant], f"Case {cid}: wrong damage count")
        check(status == 1, f"Case {cid}: status != 1")
        case = root / f"case_{cid:06d}"
        nodes = table(case / "node_response.txt", 10)
        elements = table(case / "element_response.txt", 9)
        labels = table(case / "damage_label.txt", 3)
        loads = table(case / "load_information.txt", 4)
        modes = table(case / "modal_summary.txt", 8) if nmodes else []
        mode_shapes = table(case / "mode_shapes.txt", 10) if nmodes else []
        mode_energy = table(case / "element_modal_energy.txt", 6) if nmodes else []
        modal_flexibility = table(case / "modal_flexibility.txt", 6) if nmodes else []
        check(len(nodes) == nnode, f"Case {cid}: node count mismatch")
        check(len(elements) == nelem, f"Case {cid}: element count mismatch")
        check(len(loads) == nload, f"Case {cid}: load count mismatch")
        check(len(modes) == nmodes, f"Case {cid}: mode count mismatch")
        check(len(mode_shapes) == nmodes * nnode, f"Case {cid}: mode shape count mismatch")
        check(len(mode_energy) == nmodes * nelem, f"Case {cid}: modal energy count mismatch")
        check(len(modal_flexibility) == nnode, f"Case {cid}: modal flexibility count mismatch")
        check(all(m[1] > 0 for m in modes), f"Case {cid}: non-positive frequency")
        check(len(labels) == max(1, ndamage), f"Case {cid}: label count mismatch")
        if ndamage == 0:
            check(labels == [[0.0, 0.0, 0.0]], f"Case {cid}: healthy label invalid")

        node_ids = {round(n[0]) for n in nodes}
        member_ids = [round(e[0]) for e in elements]
        check(member_ids == list(range(1, nelem + 1)), f"Case {cid}: member IDs not sequential")
        ends = {round(e[0]): {round(e[1]), round(e[2])} for e in elements}
        check(all(pair <= node_ids for pair in ends.values()), f"Case {cid}: invalid endpoint")

        label_map = {round(r[0]): (round(r[1]), r[2]) for r in labels if r[0] > 0}
        check(len(label_map) == ndamage, f"Case {cid}: duplicate damaged member")
        positive_elements = set()
        for elem in elements:
            mid, _, _, length, area, modulus, ratio, kind, _ = elem
            mid, kind = round(mid), round(kind)
            check(length > 0 and area > 0 and modulus > 0, f"Case {cid}: nonphysical member {mid}")
            if ratio > 1e-9:
                positive_elements.add(mid)
                check(mid in label_map, f"Case {cid}: damaged element {mid} missing label")
                check(label_map[mid][0] == kind and same_float(label_map[mid][1], ratio),
                      f"Case {cid}: label and element disagree for {mid}")
                if kind == 1:
                    check(any(same_float(ratio, r) for r in RATIOS), f"Case {cid}: unknown section ratio")
                    check(same_float(area, AREA0 * (1.0 - ratio)) and same_float(modulus, E0),
                          f"Case {cid}: wrong section material for {mid}")
                else:
                    check(kind == 2, f"Case {cid}: unknown damage type")
                    check(same_float(area, AREA0) and same_float(modulus, E0 * (1.0 - ratio)),
                          f"Case {cid}: wrong stiffness material for {mid}")
                severity[round(ratio * 100)] += 1
            else:
                check(kind == 0 and same_float(area, AREA0) and same_float(modulus, E0),
                      f"Case {cid}: healthy member attributes inconsistent")
        check(positive_elements == set(label_map), f"Case {cid}: damage labels do not match elements")

        damaged = list(label_map)
        if variant in (5, 7):
            check(connected(damaged, ends), f"Case {cid}: connected damage variant is disconnected")
        if variant == 8 and group % 2 == 1 and mixed_triple8:
            check(share_node(damaged[0], damaged[1], ends)
                  and not share_node(damaged[0], damaged[2], ends)
                  and not share_node(damaged[1], damaged[2], ends),
                  f"Case {cid}: mixed triple damage pattern invalid")
        if variant == 6 or (variant == 8 and (group % 2 == 0 or not mixed_triple8)):
            check(all(not share_node(a, b, ends) for i, a in enumerate(damaged) for b in damaged[i + 1:]),
                  f"Case {cid}: separated damage variant has adjacent members")
        if ndamage == 1:
            coverage[(typ, nelem)].add(damaged[0])
        elif ndamage > 1:
            multi_combinations[variant].add(tuple(sorted(damaged)))

        load_ids = [round(r[1]) for r in loads]
        check(len(set(load_ids)) == len(load_ids), f"Case {cid}: duplicated load node")
        check(set(load_ids) <= node_ids, f"Case {cid}: invalid load node")
        load_locations[typ].add(tuple(sorted(load_ids)))
        paired_signature = (
            tuple(tuple(n[:8]) for n in nodes),
            tuple((round(e[0]), round(e[1]), round(e[2]), e[3]) for e in elements),
            tuple(tuple(load[1:]) for load in loads),
        )
        check(variant not in groups[(typ, group)], f"Type {typ}, group {group}: duplicate variant")
        groups[(typ, group)][variant] = paired_signature
        count_by_type[typ] += 1

    for key, variants in groups.items():
        check(1 in variants, f"Type/group {key}: missing healthy case")
        if expected_cases is not None:
            check(set(variants) == set(VARIANT_DAMAGE_COUNT),
                  f"Type/group {key}: incomplete eight-case group")
        for variant, signature in variants.items():
            check(signature == variants[1], f"Type/group {key}, variant {variant}: pairing mismatch")

    return {
        "case_count": len(case_ids),
        "group_count": len(groups),
        "cases_by_type": dict(sorted(count_by_type.items())),
        "damage_ratio_percent_counts": dict(sorted(severity.items())),
        "single_member_coverage_by_type_and_size": {
            f"{typ}_{nelem}": f"{len(members)}/{nelem}"
            for (typ, nelem), members in sorted(coverage.items())
        },
        "unique_multi_combinations_by_variant": {
            str(variant): len(combos) for variant, combos in sorted(multi_combinations.items())
        },
        "unique_load_locations_by_type": dict(sorted((t, len(v)) for t, v in load_locations.items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Path to dataset_v2")
    parser.add_argument("--expected-cases", type=int, default=None)
    args = parser.parse_args()
    print(json.dumps(validate(args.dataset, args.expected_cases), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
