"""Freeze the 2D cohorts before inference or inspection of responses."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
if (HERE / "vendor").is_dir():
    sys.path.insert(0, str(HERE / "vendor"))
ROOT = HERE.parents[2]
STAGE = ROOT / "stage_2"
FRAMEWORK = STAGE / "damage_inverse_framework_2"
RECORDS = STAGE / "usrp_v0_1/dataset_v2"
FULL = FRAMEWORK / "splits/interpolation.json"
PROBE30 = STAGE / "stage5_usrp_inverse/splits/probe30_interpolation.json"
OLD = STAGE / "阶段6_代理优化反演/metrics/6.1_pipeline_cases.json"
FROZEN = HERE / "frozen_2d_splits.json"
SEED = 20261130


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def record(case_id):
    return read(RECORDS / f"case_{case_id:06d}.json")


def dump(path, value):
    def scalar(obj):
        if isinstance(obj, np.generic):
            return obj.item()
        raise TypeError(f"Cannot serialize {type(obj).__name__}")

    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=scalar)
                    + "\n", encoding="utf-8")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def case_index():
    sys.path.insert(0, str(FRAMEWORK / "src"))
    from truss_inverse2.io import index_by_id, iter_case_dirs, read_case_info

    raw = STAGE / "test_1/dataset_v2"
    return index_by_id(read_case_info(path) for path in iter_case_dirs(raw))


def freeze():
    full, probe = read(FULL), read(PROBE30)
    old = [row["case_id"] for row in read(OLD)["cases"]]
    index = case_index()
    forbidden = {
        "full_train": full["train"], "full_val": full["val"],
        "probe30_train": probe["train"], "probe30_val": probe["val"],
    }
    groups = lambda ids: {index[cid].group_key for cid in ids}
    excluded_groups = groups(old)
    by_group = defaultdict(list)
    for cid in sorted(set(full["test"]) - set(old)):
        key = index[cid].group_key
        if key not in excluded_groups:
            by_group[key].append(cid)
    representative = {case.group_key: case.case_id for case in index.values()
                      if case.n_damage == 0}

    def fingerprint(key):
        rec = record(representative[key])
        geometry = [rec["topology"]["nodes"], rec["topology"]["members"],
                    rec["physics"]["boundary_conditions"]["entries"]]
        return sha256(json.dumps(geometry, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

    rng = np.random.default_rng(SEED)
    cal, evaluation = [], []
    for topology in sorted({key[0] for key in by_group}):
        eligible = [key for key in sorted(by_group) if key[0] == topology]
        if len(eligible) < 8:
            raise ValueError(f"Insufficient held-out groups for topology {topology}")
        selected = [eligible[i] for i in rng.permutation(len(eligible))[:8]]
        for j, key in enumerate(selected):
            healthy = [cid for cid in by_group[key] if index[cid].n_damage == 0]
            if len(healthy) != 1 or {index[cid].n_damage for cid in by_group[key]} != {0, 1, 2, 3}:
                raise ValueError(f"Incomplete evaluation group {key}")
            ids = healthy if j < 4 else by_group[key]
            row = {"group": list(key), "healthy_id": healthy[0], "case_ids": ids,
                   "geometry_support_sha256": fingerprint(key)}
            (cal if j < 4 else evaluation).append(row)
    cohort_ids = [{cid for row in cohort for cid in row["case_ids"]} for cohort in (cal, evaluation)]
    cohort_groups = [groups(ids) for ids in cohort_ids]
    selected_fingerprints = [{r["geometry_support_sha256"] for r in c} for c in (cal, evaluation)]
    assert not cohort_groups[0] & cohort_groups[1]
    assert not selected_fingerprints[0] & selected_fingerprints[1]
    assert not set.union(*cohort_ids) & set(old)
    blocked_groups = {role: groups(ids) for role, ids in forbidden.items()}
    blocked_fingerprints = {key: fingerprint(key) for key in set.union(*blocked_groups.values())}
    audit = {}
    for role, ids in forbidden.items():
        blocked_hashes = {blocked_fingerprints[key] for key in blocked_groups[role]}
        audit[role] = {
            "case_count": len(ids), "group_count": len(blocked_groups[role]),
            "case_overlap": len(set(ids) & set.union(*cohort_ids)),
            "group_overlap": len(blocked_groups[role] & set.union(*cohort_groups)),
            "fingerprint_overlap": len(blocked_hashes & set.union(*selected_fingerprints)),
        }
        assert not any(count for key, count in audit[role].items() if key.endswith("_overlap"))
    return {
        "seed": SEED, "topology_strata": 6, "mother_geometries_per_role_per_topology": 4,
        "source_hashes": {p.relative_to(ROOT).as_posix(): digest(p) for p in (FULL, PROBE30, OLD)},
        "old_cases": old, "old_mother_groups_excluded": sorted(excluded_groups),
        "available_source_test_groups": len(groups(full["test"])),
        "eligible_test_groups_after_exclusion": len(by_group),
        "health_calibration": cal, "evaluation": evaluation, "audit": audit,
        "evaluation_damage_count_histogram": dict(Counter(index[cid].n_damage for cid in cohort_ids[1])),
    }


if __name__ == "__main__":
    dump(FROZEN, freeze())
