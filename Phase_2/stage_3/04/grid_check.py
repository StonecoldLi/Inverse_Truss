"""04.1 网格计数。仅读设计与名册，不抽取席位、不创建几何、力或响应。

原候选允许训练见过相同网格，仍需新母组。第二类按 00 的
outside_design_unseen_train 剔除原候选与 S、M 所有形态出现过的尺寸。
清单未规定设计外网格的长宽范围。为给出保守的数量见证，限在同档原设计
与旧 pilot 网格各自的 m、n、m/n 联合取值界内，另列剔除所有 pilot 尺寸后
的余数。此范围只用于计数，不给后续抽样增加条件。近重复、稳定性、模板
可行性均须在实际构造时重核，表内数量不代表合格图数。
"""
import ast
import csv
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path


HERE = Path(__file__).resolve().parent
P2 = HERE.parents[1]
OLD = P2 / "stage_2" / "02"
FAMILIES = ("F1", "C1", "C2")
M_QUOTA = [(8, 9, 9), (9, 8, 9), (9, 9, 8), (8, 9, 9), (9, 8, 9)]


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def bounds_pool(known, lo, hi):
    ms, ns = zip(*known)
    ratios = [Fraction(m, n) for m, n in known]
    low, high = min(ratios), max(ratios)
    return {(m, n) for m in range(min(ms), max(ms) + 1)
            for n in range(min(ns), max(ns) + 1)
            if lo <= 8*m*n <= hi and low <= Fraction(m, n) <= high}


def check():
    design = ast.parse((OLD / "design02.py").read_text(encoding="utf-8-sig"))
    grids, = [ast.literal_eval(item.value) for item in design.body
              if isinstance(item, ast.Assign) and isinstance(item.targets[0], ast.Name)
              and item.targets[0].id == "GRIDS"]
    rules = json.loads((OLD / "rules.json").read_text(encoding="utf-8-sig"))
    assert grids == [list(map(tuple, row)) for row in rules["grid_choices"]] and len(grids) == 5
    pilot = json.loads((P2 / "configs/pilot_36_seats.json").read_text(encoding="utf-8-sig"))["scale_grid"]
    plan = rows(HERE.parent / "00/split_plan.csv")
    train = {r["seat_id"]: r for r in plan if r["role"] == "train"}
    common = {tag for tag, r in train.items() if r["SM_order"]}
    old_tags = {r["seat_id"] for r in plan if r["seat_id"]}
    old_groups = {r["parent"] for r in plan if r["parent"]}
    quotas = [r for r in plan if r["kind"] == "quota_only"]
    assert len(train) == 130 and len(common) == 78 and len(quotas) == 60
    assert all(not r["seat_id"] and not r["parent"] for r in quotas)

    split = rows(HERE / "scale_split.csv")
    assert len(split) == 130 and {int(r["position"]) for r in split} == set(range(130))
    assert {r["S_tag"] for r in split} == train.keys()
    assert len({r["M_parent"] for r in split}) == len({r["M_tag"] for r in split}) == 130
    exposure = {"S": [], "M": []}
    for r in split:
        old = train[r["S_tag"]]
        fields = ("parent", "family", "scale", "m", "n")
        assert all(r["S_" + k] == old[k] for k in fields)
        assert int(r["shared"]) == int(r["S_tag"] in common)
        if r["S_tag"] in common:
            assert all(r["M_" + k] == r["S_" + k] for k in ("tag", *fields))
        else:
            assert r["M_tag"] and r["M_parent"] and r["M_scale"] in ("S4", "S5")
            assert r["M_tag"] not in old_tags and r["M_parent"] not in old_groups
        for arm, points in exposure.items():
            f, scale = r[arm+"_family"], r[arm+"_scale"]
            m, n = int(r[arm+"_m"]), int(r[arm+"_n"])
            lo, hi = pilot[scale]["members_inclusive"]
            assert f in FAMILIES and lo <= 8*m*n <= hi
            points.append((f, scale, (m, n)))
    union = {pair for points in exposure.values() for _, _, pair in points}
    output = []
    for i, grid in enumerate(grids):
        scale = f"S{i+1}"
        lo, hi = pilot[scale]["members_inclusive"]
        original = set(grid)
        early = {tuple(pilot[scale][k]) for k in ("regular", "aspect", "thickness", "boundary")}
        pool = bounds_pool(original | early, lo, hi)
        assert len(original) == 5 and original | early <= pool
        unseen = pool - original - union
        for j, family in enumerate(FAMILIES):
            q = [r for r in quotas if r["family"] == family and r["scale"] == scale]
            assert all(r["bar_band"] == f"{lo}-{hi}" for r in q)
            assert Counter((r["grid_class"], r["slot"]) for r in q) == Counter(
                (kind, slot) for kind in ("design", "outside_design_unseen_train") for slot in ("1", "2"))
            s, m = ([p for f, k, p in points if (f, k) == (family, scale)]
                    for points in (exposure["S"], exposure["M"]))
            assert len(s) == rules["quota"]["train"][j][i] and len(m) == M_QUOTA[i][j]
            output.append(dict(family=family, scale=scale, bar_band=f"{lo}-{hi}",
                               S_graphs=len(s), M_graphs=len(m), S_grids=len(set(s)), M_grids=len(set(m)),
                               SM_cell_grids=len(set(s+m)), SM_all_families_grids_in_pool=len(pool & union),
                               bounded_pool=len(pool), design=len(original), design_seen_any=len(original & union),
                               outside_design_unseen_train=len(unseen), also_excluding_pilot=len(unseen-early),
                               design_quota=2, unseen_quota=2, design_gap=max(0, 2-len(original)),
                               unseen_gap=max(0, 2-len(unseen)), physical_admission="unverified"))
    return output


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O to keep checks active")
    result = check()
    with (HERE / "grid_reserve.csv").open("w", encoding="utf-8", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    gaps = [r for r in result if r["design_gap"] or r["unseen_gap"]]
    if gaps:
        raise SystemExit(f"Grid count shortfall {gaps}")
    print(f"{len(result)} cells, 2+2 quota counts feasible. No physical admission evaluated.")
