"""S3-01 v1.1 M4. Only read the two open development registers on disk.

Rows are dictionaries, one per graph. Use globally scoped keys and a resolved
lineage_id for any additional source relation. The caller must supply provenance
and compute fingerprints from authorized inputs. This checker cannot certify
their authenticity or rule out unregistered near-duplicates.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
SOURCES = ("Phase_3/stage_1/Stage1_Framework/split.csv",
           "Phase_3/stage_3/S3-01/work/split.csv")
REQUIRED = ("g", "parent", "role", "fold")
KEYS = ("g", "parent", "project_id", "geometry_id", "inputs_sha", "lineage_id")
MISSING = {"", "-", "--", "–", "—", "?", "na", "n/a", "n.a.", "<na>", "null",
           "none", "nan", "unknown", "missing", "tbd", "未知", "不详", "缺失", "未填", "无"}
SCHEMA = "degree-length_um-EA_N-v1"


def key(value):
    token = str(value).strip()
    return "" if token.casefold() in MISSING else token


def fingerprint(nodes_m, members_N):
    """nodes_m maps node IDs to (x,y,z) metres. Members are (id1,id2,EA_N).

    Compare joint (length, EA) bins, rounded to nearest integer, ties to even.
    Bin-boundary effects can change a fingerprint even after a rigid motion.
    """
    coords = {k: tuple(map(float, xyz)) for k, xyz in nodes_m.items()}
    if not coords or any(len(v) != 3 or not all(map(math.isfinite, v))
                         for v in coords.values()):
        raise ValueError("invalid 3D nodes")
    degree = dict.fromkeys(coords, 0)
    edges = []
    for a, b, ea in members_N:
        if a not in coords or b not in coords:
            raise ValueError("missing endpoint")
        um, ea = math.dist(coords[a], coords[b]) * 1_000_000, float(ea)
        if not (math.isfinite(um) and math.isfinite(ea) and round(um) > 0 and round(ea) > 0):
            raise ValueError("invalid or sub-resolution member")
        degree[a] += 1
        degree[b] += 1
        edges.append((round(um), round(ea)))
    if not edges:
        raise ValueError("missing members")
    payload = [SCHEMA, len(coords), len(edges), sorted(degree.values()), sorted(edges)]
    return hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def check_lineage(rows, require_fingerprint=False):
    """Check registered relations transitively. 'clear' covers supplied keys only."""
    rows = [{k: key(v) for k, v in r.items()} for r in rows]
    links = list(range(len(rows)))
    owner, matches = {}, []
    holds, rejects = [], []
    if not rows:
        holds.append("empty register")

    def find(i):
        while i != links[i]:
            links[i] = links[links[i]]
            i = links[i]
        return i

    for i, row in enumerate(rows):
        missing = [k for k in REQUIRED if not row.get(k)]
        if missing:
            holds.append(f"row {i+1} missing {','.join(missing)}")
        for field in KEYS:
            if not row.get(field):
                continue
            j = owner.setdefault((field, row[field]), i)
            if i != j:
                links[find(i)] = find(j)
                matches.append([j+1, i+1, field])
                if field == "g":
                    rejects.append(f"duplicate g {row[field]}")

    groups, seen = defaultdict(list), defaultdict(list)
    for i, row in enumerate(rows):
        groups[find(i)].append(row)
        fp = row.get("fingerprint", "")
        if fp and re.fullmatch("[0-9a-f]{64}", fp):
            seen[fp].append(i)
        elif require_fingerprint or fp:
            holds.append(f"row {i+1} missing or invalid fingerprint")

    for component in groups.values():
        for field in ("role", "fold"):
            if len({r[field] for r in component if r.get(field)}) > 1:
                names = sorted(r.get("g") or "?" for r in component)
                rejects.append(f"cross-{field} {','.join(names)}")
    for indices in seen.values():
        if len({find(i) for i in indices}) > 1:
            names = sorted(rows[i].get("g") or "?" for i in indices)
            holds.append(f"fingerprint review {','.join(names)}")
    return {"status": "reject" if rejects else "hold" if holds else "clear",
            "rows": len(rows), "groups": len(groups), "matches_1_based": matches,
            "rejects": rejects, "holds": holds}


def check_training_entry(training, development, *, registered):
    """One row per mother. Supply the approved 30-row split as registered.

    Rows carry fingerprints computed with fingerprint() for both roles.
    The caller must confirm register versions, raw source identities and all
    unresolved variants before any training. No files are opened here.
    """
    train, dev, ref = map(list, (training, development, registered))
    result = check_lineage(train + dev, require_fingerprint=True)
    holds = result["holds"]
    for part, role, n in ((train, "train", 25), (dev, "dev", 30), (ref, "dev", 30)):
        if len(part) != n or any(key(r.get("role")) != role for r in part):
            holds.append(f"require {n} {role} mothers with correct role")
    if result["groups"] != 55:
        holds.append("require 55 distinct registered groups")

    identity_fields = ("g", "parent", "project_id", "geometry_id", "inputs_sha", "role", "fold")
    if any(key(r.get("lineage_id")) for r in ref):
        identity_fields += ("lineage_id",)

    def identities(part):
        return sorted(tuple(key(r.get(k)) for k in identity_fields) for r in part)

    if identities(dev) != identities(ref):
        holds.append("development register mismatch")
    if holds and result["status"] == "clear":
        result["status"] = "hold"
    return result


def require(ok, message):
    if not ok:
        raise ValueError(message)


def audit_development():
    files, inputs = [], []
    for path in SOURCES:
        raw = (ROOT / path).read_bytes()
        records = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
        files.append({"path": path, "sha256": hashlib.sha256(raw).hexdigest(),
                      "rows": len(records), "mode": "read-only"})
        inputs.append(records)
    original, split = inputs
    for records in inputs:
        require([r["g"] for r in records] == list(map(str, range(25, 55))), "g order")
        require(Counter(r["fold"] for r in records) == {"0": 10, "1": 10, "2": 10}, "fold")
        result = check_lineage(records)
        require(result["status"] == "clear" and result["groups"] == 30, result)

    common = "g tag parent project_id geometry_id family scale role inputs_sha fold design members free_z".split()
    for line, (src, dst) in enumerate(zip(original, split), 2):
        g, n = int(src["g"]), int(src["free_z"])
        design = int(g in (35, 45))
        z, xyz = (55*n+99)//100, (35*n+99)//100
        expected = {k: src[k] for k in common}
        require(all(key(v) for v in expected.values()), f"empty G#L{line}")
        require(src["role"] == "dev" and int(src["design"]) == design and
                src["family"] == ("C1", "C2", "F1")[(g-25)//10], f"source G#L{line}")
        expected.update(source=f"G#L{line}", exposure="设计已见" if design else "开发已见",
                        cluster=src["parent"], primary30=1, sensitivity28=1-design,
                        cylinder10=int(g < 35), s307=int(g == 35), s306_train=0,
                        p_Z55=z, p_XYZ35=xyz, scalars_Z55=4*z, scalars_XYZ35=12*xyz,
                        scalars_3load_XYZ35=18*xyz)
        require(dst == {k: str(v) for k, v in expected.items()}, f"mismatch G#L{line}")
    fields = "members free_z p_Z55 p_XYZ35 scalars_Z55 scalars_XYZ35 scalars_3load_XYZ35".split()
    totals = {k: sum(int(r[k]) for r in split) for k in fields}
    return {"inputs": files, "keys": "G25–G54, L2–31 in both files", "columns_checked": len(split[0]),
            "split": result, "totals": totals, "fold_sizes": [10, 10, 10],
            "real_training_entry": "未测。缺 25 图训练名册核验及两侧授权几何与 EA 指纹，S3-06 训练前另核。",
            "scope": "两册 30 图名册一致。本次没有核验图实体、未登记变体或近重复。"}


def synthetic_cases():
    outcomes = {}

    def test(name, result, status, groups, reason=None):
        require(result["status"] == status and result["groups"] == groups, (name, result))
        if reason:
            require(any(reason in s for s in result["holds"]+result["rejects"]), (name, result))
        outcomes[name] = result

    a = dict(g="A", parent="pa", role="dev", fold=0, project_id="p", geometry_id="")
    b = dict(g="B", parent="pb", role="dev", fold=1, project_id="q", geometry_id="")
    c = dict(g="C", parent="pc", role="dev", fold=1, project_id="r", geometry_id="gc")
    test("blank", check_lineage([a, b]), "clear", 2)
    test("placeholders", check_lineage([dict(a, geometry_id=" N/A ", inputs_sha="—"),
                                      dict(b, geometry_id="N/A", inputs_sha="—")]), "clear", 2)
    for field in REQUIRED:
        test("missing_"+field, check_lineage([a, dict(b, **{field: "NULL"})]), "hold", 2, field)
    for field in ("parent", "project_id", "inputs_sha", "lineage_id"):
        pair = [dict(r, **{field: "common"}) for r in [a, b]]
        test("across_fold_"+field, check_lineage(pair), "reject", 1, "cross-fold")
    chain = [a, dict(b, fold=0, project_id="p", geometry_id="gc"), c]
    for order, rows in enumerate((chain, chain[::-1])):
        test(f"two_hops_{order}", check_lineage(rows), "reject", 1, "cross-fold A,B,C")
    test("variants_together", check_lineage([a, dict(b, fold="0", parent="pa")]), "clear", 1)
    test("duplicate_id", check_lineage([a, a]), "reject", 1, "duplicate g")

    nodes = {0: (0, 0, 0), 1: (2, 0, 0), 2: (1, 3, 1)}
    edges = [(0, 1, 50), (1, 2, 65)]
    original = fingerprint(nodes, edges)
    relabel = {0: 41, 1: 8, 2: 3}
    alternative = [(relabel[j], relabel[i], ea) for i, j, ea in edges[::-1]]
    test("aliases_only_blind_spot", check_lineage([dict(a, geometry_id="ga", inputs_sha="ha"),
                                                  dict(b, geometry_id="gb", inputs_sha="hb")]), "clear", 2)
    for sign, name in ((1, "rotate"), (-1, "reflect")):
        moved = {relabel[k]: (-y+10, x-1, sign*z+3) for k, (x, y, z) in nodes.items()}
        copy = fingerprint(moved, alternative)
        require(copy == original, name)
        test(name+"_translate_relabel", check_lineage([
            dict(a, geometry_id="ga", inputs_sha="ha", fingerprint=original),
            dict(b, geometry_id="gb", inputs_sha="hb", fingerprint=copy)], True),
            "hold", 2, "fingerprint review")
    # One connected cycle vs two disconnected triangles. Both have six unit edges.
    cycle = {i: (math.cos(i*math.pi/3), math.sin(i*math.pi/3), 0) for i in range(6)}
    triangles = {i: (math.cos(i*2*math.pi/3)/math.sqrt(3),
                     math.sin(i*2*math.pi/3)/math.sqrt(3), i//3) for i in range(6)}
    fp1 = fingerprint(cycle, [(i, (i+1)%6, 50) for i in range(6)])
    fp2 = fingerprint(triangles, [(i, i//3*3+(i+1)%3, 50) for i in range(6)])
    require(fp1 == fp2, "nonisomorphic collision")
    test("cycle_vs_two_triangles", check_lineage([dict(a, fingerprint=fp1),
         dict(b, fingerprint=fp2)], True), "hold", 2, "fingerprint review")

    # Artificial one-member graphs only, no training data.
    def toy(i):
        return dict(g=f"toy{i}", role="train" if i < 25 else "dev", fold=0,
                    parent=f"toy-parent{i}", inputs_sha=f"toy-hash{i}",
                    fingerprint=fingerprint({0: (0, 0, 0), 1: (1+i, 0, 0)}, [(0, 1, 50)]))

    train, dev = [toy(i) for i in range(25)], [toy(i) for i in range(25, 55)]

    def gate(t, d=dev):
        return check_training_entry(t, d, registered=dev)

    test("toy_25_30", gate(train), "clear", 55)
    test("toy_24_30", gate(train[:-1]), "hold", 54, "25 train")
    test("toy_replaced_dev", gate(train, [dict(dev[0], g="other")]+dev[1:]),
         "hold", 55, "register mismatch")
    for field in ("parent", "inputs_sha"):
        test("toy_overlap_"+field, gate([dict(train[0], **{field: dev[0][field]})]+train[1:]),
             "reject", 54, "cross-role")
    test("toy_missing_fp", gate([dict(train[0], fingerprint="")]+train[1:]),
         "hold", 55, "missing or invalid")
    test("toy_fp_overlap", gate([dict(train[0], fingerprint=dev[0]["fingerprint"])]+train[1:]),
         "hold", 55, "fingerprint review")
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true", help="create missing lineage.json only")
    args = parser.parse_args()
    result = {"version": "S3-01 v1.1 M4", "fingerprint_schema": SCHEMA,
              "development": audit_development(), "synthetic": synthetic_cases()}
    data = (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2)+"\n").encode()
    dest = HERE / "lineage.json"
    if args.build and not dest.exists():
        with dest.open("xb") as f:
            f.write(data)
    require(dest.read_bytes() == data, "lineage.json differs, retain original and save a new version")
    print(f"M4 OK | dev 30 | synthetic {len(result['synthetic'])} | real 25/30 NOT TESTED")


if __name__ == "__main__":
    main()
