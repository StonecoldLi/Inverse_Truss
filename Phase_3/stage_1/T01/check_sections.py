"""Read back the T01 beam table and legacy nominal packets by original member ID."""
import csv
import math
from pathlib import Path
import re
import sys

import numpy as np


LEGACY = frozenset((
    "xyz_m connectivity node_ids member_ids member_role fixed free area_m2 E_Pa "
    "density_kg_m3 length_m ball_mass_kg other_mass_kg gravity_m_s2 H__direct_combo__C06_F"
).split()) | {"H__basis__" + b + "_F" for b in ("D", "Lr", "W+X", "W-X", "W+Y", "W-Y", "S_half", "S_full")}
EXTRA = {"nu", "outer_diameter_m", "wall_m"}
TABLE = EXTRA | {"tag", "member_id", "node_i", "node_j", "area_m2", "role"}
TAG = re.compile(r"train_(?:F1|C1|C2)_S[1-5]_[0-9]{2}")


def _require(ok, key, reason):
    if not ok:
        raise ValueError(f"{key}: {reason}")


def _path(root, name):
    p = root / name
    _require(p.resolve() == p and p.is_file(), name, "missing or redirected path")
    return p


def _strings(a, key):
    _require(a.ndim == 1 and a.dtype.kind in "US", key, "expected original string vector")
    return [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in a]


def _check_model(root, tag, rows):
    with np.load(_path(root, f"nominal/{tag}.npz"), allow_pickle=False) as x:
        fields = set(x.files)
        _require(fields.isdisjoint(EXTRA), tag, f"beam fields in legacy packet {fields & EXTRA}")
        _require(fields == LEGACY and len(x.files) == 23, tag, f"legacy fields differ {fields ^ LEGACY}")
        ids = _strings(x["member_ids"], tag + "/member_ids")
        nodes = _strings(x["node_ids"], tag + "/node_ids")
        roles = _strings(x["member_role"], tag + "/member_role")
        ij = x["connectivity"]
        area = x["area_m2"]
    m, n = len(ids), len(nodes)
    _require(m and len(set(ids)) == m and all(ids), tag, "empty or duplicate member ID")
    _require(n and len(set(nodes)) == n and all(nodes), tag, "empty or duplicate node ID")
    _require(len(roles) == m and area.shape == (m,), tag, "role or area dimension")
    _require(ij.shape == (m, 2) and ij.dtype.kind in "iu", tag, "endpoint dimension or type")
    unmatched = set(rows) ^ set(ids)
    _require(not unmatched, tag, f"unmatched member IDs {sorted(unmatched)}")
    for i, member in enumerate(ids):
        key = f"{tag}/{member}"
        r = rows[member]
        a, b = map(int, ij[i])
        _require(0 <= a < n and 0 <= b < n and a != b, key, "invalid connectivity")
        _require((r["node_i"], r["node_j"]) == (nodes[a], nodes[b]), key, "endpoint mismatch")
        _require(r["role"] == roles[i] and roles[i] in ("upper_chord", "lower_chord", "web"),
                 key, "role mismatch")
        try:
            nu, d, t, s = (float(r[f]) for f in ("nu", "outer_diameter_m", "wall_m", "area_m2"))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{key}: nonnumeric section") from exc
        _require(all(map(math.isfinite, (nu, d, t, s, area[i]))), key, "nonfinite section")
        _require(-1 < nu < 0.5 and 0 < 2*t < d and min(s, area[i]) > 0, key, "unphysical section")
        for name, value in (("nominal area", area[i]), ("tube area", math.pi*t*(d-t))):
            _require(math.isclose(s, value, rel_tol=1e-12, abs_tol=1e-15), key, name + " mismatch")
    return m


def check(root):
    """Return per-parent member counts. Only use parent names listed in the train split."""
    root = Path(root).resolve()
    key = "split.csv"
    try:
        with _path(root, key).open(encoding="utf-8-sig", newline="") as f:
            tags = {}
            for line, row in enumerate(csv.DictReader(f), 2):
                tag = row.get("tag")
                _require(TAG.fullmatch(tag or ""), f"split.csv/{line}", f"invalid tag {tag!r}")
                tags.setdefault(tag, {})
        _require(len(tags) == 25, key, f"{len(tags)} distinct tags instead of 25")
        key = "nominal/beam_sections.csv"
        with _path(root, key).open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            names = reader.fieldnames or []
            _require(set(names) == TABLE and len(names) == len(TABLE), key, "column mismatch")
            for line, r in enumerate(reader, 2):
                key = f"beam_sections.csv/{line}"
                _require(None not in r and all(r.values()), key, "extra or missing cells")
                tag, mid = r["tag"], r["member_id"]
                _require(tag in tags, key, f"unlisted tag {tag!r}")
                _require(mid not in tags[tag], f"{tag}/{mid}", "duplicate beam row")
                tags[tag][mid] = r
        counts = {}
        for key, rows in tags.items():
            counts[key] = _check_model(root, key, rows)
        return counts
    except Exception as exc:
        raise ValueError(f"{key}: {exc}") from exc


if __name__ == "__main__":
    print(sum(check(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent).values()))

