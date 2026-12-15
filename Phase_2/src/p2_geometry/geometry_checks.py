"""Independent §2 geometric verification from the exported SI coordinates."""

from collections import Counter
from itertools import combinations, product
from math import acos, cos, degrees, hypot, pi, radians, sqrt

import numpy as np


M, N = 6, 5
LX, LY, H = 18.0, 15.0, 1.5
ROLE_COUNTS = {"upper_chord": 71, "lower_chord": 49, "web": 120}
ANGLE_LIMIT_DEG = 30.0
ANGLE_TOL_DEG = 1e-9
NORMAL_DEPTH_MIN_M = 0.001
COORDINATE_REL_MAX = 1e-9


def expected_grid(m, n):
    """Canonical coordinate-free grid addresses and one-based node IDs."""
    grid = {}
    for layer, ni, nj, base in (("upper", m+1, n+1, 1), ("lower", m, n, (m+1)*(n+1)+1)):
        for i, j in product(range(ni), range(nj)):
            grid[(layer, i, j)] = str(base + i*nj + j)
    return grid


def expected_members(grid, m, n):
    """Recover expected edge IDs via grid addresses, independently of the export."""
    role_groups = {role: set() for role in ("upper_chord", "lower_chord", "web")}

    def pair(a, b):
        return tuple(sorted((a, b), key=int))

    for layer, ni, nj in (("upper", m+1, n+1), ("lower", m, n)):
        for i, j in product(range(ni), range(nj)):
            origin = grid[layer, i, j]
            for ni2, nj2 in ((i+1, j), (i, j+1)):
                if (layer, ni2, nj2) in grid:
                    role_groups[layer + "_chord"].add(pair(origin, grid[layer, ni2, nj2]))
    for i, j in product(range(m), range(n)):
        role_groups["web"].update(pair(grid["lower", i, j], grid["upper", i+di, j+dj])
                                  for di, dj in product((0, 1), repeat=2))

    ordered = [(role, edge) for role, edges in role_groups.items()
               for edge in sorted(edges, key=lambda e: tuple(map(int, e)))]
    return {str(k): {"role": role, "ends": ends}
            for k, (role, ends) in enumerate(ordered, 1)}


def _topology(ids, xyz, exported, grid, m, n):
    unique_nodes = len(ids) == len(set(ids)) == len(np.unique(xyz, axis=0))
    if not unique_nodes:
        return ["duplicate_node"], []
    rows, errors = [], []
    expected = expected_members(grid, m, n)
    if set(grid.values()) != set(ids):
        return ["node_index_mismatch"], []
    lookup = {node: key[0] for key, node in grid.items()}
    seen = Counter()
    degree = dict.fromkeys(ids, 0)
    same_count = len(exported) == len(expected)
    endpoint_ids = set(ids)
    for edge in exported:
        a, b = edge["ends"]
        endpoint_valid = a in endpoint_ids and b in endpoint_ids and a != b
        role = edge["role"]
        edge_key = (role, *sorted((a, b), key=int)) if endpoint_valid else None
        if edge_key:
            seen[edge_key] += 1
            degree[a] += 1
            degree[b] += 1
        role_valid = endpoint_valid and (
            (lookup[a] != lookup[b] and role == "web")
            or (lookup[a] == lookup[b] and role == lookup[a] + "_chord")
        )
        if not role_valid:
            errors.append("wrong_layer_edge")
        ref = expected.get(edge["id"])
        member_ok = ref is not None and ref["role"] == role and ref["ends"] == tuple(edge["ends"])
        rows.append({"member_id": edge["id"], "node_a": a, "node_b": b, "role": role,
                     "endpoints_valid": endpoint_valid, "layer_role_valid": role_valid,
                     "matches_expected_id_and_endpoints": member_ok})
    if any(value == 0 for value in degree.values()):
        errors.append("isolated_node")
    expected_set = {(row["role"], *row["ends"]) for row in expected.values()}
    if len(exported) < len(expected) and expected_set - seen.keys():
        errors.append("missing_member")
    if same_count and (seen.keys() != expected_set or any(value != 1 for value in seen.values())):
        errors.append("miswired_member_same_count")
    if len(exported) > len(expected):
        errors.append("extra_member")
    if any(not row["matches_expected_id_and_endpoints"] for row in rows) and not errors:
        errors.append("member_id_or_order_mismatch")
    return list(dict.fromkeys(errors)), rows


def angular_check(xyz, edges):
    incident = [[] for _ in xyz]
    for (a, b) in edges:
        direction = xyz[b] - xyz[a]
        length = float(np.linalg.norm(direction))
        if not length > 0:
            return {"status": "degenerate_member", "min_angle_deg": None, "pairs_checked": 0}
        incident[a].append(direction / length)
        incident[b].append(-direction / length)
    minimum, node_at, n_pairs = 180.0, None, 0
    preferred_count, rejected_count = 0, 0
    for node, outward in enumerate(incident):
        if len(outward) < 2:
            continue
        vectors = np.asarray(outward)
        cosines = np.triu_indices(len(vectors), k=1)
        dots = np.einsum("ij,ij->i", vectors[cosines[0]], vectors[cosines[1]])
        angles = np.degrees(np.arccos(np.clip(dots, -1, 1)))
        idx = int(np.argmin(angles))
        if angles[idx] < minimum:
            minimum, node_at = float(angles[idx]), node
        n_pairs += len(angles)
        preferred_count += int(np.count_nonzero(angles <= 45.0))
        rejected_count += int(np.count_nonzero(angles < ANGLE_LIMIT_DEG - ANGLE_TOL_DEG))
    return {"status": "min_angle_below_30" if rejected_count else "pass",
            "min_angle_deg": minimum, "minimum_node_index": node_at, "pairs_checked": n_pairs,
            "at_or_below_45_deg_pairs": preferred_count, "rejected_pairs": rejected_count}


def face_depths(corners, lower):
    rows = []
    for face, ix in enumerate(((0, 1, 2), (0, 2, 3)), 1):
        a, b, c = corners[list(ix)]
        raw = np.cross(b-a, c-a)
        length = float(np.linalg.norm(raw))
        if length == 0 or raw[2] == 0:
            rows.append({"face": face, "vertical_m": None, "normal_m": None,
                         "status": "degenerate_pyramid_face"})
            continue
        normal = raw / length
        if normal[2] < 0:
            normal = -normal
        depth = float(normal @ (a-lower))
        status = "pass"
        if depth < 0.0:
            status = "inverted_pyramid"
        elif depth <= NORMAL_DEPTH_MIN_M:
            status = "insufficient_pyramid_depth"
        rows.append({"face": face, "vertical_m": float(depth / normal[2]), "normal_m": depth,
                     "unit_normal": normal.tolist(), "status": status})
    return rows


def sphere_domain(points_xy, radius):
    xy = np.asarray(points_xy, dtype=float)
    radicands = radius**2 - np.einsum("ni,ni->n", xy, xy)
    indices = np.flatnonzero(radicands < 0).tolist()
    return {"outside_indices": indices, "minimum_radicand_m2": float(radicands.min()),
            "status": "sphere_domain_exceeded" if indices else "pass"}


def segment_distances(a, b, p, q):
    """Batch finite-segment distances by endpoint and interior candidates."""
    U, V, w = b-a, q-p, p-a
    uu, vv = np.einsum("ij,ij->i", U, U), np.einsum("ij,ij->i", V, V)

    def point_line(point, start, direction, norm_sq):
        t = np.clip(np.einsum("ij,ij->i", point-start, direction) / norm_sq, 0.0, 1.0)
        return np.linalg.norm(point-start-t[:, None]*direction, axis=1)

    best = np.minimum.reduce([point_line(a, p, V, vv), point_line(b, p, V, vv),
                              point_line(p, a, U, uu), point_line(q, a, U, uu)])
    cross = np.cross(U, V)
    det = np.einsum("ij,ij->i", cross, cross)
    nz = det > 0.0
    s, t = np.zeros_like(det), np.zeros_like(det)
    # Trusted perpendicular components avoid subtracting nearly equal parallel terms.
    s_cross = np.cross(w, V)
    t_cross = np.cross(w, U)
    np.divide(np.einsum("ij,ij->i", s_cross, cross), det, out=s, where=nz)
    np.divide(np.einsum("ij,ij->i", t_cross, cross), det, out=t, where=nz)
    interior = nz & (s > 0) & (s < 1) & (t > 0) & (t < 1)
    if interior.any():
        delta = s[interior, None]*U[interior] - t[interior, None]*V[interior] - w[interior]
        best[interior] = np.minimum(best[interior], np.linalg.norm(delta, axis=1))
    return best


def clearance_check(xyz, edges, diameters, *, broad=True, report_exact_min=False):
    a_idx, b_idx = edges.T
    a, b = xyz[a_idx], xyz[b_idx]
    i, j = np.triu_indices(len(edges), 1)
    unshared = ((a_idx[i] != a_idx[j]) & (a_idx[i] != b_idx[j])
                & (b_idx[i] != a_idx[j]) & (b_idx[i] != b_idx[j]))
    i, j = i[unshared], j[unshared]
    count = len(i)
    if not count:
        return {"status": "pass", "scope": "nonneighbor", "pairs": 0, "broad_pairs": 0,
                "violations": [], "minimum_margin_m": None}
    required = 0.5 * (diameters[i] + diameters[j]) + 0.001
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    axis_gap = np.maximum(0, np.maximum(lo[i]-hi[j], lo[j]-hi[i]))
    # AABB separation cannot exceed segment separation.
    bound = np.linalg.norm(axis_gap, axis=1)
    candidate = bound <= np.nextafter(required, np.inf) if broad else np.ones(count, dtype=bool)
    full = np.ones(count, dtype=bool) if report_exact_min else candidate
    distances = np.full(count, np.inf)
    distances[full] = segment_distances(a[i[full]], b[i[full]], a[j[full]], b[j[full]])
    margins = distances - required
    violation = np.flatnonzero(candidate & (margins <= 0))
    finite = np.flatnonzero(full)
    minimum = finite[int(np.argmin(margins[finite]))] if len(finite) else None
    return {"status": "tube_clearance_violation" if len(violation) else "pass", "scope": "nonneighbor",
            "pairs": count, "broad_pairs": int(np.count_nonzero(candidate)),
            "violations": [{"member_index_a": int(i[k]), "member_index_b": int(j[k]),
                            "axis_distance_m": float(distances[k]), "required_m": float(required[k])}
                           for k in violation],
            "minimum_axis_distance_m": float(distances[minimum]) if minimum is not None else None,
            "minimum_margin_m": float(margins[minimum]) if minimum is not None else None,
            "minimum_pair": [int(i[minimum]), int(j[minimum])] if minimum is not None else None}


def _radii(name):
    if name == "C1":
        rise = LY / 5
        return LY**2 / (8*rise) + rise/2, rise
    if name == "C2":
        diagonal = hypot(LX, LY)
        return (29/40)*diagonal, diagonal/5
    if name != "F1":
        raise ValueError("unknown_template_card")
    return None, 0.0


def _expected_coordinates(name, keys, radius_override=None):
    radius, rise = _radii(name)
    if radius_override is not None:
        radius = radius_override
    lower = np.asarray([layer == "lower" for layer, _, _ in keys])
    fraction = 0.5 * lower
    x = 3 * (np.asarray([i for _, i, _ in keys]) + fraction) - LX/2
    y = 3 * (np.asarray([j for _, _, j in keys]) + fraction) - LY/2
    if radius:
        radial = y*y + (x*x if name == "C2" else 0)
        # Rationalized sag is algebraically independent of the generator's crown expression.
        if np.any(radius*radius-radial < 0):
            raise ValueError("sphere_domain_exceeded")
        z = H + rise - radial/(radius + np.sqrt(radius*radius-radial)) - H*lower
    else:
        z = H*(~lower)
    return np.column_stack((x, y, z))


def _fit_radius(upper, name):
    radial = upper[:, 1]**2 + (upper[:, 0]**2 if name == "C2" else 0)
    z = upper[:, 2]
    if name == "F1":
        return None, float(np.mean(z)), None, float(np.ptp(z))
    a = 2*(z-z.mean())
    b = radial + z*z
    if np.linalg.norm(a) == 0:
        return None, float(np.mean(z)), None, None
    center = float(a @ (b-b.mean()) / (a @ a))
    individually = np.sqrt(radial + (z-center)**2)
    r = float(np.mean(individually))
    return r, r+center, center, float(np.ptp(individually))


def _targets(name, keys, xyz):
    predicted = _expected_coordinates(name, keys)
    differences = np.linalg.norm(xyz-predicted, axis=1)
    which = int(np.argmax(differences))
    error = float(differences[which])
    points = dict(zip(keys, xyz, strict=True))
    upper = np.asarray([p for key, p in points.items() if key[0] == "upper"])
    lower = np.asarray([p for key, p in points.items() if key[0] == "lower"])
    r, measured_crown, center, radial_range = _fit_radius(upper, name)
    target_r, rise = _radii(name)
    if center is None:
        top_lower = np.full(len(lower), measured_crown)
    else:
        xy2 = lower[:, 1]**2 + (lower[:, 0]**2 if name == "C2" else 0)
        lows = r**2-xy2
        top_lower = center + np.sqrt(lows) if np.all(lows >= 0) else None
    support_keys = [("upper", i, j) for i, j in product((0, M), (0, N))]
    target_rows = []

    def metric(name, value, expected, unit):
        delta = abs(value-expected) if value is not None and expected is not None else None
        target_rows.append({"metric": name, "measured": value, "target": expected,
                            "absolute_difference": delta, "unit": unit})

    metric("span_x", float(np.ptp(upper[:, 0])), LX, "m")
    metric("span_y", float(np.ptp(upper[:, 1])), LY, "m")
    for label, axis, end, target in (("spacing_x", 0, M, LX/M), ("spacing_y", 1, N, LY/N)):
        for step in range(end):
            p = points[("upper", step+1, 0) if axis == 0 else ("upper", 0, step+1)]
            q = points[("upper", step, 0) if axis == 0 else ("upper", 0, step)]
            metric(f"{label}_{step}", float(p[axis]-q[axis]), target, "m")
    for _, i, j in support_keys:
        metric(f"support_z_{i}_{j}", float(points["upper", i, j][2]), H, "m")
    metric("fitted_radius", r, target_r, "m")
    metric("fitted_curvature", 1/r if r else (0.0 if name == "F1" else None),
           1/target_r if target_r else 0.0, "m^-1")
    metric("fitted_radius_range_or_flatness", radial_range, 0.0, "m")
    metric("fitted_crown", measured_crown, H+rise, "m")
    mask = [key[0] == "upper" for key in keys]
    metric("discrete_top_node_max_z", float(np.max(upper[:, 2])), float(predicted[mask, 2].max()), "m")
    if top_lower is not None:
        offsets = top_lower-lower[:, 2]
        metric("vertical_layer_offset_min", float(offsets.min()), H, "m")
        metric("vertical_layer_offset_max", float(offsets.max()), H, "m")
    metric("maximum_node_euclidean_difference", error, 0.0, "m")
    return error / max(LX, LY), keys[which], target_rows


def validate_card(card):
    """Bind independently recovered coordinates, members, geometry and geometry-only criteria."""
    geometry, name = card["l1"], card["name"]
    xyz = np.asarray(geometry["xyz_m"], dtype=float)
    ids, members = list(geometry["node_ids"]), list(geometry["members"])
    grid = expected_grid(M, N)
    raw_grid = [(row["layer"], row["i"], row["j"], row["id"]) for row in card["node_grid"]]
    declared_grid = {(layer, i, j): node for layer, i, j, node in raw_grid}
    errors, cells, targets, summaries = [], [], [], {}
    if len(raw_grid) != len(grid) or declared_grid != grid:
        errors.append("node_grid_identity_mismatch")
    if xyz.shape != (len(ids), 3) or not np.all(np.isfinite(xyz)):
        return {"passed": False, "errors": errors+["invalid_coordinate_array"], "summary": {},
                "targets": targets, "cells": cells, "members": []}
    top_errors, member_rows = _topology(ids, xyz, members, grid, M, N)
    errors.extend(top_errors)
    if not top_errors:
        ix = {node: position for position, node in enumerate(ids)}
        reverse_grid = {node: key for key, node in grid.items()}
        keys = [reverse_grid[node] for node in ids]
        relative, worst, targets = _targets(name, keys, xyz)
        summaries["coordinate_relative_error"] = relative
        summaries["worst_coordinate_node_id"] = grid[worst]
        if relative > COORDINATE_REL_MAX:
            errors.append("target_param_mismatch")
        edges = np.array([[ix[a], ix[b]] for a, b in (member["ends"] for member in members)])
        angle = angular_check(xyz, edges)
        summaries["angle"] = angle
        if angle["status"] != "pass":
            errors.append(angle["status"])
        clearance = clearance_check(xyz, edges, np.full(len(edges), 0.114), report_exact_min=True)
        if clearance["minimum_pair"] is not None:
            clearance["minimum_pair_member_ids"] = [members[k]["id"] for k in clearance["minimum_pair"]]
        summaries["clearance"] = clearance
        if clearance["status"] != "pass":
            errors.append(clearance["status"])
        for i, j in product(range(M), range(N)):
            vertices = [grid["upper", i+di, j+dj] for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1))]
            lower = grid["lower", i, j]
            face_rows = face_depths(xyz[[ix[node] for node in vertices]], xyz[ix[lower]])
            signs = [np.sign(r["vertical_m"]) for r in face_rows if r["vertical_m"] is not None]
            if len(signs) == 2 and signs[0] != signs[1]:
                errors.append("pyramid_depth_sign_mismatch")
            for row in face_rows:
                cells.append({"i": i, "j": j, "corners": vertices, "lower_node": lower, **row})
                if row["status"] != "pass":
                    errors.append(row["status"])
        normals = [row["normal_m"] for row in cells if row["normal_m"] is not None]
        summaries["min_normal_depth_m"] = min(normals) if normals else None
        if name == "C2":
            summaries["sphere_domain"] = sphere_domain(xyz[:, :2], _radii(name)[0])
            if summaries["sphere_domain"]["outside_indices"]:
                errors.append("sphere_domain_exceeded")
    role_counts = dict(Counter(row["role"] for row in members))
    if len(ids) != 72 or role_counts != ROLE_COUNTS:
        errors.append("geometry_count_mismatch")
    summaries.update(node_count=len(ids), member_count=len(members), role_counts=role_counts)
    return {"passed": not errors, "errors": list(dict.fromkeys(errors)), "summary": summaries,
            "targets": targets, "cells": cells, "members": member_rows}

def _result(case_id, expected, actual, detail, ok=True):
    if actual != expected or not ok:
        raise AssertionError(f"{case_id}: expected {expected}, observed {actual}; {detail}")
    return {"case_id": case_id, "expected": expected, "actual": actual,
            "status": "pass", "detail": detail}


def _synthetic_grid(m, n, ax, ay, h):
    grid = expected_grid(m, n)
    ids = list(grid.values())
    points = [(ax*(i+0.5), ay*(j+0.5), 0) if layer == "lower" else (ax*i, ay*j, h)
              for layer, i, j in grid]
    exported = [dict(id=name, role=row["role"], ends=list(row["ends"]))
                for name, row in expected_members(grid, m, n).items()]
    return ids, np.asarray(points), exported, grid


def _rod_ix(members):
    return np.array([[int(a)-1, int(b)-1] for a, b in (row["ends"] for row in members)])


def _angle_square(case_id, height, expected, full):
    exact = degrees(acos(height**2/(height**2+(0.04**2)/2)))
    if full:
        _, xy, rods, _ = _synthetic_grid(25, 25, 0.04, 0.04, height)
        edges = _rod_ix(rods)
        assert len(edges) == 5000
        detail = angular_check(xy, edges)
    else:
        _, xy, rods, _ = _synthetic_grid(1, 1, 0.04, 0.04, height)
        edges = _rod_ix([r for r in rods if r["role"] == "web"])
        detail = angular_check(xy, edges)
    detail.update(analytical_deg=exact, rod_count=len(edges), worst_error_deg=abs(detail["min_angle_deg"]-exact))
    return _result(case_id, expected, detail["status"], detail, detail["worst_error_deg"] < 1e-10)


def _angle_boundary(side):
    height = sqrt(cos(pi/6)/(2*(1-cos(pi/6))))/25
    case_id, expected = {
        -1: ("B-G-ANGLE-BOUNDARY-LOW", "pass"),
        0: ("B-G-ANGLE-BOUNDARY-EQUAL", "pass"),
        1: ("B-G-ANGLE-BOUNDARY-HIGH", "min_angle_below_30"),
    }[side]
    return _angle_square(case_id, height+side*1e-6, expected, False)


def _angle_rectangle():
    a, b, height = 0.03, 0.05, 1/18
    _, xyz, members, _ = _synthetic_grid(1, 1, a, b, height)
    edges = _rod_ix([r for r in members if r["role"] == "web"])
    measured = angular_check(xyz, edges)
    dot = (height**2+(b/2)**2-(a/2)**2)/(height**2+(a/2)**2+(b/2)**2)
    analytical = degrees(acos(dot))
    measured.update(analytical_deg=analytical, angular_error_deg=abs(analytical-measured["min_angle_deg"]))
    return _result("B-G-ANGLE-RECTANGLE", "min_angle_below_30", measured["status"], measured,
                   measured["angular_error_deg"] < 1e-10)


def _angle_direction():
    measured = angular_check(np.array([[0, 0, 0], [-1, 0, 0], [1, 0, 0]], dtype=float),
                             np.array([[1, 0], [0, 2]]))
    return _result("B-G-ANGLE-OUTWARD", "pass", measured["status"], measured,
                   measured["min_angle_deg"] == 180 and measured["pairs_checked"] == 1)


def _depth_cylinder(h, expected, case_id):
    f = 1/3
    radius = 1/(8*f)+f/2

    def z(y):
        return sqrt(radius**2-y*y)-radius+f

    corners = np.array([[x, y, z(y)] for x, y in ((0, -0.5), (1, -0.5), (1, -0.3), (0, -0.3))])
    bottom = np.array([0.5, -0.4, z(-0.4)-h])
    rows = face_depths(corners, bottom)
    actual = rows[0]["status"]
    verify = -0.009906229 if h == 0.02 else 0.009173812
    vertical = -0.015575798 if h == 0.02 else 0.014424202
    agreed = all(row["status"] == expected and abs(row["normal_m"]-verify) < 5e-10
                 and abs(row["vertical_m"]-vertical) < 5e-10 for row in rows)
    return _result(case_id, expected, actual, rows, agreed)


_OFF_CORNERS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 1]])
_OFF_BOTTOM = np.array([0.25, 0.75, 0.25])


def _depth_offset():
    rows = face_depths(_OFF_CORNERS, _OFF_BOTTOM)
    signs = [row["status"] for row in rows]
    mixed = signs == ["inverted_pyramid", "pass"]
    equal = abs(rows[0]["normal_m"]+0.25) < 1e-14 and abs(rows[1]["normal_m"]-0.25/sqrt(3)) < 1e-14
    return _result("B-G-DEPTH-OFF-DIAGONAL", "opposite_face_signs",
                   "opposite_face_signs" if mixed else signs, rows, equal)


def _depth_degenerate():
    corners = np.array([[0, 0, 0], [0.5, 0, 1], [1, 0, 0], [0, 1, 0]])
    rows = face_depths(corners, np.array([0.5, 0, -1]))
    return _result("B-G-DEPTH-DEGENERATE", "degenerate_pyramid_face", rows[0]["status"], rows,
                   rows[1]["status"] == "pass")


def _depth_boundary(z, expected, case_id):
    corners = _OFF_CORNERS.copy()
    corners[:, 2] = 0
    rows = face_depths(corners, np.array([0.5, 0.5, z]))
    return _result(case_id, expected, rows[0]["status"], rows,
                   all(row["normal_m"] == -z for row in rows) and rows[0]["status"] == rows[1]["status"])


def _depth_reindex():
    rows = face_depths(_OFF_CORNERS, _OFF_BOTTOM)
    index = [100, 20, 801, 7, -19]
    order = [3, 1, 4, 0, 2]
    reference = np.vstack((_OFF_CORNERS, _OFF_BOTTOM))
    scrambled = {index[position]: reference[position] for position in order}
    other = face_depths(np.array([scrambled[i] for i in index[:4]]), scrambled[index[4]])
    return _result("B-G-DEPTH-REINDEX", "identical", "identical" if rows == other else "changed",
                   {"reindexed_node_ids": index, "faces": other})


def _sphere_small(fail):
    _, points, _, grid = _synthetic_grid(6, 5, 0.2, 0.2, 0)
    offset = np.array([0.6, 0.5])
    case_id = "B-G-SPHERE-SHORT-SPAN" if fail else "B-G-SPHERE-DIAGONAL-POSITIVE"
    r = 0.725 if fail else 1.625
    measured = sphere_domain(points[:, :2]-offset, r)
    measured["ids_outside"] = [list(grid.values())[i] for i in measured["outside_indices"]]
    expected = "sphere_domain_exceeded" if fail else "pass"
    return _result(case_id, expected, measured["status"], measured,
                   (abs(measured["minimum_radicand_m2"]+0.084375) < 2e-15 and len(measured["ids_outside"]) == 4)
                   if fail else abs(measured["minimum_radicand_m2"]-(r*r-0.61)) < 2e-15)


def _sphere_limit(offset, expected, case_id):
    radius = 2.0
    measured = sphere_domain(np.array([[radius+offset, 0.0]]), radius)
    return _result(case_id, expected, measured["status"], measured,
                   measured["minimum_radicand_m2"] == 0.0 if offset == 0 else measured["minimum_radicand_m2"] < 0)


def _topology_fault(expected, case_id):
    ids, points, members, grid = _synthetic_grid(1, 1, 3.0, 3.0, 1.5)
    if expected == "duplicate_node":
        ids[-1] = ids[0]
    elif expected == "wrong_layer_edge":
        members[0]["ends"] = (ids[0], ids[-1])
    elif expected == "isolated_node":
        members = [m for m in members if ids[-1] not in m["ends"]]
    elif expected == "missing_member":
        members.pop()
    elif expected == "miswired_member_same_count":
        members[0]["ends"] = [ids[0], ids[3]]
    else:
        raise ValueError(expected)
    errors, rows = _topology(ids, points, members, grid, 1, 1)
    actual = errors[0] if errors else "pass"
    return _result(case_id, expected, actual, {"failure_codes": errors, "member_rows": rows},
                   (len(members) == 8) if expected == "miswired_member_same_count" else True)


def _crossing(z, expected, case_id):
    coords = np.array([[-1, 0, 0], [1, 0, 0], [0, -1, z], [0, 1, z]])
    result = clearance_check(coords, np.array([[0, 1], [2, 3]]), np.array([0.06, 0.06]),
                             report_exact_min=True)
    return _result(case_id, expected, result["status"], result,
                   abs(result["minimum_axis_distance_m"]-z) < 1e-15)


def _clearance_adjacent():
    coords = np.array([[0, 0, 0], [1, 0, 0], [0.1, 0.1, 0]])
    result = clearance_check(coords, np.array([[0, 1], [0, 2]]), np.array([0.06, 0.06]))
    return _result("B-G-CLEARANCE-ADJACENT", "pass", result["status"], result, result["pairs"] == 0)


def _clearance_broad():
    coords = np.array([[-1, 0, 0], [1, 0, 0], [0, -1, 0.025], [0, 1, 0.025],
                       [3, -1, 3], [3, 1, 3], [0, 0, 0], [1.5, 2, 0.5]])
    edges = np.array([[0, 1], [2, 3], [4, 5], [6, 7]])
    do = np.array([0.06, 0.08, 0.07, 0.06])
    narrow = clearance_check(coords, edges, do)
    full = clearance_check(coords, edges, do, broad=False)
    equal = narrow["violations"] == full["violations"] and narrow["broad_pairs"] < full["broad_pairs"]
    return _result("B-G-CLEARANCE-WIDE", "equal", "equal" if equal else "different",
                   {"conservative": narrow, "full": full})


def _target_fault(case_id, name, radius=None, scale=1.0):
    grid = expected_grid(6, 5)
    keys = list(grid)
    input_xyz = _expected_coordinates(name, keys, radius_override=radius) * scale
    delta, point, measured = _targets(name, keys, input_xyz)
    represented = "target_param_mismatch" if delta > COORDINATE_REL_MAX else "pass"
    return _result(case_id, "target_param_mismatch", represented,
                   {"relative_difference": delta, "worst_point": point, "reverse_parameters": measured})


def _legacy_collision():
    import hashlib
    from pathlib import Path

    path = Path("stage_3/3D_SpatialStructures/phase2/pilot_models.py")
    if path.stat().st_size > 128 * 1024:
        raise ValueError("legacy_code_probe_size_limit")
    payload = path.read_bytes()
    lines = payload.decode("utf-8").splitlines()
    fingerprints = ("201 + i*cols + j", "401 + i*(cols-1) + j", "((1,0),(0,1),(1,direction))")
    anchors = [next(i for i, line in enumerate(lines, 1) if token in line) for token in fingerprints]
    top = set(range(201, 201+17*17))
    lower = set(range(401, 401+16*16))
    collision = sorted(top & lower)
    actual = len(collision) == 89 and collision[0] == 401 and collision[-1] == 489
    return _result("B-G-LEGACY-STATIC", "89_conflicts_plus_diagonals",
                   "89_conflicts_plus_diagonals" if actual else "unexpected",
                   {"relative_path": path.as_posix(), "sha256": hashlib.sha256(payload).hexdigest(),
                    "lines": anchors, "first_id": collision[0], "last_id": collision[-1],
                    "collision_count": len(collision), "extra_diagonals_for_17x17_top_and_16x16_lower": 16**2+15**2})


def fixture_cases():
    return {
        "B-G-ANGLE-5000-FAIL": lambda: _angle_square("B-G-ANGLE-5000-FAIL", 0.1, "min_angle_below_30", True),
        "B-G-ANGLE-5000-PASS": lambda: _angle_square("B-G-ANGLE-5000-PASS", 1/18, "pass", True),
        "B-G-ANGLE-BOUNDARY-LOW": lambda: _angle_boundary(-1),
        "B-G-ANGLE-BOUNDARY-EQUAL": lambda: _angle_boundary(0),
        "B-G-ANGLE-BOUNDARY-HIGH": lambda: _angle_boundary(1),
        "B-G-ANGLE-RECTANGLE": _angle_rectangle,
        "B-G-ANGLE-OUTWARD": _angle_direction,
        "B-G-DEPTH-CYLINDER-FAIL": lambda: _depth_cylinder(0.02, "inverted_pyramid", "B-G-DEPTH-CYLINDER-FAIL"),
        "B-G-DEPTH-CYLINDER-PASS": lambda: _depth_cylinder(0.05, "pass", "B-G-DEPTH-CYLINDER-PASS"),
        "B-G-DEPTH-OFF-DIAGONAL": _depth_offset,
        "B-G-DEPTH-DEGENERATE": _depth_degenerate,
        "B-G-DEPTH-ZERO": lambda: _depth_boundary(0, "insufficient_pyramid_depth", "B-G-DEPTH-ZERO"),
        "B-G-DEPTH-EQUALITY": lambda: _depth_boundary(-0.001, "insufficient_pyramid_depth", "B-G-DEPTH-EQUALITY"),
        "B-G-DEPTH-REINDEX": _depth_reindex,
        "B-G-SPHERE-SHORT-SPAN": lambda: _sphere_small(True),
        "B-G-SPHERE-DIAGONAL-POSITIVE": lambda: _sphere_small(False),
        "B-G-SPHERE-TANGENT": lambda: _sphere_limit(0, "pass", "B-G-SPHERE-TANGENT"),
        "B-G-SPHERE-OUTSIDE": lambda: _sphere_limit(1e-6, "sphere_domain_exceeded", "B-G-SPHERE-OUTSIDE"),
        "B-G-NODE-DUPLICATED": lambda: _topology_fault("duplicate_node", "B-G-NODE-DUPLICATED"),
        "B-G-ROLE-WRONG": lambda: _topology_fault("wrong_layer_edge", "B-G-ROLE-WRONG"),
        "B-G-MEMBER-MISSING": lambda: _topology_fault("missing_member", "B-G-MEMBER-MISSING"),
        "B-G-MEMBER-MISWIRED": lambda: _topology_fault("miswired_member_same_count", "B-G-MEMBER-MISWIRED"),
        "B-G-NODE-ISOLATED": lambda: _topology_fault("isolated_node", "B-G-NODE-ISOLATED"),
        "B-G-CLEARANCE-CROSS": lambda: _crossing(0.0, "tube_clearance_violation", "B-G-CLEARANCE-CROSS"),
        "B-G-CLEARANCE-SEPARATION": lambda: _crossing(0.001, "tube_clearance_violation", "B-G-CLEARANCE-SEPARATION"),
        "B-G-CLEARANCE-ADJACENT": _clearance_adjacent,
        "B-G-CLEARANCE-WIDE": _clearance_broad,
        "B-G-TARGET-SCALING": lambda: _target_fault("B-G-TARGET-SCALING", "F1", scale=1000.0),
        "B-G-TARGET-RADIUS": lambda: _target_fault("B-G-TARGET-RADIUS", "C2", radius=1.45*hypot(LX, LY)),
        "B-G-LEGACY-STATIC": _legacy_collision,
    }
