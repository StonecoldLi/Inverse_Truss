"""P2.1-B. Generate only the frozen lattice recipe and check the exported SI record.

The generator uses grid_templates. The inverse check uses addresses, a rationalized
sag expression and fitted radii. No candidate selection, RNG or solver lives here.
"""

from collections import Counter
from copy import deepcopy
from fractions import Fraction
from functools import partial
from hashlib import sha256
from itertools import product
import json
import math
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import geometry_checks as checks
from . import grid_templates as grid
from ..p2_schema.dedup import Geometry, canonical_fingerprint
from ..p2_schema.gate_guard import SPEC_DIGEST
from ..p2_schema.schema import (ContractError, VERSION, digest, force_fingerprint, geometry_identity,
                                roundtrip, validate_record)


CONFIGS = Path(__file__).resolve().parents[2] / "configs"
SEATS_HASH = "9BCEE2CDFD951CE61CC3AFC44178E2C0A98F1CC2C90172B2AA66806A0BA916B6"
MECHANICS_HASH = "B63CA9D5834585AF31CD8331E7EBE15993B2AF23EC798397CBD64C2608CE6236"
BOUNDS = ((150, 500), (501, 1000), (1001, 2000), (2001, 3000), (3001, 5000))


def _frozen():
    values = []
    for name, expected in (("pilot_36_seats.json", SEATS_HASH), ("mechanics.json", MECHANICS_HASH)):
        raw = (CONFIGS / name).read_bytes()
        if sha256(raw).hexdigest().upper() != expected:
            raise ValueError("frozen_config_changed: " + name)
        values.append(json.loads(raw.decode("utf-8-sig")))
    if values[0]["supports"] != values[1]["supports"]:
        raise ValueError("inconsistent_support_prototypes")
    return values


def _actual_scale(count):
    return next((f"S{i}" for i, (lo, hi) in enumerate(BOUNDS, 1) if lo <= count <= hi), "outside")


def _plan(m, n, a):
    # The uncurved design deliberately excludes seat/family/role/support/section.
    return {"origin": "rectangular_double_layer_square_pyramids", "m": m, "n": n,
            "ax_m": a, "ay_m": a, "Lx_m": m * a, "Ly_m": n * a,
            "first_upper_xy_m": [-m * a / 2, -n * a / 2], "lower_offset_cells": [0.5, 0.5]}


def _sections(mechanics):
    sections = deepcopy(mechanics["sections"])
    for section in sections.values():
        outer, t = section["outer_diameter_m"], section["wall_m"]
        inner = outer - 2 * t
        if not 0 < inner < outer or not t > 0:
            raise ValueError("invalid_section")
        section["area_m2"] = math.pi * (outer**2 - inner**2) / 4
    return sections


def _supports(model, m, n, upper, xyz, prototype):
    out = []
    for (i, j), node in upper.items():
        if model == "C1":
            dofs = prototype["j_min_max"] if j in (0, n) else ""
            if (i, j) == (0, 0):
                dofs = prototype["extra_at_0_0"] + dofs
        else:
            boundary = int(i in (0, m)) + int(j in (0, n))
            dofs = prototype[("interior", "other_perimeter", "corners")[boundary]]
        if dofs:
            out.append({"node_id": str(node), "dofs": list(dofs), "z_m": float(xyz[node - 1, 2])})
    return out


def _source_hashes():
    return {"generator_code_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "topology_and_surface_code_sha256": sha256(Path(grid.__file__).read_bytes()).hexdigest(),
            "generator_config_sha256": SEATS_HASH.lower(), "mechanics_sha256": MECHANICS_HASH.lower()}


def _fingerprint(g):
    order = {node: i for i, node in enumerate(g["node_ids"])}
    edges = np.array([[order[a], order[b]] for a, b in (row["ends"] for row in g["members"])])
    return canonical_fingerprint(Geometry(g["geometry_id"], np.array(g["xyz_m"]), edges))


def _maps(ids):
    one = {key: key for key in ids}
    return {"source_to_si": one, "si_to_source": one.copy()}


def _origin(plan, seat, template, nodes, members):
    parent = "plan:" + digest(plan)
    axes = np.eye(3, dtype=int).tolist()
    return {"version": VERSION, "source_id": "synthetic:" + digest([plan, seat]),
            "project_id": "design:" + digest(plan), "parent_design_id": parent,
            "base_design": plan, "template_version": template, **_source_hashes(),
            "variant": seat["family"], "purpose": seat["purpose"], "coordinate_quantum_m": 0.0,
            "units": {"source_length": "m", "length_to_m": 1.0, "target_system": "SI",
                      "source_force": "N", "force_to_N": 1.0, "source_stress": "Pa",
                      "stress_to_Pa": 1.0, "source_mass": "kg", "mass_to_kg": 1.0},
            "axes": {"source_convention": "right_handed_z_up", "target_convention": "right_handed_z_up",
                     "to_si": axes, "from_si": deepcopy(axes), "translation_m": [0.0] * 3},
            "node_map": _maps(nodes), "member_map": _maps(row["id"] for row in members)}


def generate(seat, a, config_hash, code_hash):
    """Consume first-draw pitch from the controller. Never redraw or retarget here."""
    config, mechanics = _frozen()
    if (config_hash.upper() != SEATS_HASH or
            code_hash.lower() != _source_hashes()["generator_code_sha256"]):
        raise ValueError("pilot_generator_binding")
    if seat != config["seats"][seat["index"]] or not 2.6 <= a < 3.2:
        raise ValueError("pilot_seat_binding")
    m, n, family = seat["m"], seat["n"], seat["family"]
    plan = _plan(m, n, float(a))
    dimensions = {"a": a, "B": n*a, "D": math.hypot(m*a, n*a)}
    parameters = dict(m=m, n=n, Lx_m=plan["Lx_m"], Ly_m=plan["Ly_m"], ax_m=a, ay_m=a,
                      h_m=dimensions[seat["h_reference"]] * seat["h_ratio"])
    rule = {"rise_over_reference": seat["f_ratio"], "depth_designation": seat["h_reference"]}
    surface = grid.surface_parameters(family, rule, parameters)
    surface.update({k: v for k, v in parameters.items() if k != "h_m"})
    surface.setdefault("reference_chord_m", None)
    surface.setdefault("radius_m", None)
    upper, lower, members = grid.topology(m, n)
    node_grid, xyz = grid.card_coordinates(family, parameters, surface, upper, lower)
    nodes = [row["id"] for row in node_grid]
    origin = _origin(plan, seat, config["template_version"], nodes, members)
    coordinates = xyz.tolist()
    geometry = {"version": VERSION, "source_id": origin["source_id"],
                "geometry_id": geometry_identity(dict(zip(nodes, coordinates, strict=True)), members),
                "group_id": origin["parent_design_id"], "node_ids": nodes, "xyz_m": coordinates,
                "members": members, "surface": {"family": family, "parameters": surface}}
    geometry["canonical_fingerprint"] = _fingerprint(geometry)
    support = _supports(family, m, n, upper, xyz, mechanics["supports"][seat["support_prototype"]])
    return {"name": family, "seat_id": seat["seat_id"], "node_grid": node_grid, "l0": origin,
            "l1": geometry, "supports": support, "material": mechanics["material"],
            "sections": _sections(mechanics)}


def _exact_gap(a, b, p, q, diameter_a, diameter_b):
    """Rational minimum on the closed parameter square, without taking a square root.

    All finite FP64 coordinates have power-of-two denominators. Lift them onto a
    common integer lattice before subtracting or projecting. The quadratic minimum
    is on one of four sides or at an interior stationary point. Parallel segments
    always have a minimizer on a side, even with overlapping projections.
    """
    ratios = [float(x).as_integer_ratio() for point in (a, b, p, q) for x in point]
    unit = max(d for _, d in ratios)
    values = [n*(unit//d) for n, d in ratios]
    u, v, w = ([values[j+k]-values[i+k] for k in range(3)]
               for i, j in ((0, 3), (6, 9), (0, 6)))

    def dot(x, y):
        return sum(x[k] * y[k] for k in range(3))

    uu, vv, uv, uw, vw = dot(u, u), dot(v, v), dot(u, v), dot(u, w), dot(v, w)
    if not uu or not vv:
        raise ValueError("invalid_segment_or_diameter")
    # The integers in each tuple represent s*den, t*den, den, respectively.
    choices = [(min(uu, max(0, uw)), 0, uu), (min(uu, max(0, uw+uv)), uu, uu),
               (0, min(vv, max(0, -vw)), vv), (vv, min(vv, max(0, uv-vw)), vv)]
    det = uu*vv - uv*uv
    x, y = vv*uw - uv*vw, uv*uw - uu*vw
    if 0 < x < det and 0 < y < det:
        choices.append((x, y, det))
    best = None
    for x, y, den in choices:
        square = sum((x*u[k] - y*v[k] - den*w[k])**2 for k in range(3))
        if best is None or square*best[3]**2 < best[0]*den**2:
            best = square, x, y, den
    square, x, y, den = best
    distance2 = Fraction(square, (den*unit)**2)
    # Nominal tube sizes and 1 mm are decimal dimensions in the frozen plan.
    # An axis-aligned gap exactly matching the stored FP64 representation of
    # this limit is an equality as well. No band around these two values.
    required = (Fraction(str(float(diameter_a))) + Fraction(str(float(diameter_b))))/2 + Fraction(1, 1000)
    equal_stored = distance2 == Fraction.from_float(float(required))**2
    delta = distance2 - required**2
    sign = 0 if equal_stored else (int(delta > 0) - int(delta < 0))
    return distance2, required, sign, Fraction(x, den), Fraction(y, den)


def clearance(xyz, edges, diameters, member_ids, *, exhaustive=False):
    """Compute FP64 minima and certify the strict clearance predicate separately.

    For disjoint rods i,j the midpoint bound is |mi-mj|-ri-rj, with r half the
    segment length. A witness upper-bounds *both* optima. Widen every search by
    the largest required clearance for mixed diameters and a rounding allowance.
    A second AABB lower bound reduces narrow-phase work; no NxN coordinate array.
    """
    n = len(edges)
    start, end = xyz[edges[:, 0]], xyz[edges[:, 1]]
    half = np.linalg.norm(end-start, axis=1) / 2
    if (not np.isfinite(half).all() or (half <= 0).any() or not np.isfinite(diameters).all()
            or (diameters <= 0).any()):
        raise ValueError("invalid_segment_or_diameter")

    def disjoint(i, j):
        return ((edges[i, 0] != edges[j, 0]) & (edges[i, 0] != edges[j, 1])
                & (edges[i, 1] != edges[j, 0]) & (edges[i, 1] != edges[j, 1]))

    def eval_pairs(i, j):
        distances = checks.segment_distances(start[i], end[i], start[j], end[j])
        if not np.isfinite(distances).all():
            raise ValueError("nonfinite_segment_distance")
        required = (diameters[i] + diameters[j]) / 2 + 0.001
        return distances, required, distances - required

    degrees = np.bincount(edges.ravel())
    pairs = int(n*(n-1)//2 - (degrees * (degrees-1) // 2).sum())
    if pairs <= 0:
        raise ValueError("no_nonincident_pairs")
    lo, hi = np.minimum(start, end), np.maximum(start, end)
    slack = 128 * np.finfo(float).eps * max(1, np.abs(xyz).max(), half.max(), diameters.max())
    if exhaustive:
        i, j = np.triu_indices(n, 1)
    else:
        for k in range(n):
            other = np.arange(k + 1, n)
            witnesses = other[disjoint(k, other)]
            if len(witnesses):
                break
        d0, _, margin0 = eval_pairs(np.full_like(witnesses, k), witnesses)
        limit = max(d0.min(), max(0.0, margin0.min()) + diameters.max() + 0.001) + slack
        tree = cKDTree((start + end) / 2)
        i, j = tree.query_pairs(2 * half.max() + limit + slack, output_type="ndarray").T
        gap = np.maximum(0.0, np.maximum(lo[i] - hi[j], lo[j] - hi[i]))
        retain = np.linalg.norm(gap, axis=1) <= limit
        i, j = i[retain], j[retain]
    keep = disjoint(i, j)
    i, j = i[keep], j[keep]
    if not len(i) or len(i) > pairs or (exhaustive and len(i) != pairs):
        raise ValueError("invalid_clearance_denominator")
    order = np.lexsort((j, i))
    i, j = i[order], j[order]
    d, required, margin = eval_pairs(i, j)
    # Any one separating axis gives a lower bound, independent of the FP64
    # projection kernel. Recheck all pairs not proven separated, including
    # interior, skew and near-parallel cases. Slack only enlarges this set.
    separation = np.maximum(lo[i]-hi[j], lo[j]-hi[i]).max(axis=1)
    critical = np.flatnonzero((separation <= required + slack) | (margin <= slack))
    proofs = []
    violations = np.zeros(len(i), dtype=bool)
    for k in critical:
        left, right = i[k], j[k]
        d2, bound, sign, s, t = _exact_gap(start[left], end[left], start[right], end[right],
                                            diameters[left], diameters[right])
        violations[k] = sign <= 0
        # Retain original FP64 extrema for well-separated pairs. For a
        # contested result compute the signed difference without cancellation.
        if sign <= 0 or margin[k] <= slack or len(i) == 1:
            raw = float(margin[k])
            d[k], required[k] = math.sqrt(float(d2)), float(bound)
            margin[k] = float(d2-bound**2)/(d[k]+required[k]) if sign else 0.0
            proofs.append({"member_a": member_ids[left], "member_b": member_ids[right],
                           "s": str(s), "t": str(t), "distance_squared_m2": str(d2),
                           "nominal_limit_m": str(bound), "stored_limit_hex": float(bound).hex(),
                           "binary_geometry_minus_nominal_squared_m2": str(d2-bound**2),
                           "raw_margin_m": raw, "margin_m": float(margin[k]), "sign": sign})

    def witness(offset):
        return {"member_a": member_ids[i[offset]], "member_b": member_ids[j[offset]],
                "axis_distance_m": float(d[offset]), "required_m": float(required[offset]),
                "margin_m": float(margin[offset])}

    bad = np.flatnonzero(violations)
    return {"status": "tube_clearance_violation" if len(bad) else "accept",
            "pairs": pairs, "retained": len(i), "excluded_by_bound": pairs-len(i),
            "axis_bound_passes": len(i)-len(critical), "rational_checks": len(critical),
            "boundary_proofs": proofs,
            "violations": [witness(k) for k in bad],
            "minimum_axis": witness(np.argmin(d)), "minimum_margin": witness(np.argmin(margin))}


def audit_clearance(record, saved):
    """Recheck the original exported rods, never regenerating or rebinding them."""
    _, mechanics = _frozen()
    g, src = record["l1"], record["l0"]
    validate_record(record, "geometry_only")
    archived = saved["details"]["clearance"]
    summary = saved["summary"]
    indices = {node: index for index, node in enumerate(g["node_ids"])}
    xyz = np.asarray(g["xyz_m"], dtype=np.float64)
    edges = np.array([[indices[node] for node in rod["ends"]] for rod in g["members"]])
    ids = [rod["id"] for rod in g["members"]]
    diameters = np.array([mechanics["sections"][rod["role"]]["outer_diameter_m"] for rod in g["members"]])
    observed = clearance(xyz, edges, diameters, ids)
    pair_count = math.comb(len(ids), 2) - sum(math.comb(k, 2) for k in Counter(edges.ravel()).values())
    axis = observed["minimum_axis"]
    margin = observed["minimum_margin"]
    axis_error = abs(axis["axis_distance_m"]-archived["minimum_axis"]["axis_distance_m"])
    margin_error = abs(margin["margin_m"]-archived["minimum_margin"]["margin_m"])
    source_match = (digest(record) == saved["details"]["roundtrip"]["record_sha256"]
                    and src["generator_config_sha256"].upper() == SEATS_HASH
                    and src["mechanics_sha256"].upper() == MECHANICS_HASH
                    and record["sections"] == _sections(mechanics))
    # Compare both witnesses, including the governing rod IDs and their radii.
    # A changed witness is reported even if its distance is numerically tied.
    same = all(observed[key] == archived[key] for key in ("minimum_axis", "minimum_margin"))
    summary_match = (summary["min_axis_distance_m"] == axis["axis_distance_m"]
                     and summary["min_clearance_margin_m"] == margin["margin_m"]
                     and summary["min_axis_member_a"] == axis["member_a"]
                     and summary["min_axis_member_b"] == axis["member_b"]
                     and summary["min_margin_member_a"] == margin["member_a"]
                     and summary["min_margin_member_b"] == margin["member_b"])
    counts_match = (pair_count == archived["pairs"] == observed["pairs"] == summary["clearance_pairs"]
                    == observed["excluded_by_bound"] + observed["axis_bound_passes"] + observed["rational_checks"])
    passed = (source_match and same and summary_match and counts_match and saved["passed"]
              and observed["status"] == archived["status"] == "accept" and margin["margin_m"] > 0
              and observed["violations"] == archived["violations"] == [])
    return {"passed": passed, "pairs": observed["pairs"], "min_margin_m": margin["margin_m"],
            "abs_error_m": margin_error, "axis_abs_error_m": axis_error,
            "seat_id": record["seat_id"], "geometry_id": g["geometry_id"],
            "source_match": source_match, "same_witnesses": same, "summary_match": summary_match,
            "counts_match": counts_match, "excluded_by_bound": observed["excluded_by_bound"],
            "axis_bound_passes": observed["axis_bound_passes"], "rational_checks": observed["rational_checks"],
            "minimum_axis": axis, "minimum_margin": margin, "archived_minimum_axis": archived["minimum_axis"],
            "archived_minimum_margin": archived["minimum_margin"],
            "violations": observed["violations"], "boundary_proofs": observed["boundary_proofs"]}


def _targets(seat, a, ids, xyz, grid_codes, surface, supports):
    """Recover geometry from coordinates. Use a rationalized sag for the independent oracle."""
    family, m, n = seat["family"], seat["m"], seat["n"]
    span_x, span_y = m*a, n*a
    length = max(span_x, span_y)
    diagonal = math.sqrt(span_x**2 + span_y**2)
    reference = {"a": a, "B": span_y, "D": diagonal}
    depth = reference[seat["h_reference"]] * seat["h_ratio"]
    chord = reference[seat["f_reference"]] if seat["f_reference"] else None
    f = seat["f_ratio"] * chord if chord else 0.0
    radius = ((chord / 2)**2 + f**2) / (2*f) if f else None
    reverse = {value: key for key, value in grid_codes.items()}
    keys = [reverse[node] for node in ids]
    low = np.array([level == "lower" for level, _, _ in keys])
    x = a * (np.array([i for _, i, _ in keys]) - (m-low.astype(float)) / 2)
    y = a * (np.array([j for _, _, j in keys]) - (n-low.astype(float)) / 2)
    domain = {"min_radicand_m2": None, "outside_node_ids": []}
    z = depth * (~low) + f
    errors = []
    if radius is not None:
        rho2 = y*y + (x*x if family == "C2" else 0)
        target_rad = radius**2-rho2
        actual_rad = radius**2-xyz[:, 1]**2 - (xyz[:, 0]**2 if family == "C2" else 0)
        bad = np.flatnonzero((target_rad < 0) | (actual_rad < 0))
        domain = {"min_radicand_m2": float(actual_rad.min()), "checked_points": len(ids),
                  "outside_node_ids": [ids[k] for k in bad]}
        if len(bad):
            errors.append("sphere_domain_exceeded" if family == "C2" else "cylinder_domain_exceeded")
        if np.any(target_rad < 0):
            return errors, {}, {"domain": domain}
        z -= rho2 / (radius + np.sqrt(target_rad))
    target = np.column_stack((x, y, z))
    error = np.linalg.norm(xyz-target, axis=1)
    peak = int(np.argmax(error))
    rel = float(error[peak]/length)
    if rel > checks.COORDINATE_REL_MAX:
        errors.insert(0, "target_param_mismatch")
    declared = surface.get("parameters", {})
    expected = {"m": m, "n": n, "Lx_m": span_x, "Ly_m": span_y, "ax_m": a, "ay_m": a,
                "rise_m": f, "radius_m": radius, "reference_chord_m": chord,
                "vertical_depth_m": depth, "analytic_crown_m": f+depth,
                "depth_designation": seat["h_reference"]}
    mismatch = []
    for field, expected_value in expected.items():
        given = declared.get(field)
        if field not in declared:
            mismatch.append(field)
        elif expected_value is None or isinstance(expected_value, str):
            if given != expected_value:
                mismatch.append(field)
        elif (type(given) not in (int, float) or not math.isfinite(given)
              or abs(given-expected_value) > (0 if field in ("m", "n") else length*checks.COORDINATE_REL_MAX)):
            mismatch.append(field)
    if surface.get("family") != family:
        mismatch.append("family")
    if mismatch:
        errors.append("target_declaration_mismatch")
    top, bottom = xyz[~low], xyz[low]
    ids_by_key = {key: idx for idx, key in enumerate(keys)}
    fitted_r, fitted_top, center, fit_range = checks._fit_radius(top, family)
    if family == "F1":
        offsets = fitted_top - bottom[:, 2]
    else:
        q = bottom[:, 1]**2 + (bottom[:, 0]**2 if family == "C2" else 0)
        offsets = None
        if fitted_r and (fitted_r**2 >= q).all():
            offsets = center + np.sqrt(fitted_r**2-q) - bottom[:, 2]
        elif "target_param_mismatch" not in errors:
            errors.append("target_param_mismatch")
    support_z = []
    index = {node: k for k, node in enumerate(ids)}
    for row in supports:
        node = row["node_id"]
        if node not in index:
            errors.append("support_identity_mismatch")
            continue
        pos = index[node]
        support_z.append({"node_id": node, "dofs": row["dofs"], "z_m": float(xyz[pos, 2]),
                          "target_z_m": float(z[pos]), "absolute_error_m": float(abs(xyz[pos, 2]-z[pos]))})
        if xyz[pos, 2] != row["z_m"]:
            errors.append("support_elevation_mismatch")
    spacing_x = [float(xyz[ids_by_key["upper", i+1, 0], 0] - xyz[ids_by_key["upper", i, 0], 0])
                 for i in range(m)]
    spacing_y = [float(xyz[ids_by_key["upper", 0, j+1], 1] - xyz[ids_by_key["upper", 0, j], 1])
                 for j in range(n)]
    ranges = {"F1": (1/18, 1/10), "C1": (1/50, 1/20), "C2": (1/60, 1/30)}
    depth_ratio = depth / (diagonal if family == "C2" else span_y)
    low_ref, high_ref = ranges[family]
    summary = {"max_coordinate_error_m": float(error[peak]), "max_coordinate_error_rel": rel,
               "worst_coordinate_node_id": ids[peak], "measured_Lx_m": float(np.ptp(top[:, 0])),
               "measured_Ly_m": float(np.ptp(top[:, 1])),
               "max_spacing_error_m": max(abs(value-a) for value in spacing_x+spacing_y),
               "max_support_elevation_error_m": max((w["absolute_error_m"] for w in support_z), default=None),
               "fitted_radius_m": fitted_r, "fitted_curvature_per_m": 1/fitted_r if fitted_r else 0.0,
               "fitted_crown_m": fitted_top, "highest_upper_node_z_m": float(top[:, 2].max()),
               "fitted_h_min_m": float(offsets.min()) if offsets is not None else None,
               "fitted_h_max_m": float(offsets.max()) if offsets is not None else None,
               "h_over_B_or_D": depth_ratio, "depth_reference_low": low_ref,
               "depth_reference_high": high_ref, "outside_depth_reference": not low_ref <= depth_ratio <= high_ref,
               "synthetic_boundary": seat["synthetic_boundary"]}
    details = {"targets": expected, "domain": domain, "support_elevations": support_z,
               "spacing_x_m": spacing_x, "spacing_y_m": spacing_y,
               "bad_declaration_fields": mismatch, "fitted_center_z_m": center,
               "fit_radial_range_or_flatness_m": fit_range,
               "target_curvature_per_m": 1/radius if radius else 0.0,
               "target_discrete_highest_m": float(z[~low].max())}
    return errors, summary, details


def _cells(m, n, grid_codes, xyz, index):
    rows, errors = [], []
    for i, j in product(range(m), range(n)):
        top = [grid_codes["upper", i+di, j+dj] for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1))]
        bottom = grid_codes["lower", i, j]
        faces = checks.face_depths(xyz[[index[node] for node in top]], xyz[index[bottom]])
        if (all(row["normal_m"] is not None for row in faces)
                and np.sign(faces[0]["normal_m"]) != np.sign(faces[1]["normal_m"])):
            errors.append("pyramid_depth_sign_mismatch")
        for row in faces:
            rows.append({"i": i, "j": j, "corners": top, "lower_node": bottom, **row})
            if row["status"] != "pass":
                errors.append(row["status"])
    return rows, errors


def validate(record, seat, a):
    """Validate an exported JSON record against a controller-supplied frozen target."""
    config, mechanics = _frozen()
    m, n, family = seat["m"], seat["n"], seat["family"]
    g, src = record["l1"], record["l0"]
    xyz = np.asarray(g["xyz_m"], dtype=float)
    ids, members = g["node_ids"], g["members"]
    roles = Counter(member["role"] for member in members)
    actual_scale = _actual_scale(len(members))
    errors, details, cells = [], {}, []
    summary = {"nodes": len(ids), "members": len(members), "actual_scale": actual_scale,
               **{key: roles[key] for key in ("upper_chord", "lower_chord", "web")}}

    def result():
        return {"passed": not errors, "errors": list(dict.fromkeys(errors)), "summary": summary,
                "cells": cells, "details": details}

    if xyz.shape != (len(ids), 3) or not np.isfinite(xyz).all():
        errors.append("invalid_coordinate_array")
        return result()
    addresses = checks.expected_grid(m, n)
    declared = {(row["layer"], row["i"], row["j"]): row["id"] for row in record["node_grid"]}
    if declared != addresses or len(record["node_grid"]) != len(addresses):
        errors.append("node_grid_identity_mismatch")
    topology_errors, member_rows = checks._topology(ids, xyz, members, addresses, m, n)
    errors.extend(topology_errors)
    expected_counts = {"upper_chord": 2*m*n+m+n, "lower_chord": 2*m*n-m-n, "web": 4*m*n}
    if len(ids) != (m+1)*(n+1)+m*n or roles != expected_counts or len(members) != 8*m*n:
        errors.append("geometry_count_mismatch")
    if [row["id"] for row in members] != [str(i+1) for i in range(8*m*n)]:
        errors.append("member_id_or_order_mismatch")
    if actual_scale != seat["scale"]:
        errors.append("scale_mismatch")
    details["topology"] = {"expected_member_counts": expected_counts, "rows_checked": len(member_rows),
                           "mismatches": [row for row in member_rows if not row["matches_expected_id_and_endpoints"]]}
    if topology_errors:
        return result()
    target_errors, metrics, targets = _targets(seat, a, ids, xyz, addresses, g["surface"], record["supports"])
    errors.extend(target_errors)
    summary.update(metrics)
    details.update(targets)
    plan = _plan(m, n, a)
    for name in ("parent_design_id", "project_id"):
        if not isinstance(src.get(name), str) or not src[name].strip():
            errors.append("invalid_design_identifier")
    if (record["seat_id"] != seat["seat_id"] or record["name"] != family or src["variant"] != family
            or src["purpose"] != "dev_pilot" or src["base_design"] != plan
            or src["template_version"] != config["template_version"]
            or src["source_id"] != "synthetic:" + digest([plan, seat])
            or src["project_id"] != "design:" + digest(plan) or src["parent_design_id"] != "plan:" + digest(plan)
            or g["group_id"] != src["parent_design_id"]
            or any(src.get(field) != value for field, value in _source_hashes().items())):
        errors.append("design_origin_mismatch")
    if record["material"] != mechanics["material"] or record["sections"] != _sections(mechanics):
        errors.append("material_or_section_mismatch")
    try:
        validate_record(record, "geometry_only")
        rt = roundtrip(record)
        summary["max_roundtrip_m"] = rt["max_abs_coordinate_diff_m"]
        details["roundtrip"] = rt
    except ContractError as exc:
        errors.append(exc.code)
        details["schema_error"] = str(exc)
    if g["canonical_fingerprint"] != _fingerprint(g):
        errors.append("canonical_fingerprint_mismatch")
    index = {node: k for k, node in enumerate(ids)}
    edges = np.array([[index[a_node], index[b_node]] for a_node, b_node in (row["ends"] for row in members)])
    angle = checks.angular_check(xyz, edges)
    details["angles"] = angle
    if angle["status"] != "pass":
        errors.append(angle["status"])
    summary.update(min_angle_deg=angle["min_angle_deg"], angle_pairs=angle["pairs_checked"],
                   min_angle_node_id=ids[angle["minimum_node_index"]],
                   at_or_below_45_deg_pairs=angle["at_or_below_45_deg_pairs"])
    cells, cell_errors = _cells(m, n, addresses, xyz, index)
    errors.extend(cell_errors)
    valid = [row for row in cells if row["normal_m"] is not None]
    if len(valid) != 2*m*n:
        errors.append("incomplete_face_depths")
    if valid:
        worst = min(valid, key=lambda row: row["normal_m"])
        summary.update(min_vertical_depth_m=min(row["vertical_m"] for row in valid),
                       min_normal_depth_m=worst["normal_m"], min_depth_i=worst["i"],
                       min_depth_j=worst["j"], min_depth_face=worst["face"], faces=len(cells))
    diameters = np.array([mechanics["sections"][row["role"]]["outer_diameter_m"] for row in members])
    clr = clearance(xyz, edges, diameters, [row["id"] for row in members])
    details["clearance"] = clr
    if clr["status"] != "accept":
        errors.append(clr["status"])
    axis, margin = clr["minimum_axis"], clr["minimum_margin"]
    summary.update(clearance_pairs=clr["pairs"], clearance_retained=clr["retained"],
                   min_axis_distance_m=axis["axis_distance_m"], min_axis_member_a=axis["member_a"],
                   min_axis_member_b=axis["member_b"], min_clearance_margin_m=margin["margin_m"],
                   min_margin_member_a=margin["member_a"], min_margin_member_b=margin["member_b"])
    return result()


# Offline controls use only sealed P2.1-A cards or short algebraic fixtures.
def _result(expected, actual, **measurement):
    return {"expected": expected, "actual": actual, "passed": expected == actual, **measurement}


def _config_check():
    config, mechanics = _frozen()
    # Independent transcription of the two work-order tables, not generated from the seat list.
    allocations = ("1T* 1T 1V 1B 2V* 2T 3T 3B 5R* 5R 4R 4R "
                   "1V* 1T 1T 1B 3T* 2V 2T 3B 4R* 5R 5R 4R "
                   "1T* 1V 1T 1B 3T* 3T 2V 2B 4R 4R 5R* 5R").split()
    grids = (((7, 6), (9, 5), (8, 6), (10, 5)), ((10, 9), (13, 7), (11, 9), (12, 10)),
             ((15, 12), (19, 10), (16, 12), (16, 14)), ((20, 16), (24, 13), (19, 17), (21, 17)),
             ((24, 19), (30, 16), (24, 20), (25, 20)))
    categories = ("regular", "aspect", "thickness", "boundary")
    role_names = {"T": "pilot_fit", "V": "pilot_val", "B": "pilot_boundary_diag",
                  "R": "pilot_scale_resource_diag"}
    assert config["source_sha256"] == mechanics["source_sha256"] == SPEC_DIGEST
    assert config["generation_order"] == [f"seat_{i:02d}" for i in range(36)]
    assert config["contract"] == mechanics["contract"] == VERSION
    assert config["seed"]["entropy"] == 20261213 and config["seed"]["spawn_key"] == [22, 1, "index", "k"]
    assert config["rules"]["max_attempts_per_seat"] == 20 and config["rules"]["max_attempts_per_pass"] == 720
    assert config["spacing_m"]["offset"] == 2.6 and config["spacing_m"]["multiplier"] == 0.6
    for k, assignment in enumerate(grids, 1):
        row = config["scale_grid"][f"S{k}"]
        assert tuple(row["members_inclusive"]) == BOUNDS[k-1]
        for category, shape in zip(categories, assignment, strict=True):
            assert tuple(row[category]) == shape
    for i, (code, seat) in enumerate(zip(allocations, config["seats"], strict=True)):
        rank = int(code[0])
        category = i % 4
        family = ("F1", "C1", "C2")[i//12]
        assert (seat["index"], seat["seat_id"], seat["family"], seat["category"], seat["coarse"]) == (
            i, f"seat_{i:02d}", family, categories[category], ("small", "medium", "large")[(i%12)//4])
        assert seat["role"] == code[1] and seat["star"] is code.endswith("*")
        assert seat["use"] == role_names[code[1]] and seat["purpose"] == "dev_pilot"
        assert seat["synthetic_boundary"] is (category == 3)
        assert seat["support_prototype"] == family
        assert (seat["m"], seat["n"]) == grids[rank-1][category]
        assert seat["scale"] == f"S{rank}" == _actual_scale(8*seat["m"]*seat["n"])
        if family == "F1":
            forecast = ("a" if category == 3 and rank > 1 else "B",
                        (0.06, 0.06, 0.075, 0.1 if rank == 1 else 1.75)[category], None, 0.0)
        elif family == "C1":
            forecast = ("B", 0.04 if category == 2 else 0.03, "B", 0.205 if category == 3 else 0.2)
        else:
            forecast = ("D", 0.028 if category == 2 else 0.022, "D", 0.2 if category == 3 else 0.15)
        assert (seat["h_reference"], seat["h_ratio"], seat["f_reference"], seat["f_ratio"]) == forecast
    return _result("accept", "accept", grids=20, seats=len(config["seats"]), seat_hash=SEATS_HASH,
                   mechanics_hash=MECHANICS_HASH, roles=dict(Counter(row["role"] for row in config["seats"])))


def _sealed(name):
    from ..p2_schema.review_probes import CARDS_RUN, CARDS_GATE
    base = CONFIGS.parent / "runs/1.2/p2_1a" / CARDS_RUN
    gate = (base / "gate_pending.json").read_bytes()
    assert sha256(gate).hexdigest().upper() == CARDS_GATE
    path = f"cards/{name}/geometry.json"
    raw = (base / path).read_bytes()
    assert sha256(raw).hexdigest().upper() == json.loads(gate)["sealed_sha256"][path]
    return json.loads(raw)


def _card_check():
    measured = []
    for family in ("F1", "C1", "C2"):
        card = _sealed(family)
        validate_record(card, "geometry_only")
        test = checks.validate_card(card)
        assert test["passed"] and len(test["cells"]) == 60 and len(test["members"]) == 240
        g = card["l1"]
        assert g["surface"]["family"] == family == card["l0"]["variant"] == card["name"]
        assert card["l0"]["purpose"] == "template_card"
        parameters = g["surface"]["parameters"]
        assert (parameters["Lx_m"], parameters["Ly_m"], parameters["m"], parameters["n"]) == (18, 15, 6, 5)
        assert parameters["vertical_depth_m"] == 1.5
        if family == "F1":
            assert parameters["depth_designation"] == "flat_reference_depth"
            assert parameters["rise_m"] == 0 and parameters["analytic_crown_m"] == 1.5
        else:
            chord = 15 if family == "C1" else math.sqrt(549)
            assert parameters["depth_designation"] == "synthetic_curvature_contrast_depth"
            assert math.isclose(parameters["reference_chord_m"], chord, rel_tol=1e-14)
            assert math.isclose(parameters["rise_m"], chord/5, rel_tol=1e-14)
            assert math.isclose(parameters["radius_m"], 0.725*chord, rel_tol=1e-14)
            assert math.isclose(parameters["analytic_crown_m"], chord/5+1.5, rel_tol=1e-14)
        reference = card["reference_case"]
        loads = {r["node_id"]: r["xyz_n"] for r in reference["nodal_forces"]}
        assert len(loads) == len(reference["nodal_forces"]) == 20
        force = force_fingerprint(g["node_ids"], [loads.get(key, [0, 0, 0]) for key in g["node_ids"]])
        assert force == reference["force_fingerprint"]
        measured.append({"family": family, "geometry_id": g["geometry_id"], "force": force,
                         "max_coordinate_error_rel": test["summary"]["coordinate_relative_error"]})
    return _result("accept", "accept", source="frozen_cards", measured=measured)


def _card_fault(scale):
    card = _sealed("F1" if scale else "C2")
    xyz = card["l1"]["xyz_m"]
    for index, (x, y, z) in enumerate(xyz):
        if scale:
            xyz[index] = [1000*x, 1000*y, 1000*z]
        else:
            diagonal = math.sqrt(549)
            r = 1.45 * diagonal
            xyz[index][2] = math.sqrt(r*r-x*x-y*y)-r+diagonal/5+(1.5 if index < 42 else 0)
    result = checks.validate_card(card)
    measurements = {row["metric"]: row["measured"] for row in result["targets"]}
    return _result("target_param_mismatch", (result["errors"] or ["accept"])[0],
                   errors=result["errors"], corner_z_m=xyz[0][2], fitted_radius_m=measurements["fitted_radius"],
                   max_coordinate_error_m=measurements["maximum_node_euclidean_difference"],
                   max_coordinate_error_rel=result["summary"]["coordinate_relative_error"])


def _adapt_card(family):
    """In-memory revalidation fixture. Reuse card points and member table, never sample."""
    card = _sealed(family)
    config, mechanics = _frozen()
    g = deepcopy(card["l1"])
    pars = g["surface"]["parameters"]
    sphere = family == "C2"
    seat = {"seat_id": "fixture", "family": family, "m": 6, "n": 5, "scale": "S1",
            "purpose": "dev_pilot", "synthetic_boundary": True, "h_reference": "D" if sphere else "B",
            "h_ratio": 1.5/math.sqrt(549) if sphere else 0.1, "f_reference": "D" if sphere else None,
            "f_ratio": 0.2 if sphere else 0.0}
    pars.update(ax_m=3.0, ay_m=3.0, depth_designation=seat["h_reference"])
    pars.setdefault("reference_chord_m", None)
    pars.setdefault("radius_m", None)
    src = _origin(_plan(6, 5, 3.0), seat, config["template_version"], g["node_ids"], g["members"])
    g.update(source_id=src["source_id"], group_id=src["parent_design_id"])
    supports = []
    for row in card["node_grid"]:
        if row["layer"] != "upper":
            continue
        boundary = int(row["i"] in (0, 6)) + int(row["j"] in (0, 5))
        if boundary == 2 or (sphere and boundary == 1):
            node = row["id"]
            supports.append({"node_id": node, "dofs": list("XYZ" if boundary == 2 else "Z"),
                             "z_m": g["xyz_m"][g["node_ids"].index(node)][2]})
    return seat, {"seat_id": seat["seat_id"], "name": family, "node_grid": card["node_grid"],
                  "l0": src, "l1": g, "supports": supports, "material": mechanics["material"],
                  "sections": _sections(mechanics)}


def _pilot_fault(mode, expected):
    seat, record = _adapt_card("F1" if mode == "shuffle" else "C2")
    g = record["l1"]
    before = validate(record, seat, 3.0)
    assert before["passed"], before["errors"]
    if mode == "target":
        g["xyz_m"][10][2] += 0.01
        g["geometry_id"] = geometry_identity(dict(zip(g["node_ids"], g["xyz_m"], strict=True)), g["members"])
        g["canonical_fingerprint"] = _fingerprint(g)
    elif mode == "declaration":
        g["surface"]["parameters"]["radius_m"] *= 2
    elif mode == "identity":
        g["geometry_id"] = "0"*64
    elif mode == "shuffle":
        record["node_grid"] = record["node_grid"][1:] + record["node_grid"][:1]
        g["node_ids"].reverse()
        g["xyz_m"].reverse()
    elif mode == "swap":
        record["l0"]["node_map"]["source_to_si"].update({"1": "2", "2": "1"})
        record["l0"]["node_map"]["si_to_source"].update({"1": "2", "2": "1"})
    result = validate(record, seat, 3.0)
    if mode == "shuffle":
        assert result["cells"] == before["cells"] and result["summary"]["max_coordinate_error_m"] == 0
    return _result(expected, (result["errors"] or ["accept"])[0], errors=result["errors"],
                   original_passed=before["passed"], max_coordinate_error_rel=result["summary"]["max_coordinate_error_rel"],
                   altered=mode, faces=len(result["cells"]))


def _face_fault(collinear):
    points = np.array([[0, 0, 0], [0.5, 0, 0] if collinear else [1, 0, 0], [1, 0, 0] if collinear else [1, 1, 0],
                       [0, 1, 0]], dtype=float)
    offset = 0.5 if collinear else 0.001
    faces = checks.face_depths(points, np.array([0.5, 0.5, -offset]))
    assert faces[1]["status"] == ("pass" if collinear else "insufficient_pyramid_depth")
    return _result("degenerate_pyramid_face" if collinear else "insufficient_pyramid_depth",
                   faces[0]["status"], faces=faces,
                   cross_norm=float(np.linalg.norm(np.cross(points[1]-points[0], points[2]-points[0]))))


def _clearance_fixture(case):
    if case == "broad":
        card = _sealed("C2")["l1"]
        points = np.array(card["xyz_m"])
        edges = np.array([[int(node)-1 for node in row["ends"]] for row in card["members"]])
        diameters = np.array([0.114 if row["role"] == "web" else 0.159 for row in card["members"]])
    else:
        gap = 0.114+0.001 if case == "touch" else 0.120
        points = np.array([[x, 0, z] for x in (0, gap, 1, 1.161) for z in (0.0, 1.0)])
        edges = np.arange(8).reshape((4, 2))
        diameters = np.array([0.114, 0.114, 0.159, 0.159])
    keys = [str(i+1) for i in range(len(edges))]
    measured = clearance(points, edges, diameters, keys)
    full = clearance(points, edges, diameters, keys, exhaustive=True)
    for key in ("minimum_axis", "minimum_margin", "violations", "pairs"):
        assert measured[key] == full[key], key
    if case == "mixed":
        assert measured["minimum_axis"]["member_a"] == "1" and measured["minimum_margin"]["member_a"] == "3"
        assert abs(measured["minimum_axis"]["axis_distance_m"]-.12) < 1e-14
        assert abs(measured["minimum_margin"]["margin_m"]-.001) < 1e-14
    elif case == "broad":
        assert 0 < measured["retained"] < full["retained"]
    else:
        assert measured["minimum_margin"]["margin_m"] == 0.0
    return _result("tube_clearance_violation" if case == "touch" else "accept",
                   measured["status"], measured=measured, exhaustive=full)


def _oblique_contact(side):
    """Astra B4. Independent distance oracle along the (24,-7,0)/25 normal."""
    px, py = 3/4 + side*1e-8*24/25, 2 - side*1e-8*7/25
    points = np.array([[0., 0., 0.], [49/64, 21/8, 0.], [px, py, 0.], [px, py, 3.]])
    x, y = Fraction.from_float(px), Fraction.from_float(py)
    exact = (24*x - 7*y)/25
    location = (7*x + 24*y) * 64 / (7*625)
    assert 0 < location < 1 and (exact > Fraction(4, 25)) - (exact < Fraction(4, 25)) == side
    if not side:
        assert location == Fraction(3408, 4375)
    expected = "accept" if side > 0 else "tube_clearance_violation"
    observations = []
    for exchange, rev_a, rev_b in product((False, True), repeat=3):
        segments = [[1, 0] if rev_a else [0, 1], [3, 2] if rev_b else [2, 3]]
        names = ["slope", "vertical"]
        parameters = [1-location if rev_a else location, Fraction(int(rev_b))]
        if exchange:
            segments.reverse()
            names.reverse()
            parameters.reverse()
        edges = np.array(segments)
        checked = clearance(points, edges, np.array([0.159, 0.159]), names)
        full = clearance(points, edges, np.array([0.159, 0.159]), names, exhaustive=True)
        assert checked == full and checked["pairs"] == checked["rational_checks"] == 1
        proof, = checked["boundary_proofs"]
        assert [Fraction(proof["s"]), Fraction(proof["t"])] == parameters
        assert Fraction(proof["distance_squared_m2"]) == exact**2
        assert proof["sign"] == side and Fraction(proof["nominal_limit_m"]) == Fraction(4, 25)
        assert len(checked["violations"]) == int(side <= 0)
        observations.append({"edges": segments, "status": checked["status"], **proof})
    statuses = {row["status"] for row in observations}
    return _result(expected, next(iter(statuses)) if len(statuses) == 1 else "order_dependent",
                   geometry_m=points.tolist(), offset_m=side*1e-8, exact_distance_m=str(exact),
                   extent_count=len(observations), exhaustive_equal=True, orders=observations)


def fixture_cases():
    return {"C-G-OBLIQUE-EQ": partial(_oblique_contact, 0),
            "C-G-OBLIQUE-MINUS": partial(_oblique_contact, -1),
            "C-G-OBLIQUE-PLUS": partial(_oblique_contact, 1),
            "C-G-CONFIG": _config_check, "C-G-CARDS": _card_check,
            "C-G-SCALE": partial(_card_fault, True), "C-G-RADIUS": partial(_card_fault, False),
            "C-G-TARGET": partial(_pilot_fault, "target", "target_param_mismatch"),
            "C-G-DECL": partial(_pilot_fault, "declaration", "target_declaration_mismatch"),
            "C-G-IDENTITY": partial(_pilot_fault, "identity", "geometry_identity_mismatch"),
            "C-G-SHUFFLE": partial(_pilot_fault, "shuffle", "accept"),
            "C-G-SWAP": partial(_pilot_fault, "swap", "source_mapping_unverified"),
            "C-G-COLLINEAR": partial(_face_fault, True), "C-G-DEPTH": partial(_face_fault, False),
            "C-G-MIXED": partial(_clearance_fixture, "mixed"), "C-G-TOUCH": partial(_clearance_fixture, "touch"),
            "C-G-BROAD": partial(_clearance_fixture, "broad")}
