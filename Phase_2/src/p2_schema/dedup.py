"""Topology, proper rigid alignment and parent-group closure for P2.0."""

from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import combinations
import json
from uuid import UUID

import networkx as nx
import numpy as np

from .io_adapters import load_historical


@dataclass(frozen=True)
class Geometry:
    """Coordinates are SI metres in a right-handed, +Z-up representation.

    By default the input is expressed on shared normalized axes. A different
    frame identifier, or None for unknown frame identity, disables position-
    only physical correspondence across the two frames. Trusted parent node
    keys may identify physical nodes across different frames.
    """

    identifier: str
    xyz: np.ndarray
    edges: np.ndarray
    step_m: float | None = 0.0
    project: str | None = None
    parent: str | None = None
    node_keys: tuple | None = None
    frame_id: str | None = "normalized_si_z_up"


def _lengths(g):
    if g.xyz.ndim != 2 or g.xyz.shape[1] != 3 or not np.isfinite(g.xyz).all():
        raise ValueError("bad_geometry_coordinates")
    if (g.edges.ndim != 2 or g.edges.shape[1] != 2 or len(g.edges) == 0
            or np.any(g.edges < 0) or np.any(g.edges >= len(g.xyz))):
        raise ValueError("bad_geometry_edges")
    if len(np.unique(np.sort(g.edges, axis=1), axis=0)) != len(g.edges):
        raise ValueError("duplicate_edge")
    lengths = np.linalg.norm(g.xyz[g.edges[:, 1]] - g.xyz[g.edges[:, 0]], axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths <= 0.0):
        raise ValueError("zero_or_nonfinite_member")
    return lengths


def _graph(g):
    graph = nx.Graph()
    graph.add_nodes_from(range(len(g.xyz)))
    graph.add_edges_from(g.edges.tolist())
    return graph


@dataclass(frozen=True)
class ShapeIndex:
    lengths: np.ndarray
    graph: nx.Graph
    degrees: tuple
    radii: np.ndarray
    sorted_radii: np.ndarray


def shape_index(g):
    """Cache conservative screening inputs once per geometry in pair inventories."""
    lengths = _lengths(g)
    graph = _graph(g)
    degrees = tuple(sorted(dict(graph.degree()).values()))
    radii = np.linalg.norm(g.xyz - g.xyz.mean(axis=0), axis=1)
    return ShapeIndex(lengths, graph, degrees, radii, np.sort(radii))


def canonical_fingerprint(g):
    """Quick invariant index. Even unequal keys retain the exact candidate search."""
    graph = _graph(g)
    radii = np.linalg.norm(g.xyz - g.xyz.mean(axis=0), axis=1)
    topology = nx.weisfeiler_lehman_graph_hash(graph)
    numbers = np.concatenate((np.sort(radii), np.sort(_lengths(g))))
    rounded = np.round(numbers, 6).astype("<f8", copy=False)
    return sha256(topology.encode("ascii") + rounded.tobytes()).hexdigest()


def _aligned(xyz, reference, radius_limit=None):
    cx = xyz.mean(axis=0)
    cy = reference.mean(axis=0)
    x, y = xyz - cx, reference - cy
    u, _, vt = np.linalg.svd(x.T @ y)
    handedness = np.linalg.det(u @ vt)
    rotation = u @ np.diag([1.0, 1.0, 1.0 if handedness >= 0 else -1.0]) @ vt
    residual = y - x @ rotation
    distances = np.linalg.norm(residual, axis=1)
    translation = cy - cx @ rotation
    best = {
        "ex_m": float(distances.max()), "rms_m": float(np.sqrt(np.mean(distances**2))),
        "det_rotation": float(np.linalg.det(rotation)), "rotation": rotation.tolist(),
        "translation_m": translation.tolist(), "fit_method": "centroid_least_squares",
    }
    if radius_limit is not None and best["rms_m"] <= radius_limit < best["ex_m"]:
        best["centroid_ex_m"] = best["ex_m"]
        offset, method = _refine_translation(residual, radius_limit)
        count = float(np.linalg.norm(residual - offset, axis=1).max())
        if count < best["ex_m"]:
            best.update(ex_m=count, translation_m=(translation + offset).tolist(), fit_method=method)
    return best


def _refine_translation(residual, radius_limit):
    """Find and directly verify feasible translations at the current proper rotation."""
    guess = 0.5 * (residual.min(axis=0) + residual.max(axis=0))
    guess_radius = float(np.linalg.norm(residual - guess, axis=1).max())
    if guess_radius <= radius_limit:
        return guess, "feasible_box_center_translation"
    # The enclosing ball problem is convex in (center, radius). A failed finite
    # iteration is only evidence of an unresolved search, never an exclusion.
    from scipy.optimize import minimize

    scale = max(guess_radius, np.finfo(float).tiny)
    points = residual / scale
    start = np.r_[guess / scale, 1.0]

    def constraints(parameters):
        offsets = points - parameters[:3]
        return parameters[3] ** 2 - np.einsum("ij,ij->i", offsets, offsets)

    def derivative(parameters):
        return np.column_stack((2 * (points - parameters[:3]), np.full(len(points), 2 * parameters[3])))

    trial = minimize(lambda p: p[3], start, jac=lambda p: np.array([0., 0., 0., 1.]),
                     method="SLSQP", bounds=[(None, None)] * 3 + [(0., None)],
                     constraints={"type": "ineq", "fun": constraints, "jac": derivative},
                     options={"maxiter": 40, "ftol": 1e-13})
    center = scale * trial.x[:3]
    if np.isfinite(center).all() and np.linalg.norm(residual - center, axis=1).max() < guess_radius:
        return center, "enclosing_ball_translation_candidate"
    return guess, "box_center_translation_candidate"


def residual_decision(ex_m, el, delta_m, lmin_m):
    ex_max = max(1e-4, 2.5 * delta_m)
    el_max = max(1e-4, 5 * delta_m / lmin_m)
    if ex_m <= ex_max and el <= el_max:
        return "merge"
    return "isolate" if ex_m <= max(0.002, 20 * delta_m) else "distinct"


class _SearchLimit(Exception):
    pass


class _Matcher(nx.algorithms.isomorphism.GraphMatcher):
    def __init__(self, left, right, allowed, cap):
        super().__init__(left, right)
        self.allowed = allowed
        self.cap = cap
        self.visits = 0

    def candidate_pairs_iter(self):
        for left, right in super().candidate_pairs_iter():
            if self.allowed is not None and right not in self.allowed[left]:
                continue
            self.visits += 1
            if self.visits > self.cap:
                raise _SearchLimit
            yield left, right


def _candidate_sets(left, right, band):
    """Use necessary invariants only: degree and sorted interpoint distances."""
    # Each pair distance can move by at most twice the max point residual.
    from scipy.spatial.distance import cdist

    distances = []
    for g in (left, right):
        centered = g.xyz - g.xyz.mean(axis=0)
        distances.append(np.sort(cdist(centered, centered), axis=1))
    dx, dy = distances
    # Numerical slack is for pruning only. Measured acceptance thresholds stay fixed.
    magnitude = max(1.0, float(dx.max()), float(dy.max()))
    limit = 2 * band + 64 * np.finfo(np.float64).eps * magnitude
    ordered_y = np.argsort(dy[:, -1])
    max_y = dy[ordered_y, -1]
    allowed = []
    for profile in dx:
        start = np.searchsorted(max_y, profile[-1] - limit, side="left")
        end = np.searchsorted(max_y, profile[-1] + limit, side="right")
        allowed.append({
            int(j) for j in ordered_y[start:end] if np.max(np.abs(profile - dy[j])) <= limit
        })
    return allowed


def _present_source(value):
    if isinstance(value, str):
        return value.strip() or None
    return None


def _source_match(left, right):
    pairs = ((left.project, right.project), (left.parent, right.parent))
    return any((key := _present_source(a)) is not None and key == _present_source(b) for a, b in pairs)


def _edges_on_right(left, right, order):
    mapped = {tuple(sorted((int(order[i]), int(order[j])))) for i, j in left.edges}
    actual = {tuple(sorted((int(i), int(j)))) for i, j in right.edges}
    return mapped - actual, actual - mapped


def _physical_mapping(left, right, tolerance):
    if left.node_keys is not None and right.node_keys is not None:
        if not all(len(g.node_keys) == len(g.xyz) == len(set(g.node_keys)) for g in (left, right)):
            raise ValueError("invalid_physical_node_keys")
        target = {key: i for i, key in enumerate(right.node_keys)}
        if set(left.node_keys) != set(target):
            return None, "physical_node_sets_differ"
        return np.asarray([target[key] for key in left.node_keys]), "verified_parent_node_keys"

    left_frame = _present_source(left.frame_id)
    right_frame = _present_source(right.frame_id)
    if left_frame is None or right_frame is None:
        return None, "unknown_declared_frame"
    if left_frame != right_frame:
        return None, "different_declared_frames"

    closest = _position_order(left.xyz, right.xyz, tolerance)
    if closest is not None:
        return closest, "unique_shared_axis_position"
    return None, "shared_axis_positions_unresolved"


def _position_order(source, target, tolerance):
    from scipy.spatial import cKDTree

    # An order-independent same-axis shift is tried before arbitrary rotations.
    # The explicit bound applies to actual coordinates after that shift.
    def centered(xyz):
        center = 0.5 * (xyz.min(axis=0) + xyz.max(axis=0))
        return xyz - center

    distances, matches = cKDTree(centered(target)).query(centered(source), k=2)
    closest = matches[:, 0]
    if (np.max(distances[:, 0]) <= tolerance < np.min(distances[:, 1])
            and len(set(closest)) == len(source)):
        return closest
    return None


def _radius_reject(left_shape, right_shape, band):
    """A necessary screening bound, independent of rotation and graph indexing."""
    largest = max(1.0, float(left_shape.sorted_radii[-1]), float(right_shape.sorted_radii[-1]))
    slack = 64 * np.finfo(float).eps * largest
    return float(np.max(np.abs(left_shape.sorted_radii - right_shape.sorted_radii))) > 2 * band + slack


def _coordinate_orders(left, right, band, max_visits):
    """Enumerate geometry-only matches for rewire diagnostics on small ambiguous graphs."""
    if len(left.xyz) > 192:
        return [], False, 0
    from scipy.spatial.distance import cdist

    allowed = _candidate_sets(left, right, band)
    if any(not candidates for candidates in allowed):
        return [], True, 0
    dx, dy = cdist(left.xyz, left.xyz), cdist(right.xyz, right.xyz)
    proof_limit = 2 * band + 64 * np.finfo(float).eps * max(1.0, float(dx.max()), float(dy.max()))
    ordering = sorted(range(len(allowed)), key=lambda i: (len(allowed[i]), i))
    order = np.full(len(allowed), -1, dtype=int)
    used = set()
    matches = []
    visits = 0

    def search(depth):
        nonlocal visits
        if depth == len(ordering):
            metrics = _aligned(left.xyz, right.xyz[order], band)
            if metrics["ex_m"] <= band:
                matches.append((order.copy(), metrics))
            elif metrics["rms_m"] <= band:
                raise _SearchLimit
            return
        current = ordering[depth]
        preceding = ordering[:depth]
        for candidate in sorted(allowed[current] - used):
            visits += 1
            if visits > max_visits:
                raise _SearchLimit
            if np.any(np.abs(dx[current, preceding] - dy[candidate, order[preceding]]) > proof_limit):
                continue
            order[current] = candidate
            used.add(candidate)
            search(depth + 1)
            used.remove(candidate)

    try:
        search(0)
    except _SearchLimit:
        return matches, False, visits
    return matches, True, visits


def _refined_topology(left_graph, right_graph, max_visits):
    """Individualize jointly refined structural colors before any graph mapping."""
    from collections import Counter, defaultdict

    neighbors_l = [tuple(sorted(left_graph[node])) for node in left_graph]
    neighbors_r = [tuple(sorted(right_graph[node])) for node in right_graph]
    n = len(neighbors_l)
    visits = 0

    def refine(colors_l, colors_r):
        while True:
            labels = {}
            refined = []
            for neighbors, colors in ((neighbors_l, colors_l), (neighbors_r, colors_r)):
                signatures = ((colors[i], tuple(sorted(colors[j] for j in adjacent)))
                              for i, adjacent in enumerate(neighbors))
                refined.append([labels.setdefault(key, len(labels)) for key in signatures])
            new_l, new_r = refined
            if Counter(new_l) != Counter(new_r):
                return None
            if len(labels) == len(set(colors_l)):
                return new_l, new_r
            colors_l, colors_r = new_l, new_r

    pending = [([len(nodes) for nodes in neighbors_l], [len(nodes) for nodes in neighbors_r])]
    while pending:
        if visits >= min(max_visits, 64):
            return None, False, visits
        visits += 1
        result = refine(*pending.pop())
        if result is None:
            continue
        colors_l, colors_r = result
        left_sets, right_sets = defaultdict(list), defaultdict(list)
        for index in range(n):
            left_sets[colors_l[index]].append(index)
            right_sets[colors_r[index]].append(index)
        undecided = [key for key in left_sets if len(left_sets[key]) > 1]
        if not undecided:
            return np.asarray([right_sets[key][0] for key in colors_l]), True, visits
        key = min(undecided, key=lambda color: (len(left_sets[color]), color))
        if len(right_sets[key]) >= min(max_visits, 64):
            return None, False, visits
        chosen = left_sets[key][0]
        individual = max(left_sets) + 1
        new_left = colors_l.copy()
        new_left[chosen] = individual
        for target in reversed(right_sets[key]):
            new_right = colors_r.copy()
            new_right[target] = individual
            pending.append((new_left, new_right))
    return None, True, visits


def _evaluate_mapping(left, right, order, left_lengths, limits):
    missing, added = _edges_on_right(left, right, order)
    mapped_edges = order[left.edges]
    lengths = np.linalg.norm(right.xyz[mapped_edges[:, 1]] - right.xyz[mapped_edges[:, 0]], axis=1)
    denominators = np.minimum(left_lengths, lengths)
    el = None if np.any(denominators == 0) else float(np.max(np.abs(left_lengths - lengths) / denominators))
    metrics = _aligned(left.xyz, right.xyz[order], limits["ex_limit_m"])
    return metrics | {
        "el": el, "mapping": order.tolist(), "edge_consistent": not (missing or added),
        "missing_right_edges": sorted(missing), "added_right_edges": sorted(added),
    }


def _hard_source_compare(left, right, shapes, result, precision_known, max_visits):
    left_shape, right_shape = shapes
    position_limit = result["ex_limit_m"]
    tolerance = max(position_limit, 64 * np.finfo(float).eps * max(1.0, float(left_shape.radii.max())))
    order, method = _physical_mapping(left, right, tolerance)
    result["correspondence_method"] = method
    result["initial_correspondence_method"] = method
    shared_axes = method not in {"different_declared_frames", "unknown_declared_frame"}
    if method == "physical_node_sets_differ":
        return result | {"decision": "topology_error", "reason": method}
    if order is not None:
        metrics = _evaluate_mapping(left, right, order, left_shape.lengths, result)
        result["attempts"].append(metrics)
        result.update(metrics)
        if not metrics["edge_consistent"]:
            return result | {"decision": "topology_error", "reason": "hard_source_edges_changed_under_physical_mapping"}
        near = precision_known and metrics["ex_m"] <= position_limit and metrics["el"] <= result["el_limit"]
        return result | {"decision": "merge", "reason": "proper_rigid_alignment_near_duplicate" if near else
                         "hard_source_binding_topology_verified"}

    if not _radius_reject(left_shape, right_shape, position_limit):
        orders, complete, visits = _coordinate_orders(left, right, position_limit, max_visits)
        result["searched_to_end"] = complete
        result["coordinate_candidate_visits"] = visits
        for candidate, _ in orders:
            metrics = _evaluate_mapping(left, right, candidate, left_shape.lengths, result)
            result["attempts"].append(metrics)
        if not complete:
            return result | {"decision": "isolate", "reason": "hard_source_physical_correspondence_unresolved"}
        if result["attempts"]:
            choices = {attempt["edge_consistent"] for attempt in result["attempts"]}
            best = min(result["attempts"], key=lambda row: row["ex_m"])
            result.update(best)
            result["correspondence_method"] = "geometry_only_proper_rigid_map"
            if choices == {False}:
                if not shared_axes:
                    return result | {"decision": "isolate", "reason": "hard_source_unaligned_frame_edges_unresolved"}
                return result | {"decision": "topology_error", "reason": "hard_source_edges_changed_under_physical_mapping"}
            if len(choices) > 1:
                return result | {"decision": "isolate", "reason": "hard_source_ambiguous_physical_edges"}
            near = precision_known and best["el"] <= result["el_limit"]
            return result | {"decision": "merge", "reason": "proper_rigid_alignment_near_duplicate" if near else
                             "hard_source_binding_topology_verified"}

    if shared_axes:
        plan = _position_order(left.xyz[:, :2], right.xyz[:, :2], tolerance)
        if plan is not None:
            metrics = _evaluate_mapping(left, right, plan, left_shape.lengths, result)
            result["attempts"].append(metrics)
            result["correspondence_method"] = "unique_shared_plan_position"
            unchanged = metrics["edge_consistent"]
            return result | metrics | {
                "decision": "merge" if unchanged else "topology_error",
                "reason": "hard_source_binding_topology_verified" if unchanged else
                "hard_source_edges_changed_under_physical_mapping",
            }

    order, complete, visits = _refined_topology(left_shape.graph, right_shape.graph, max_visits)
    result.update(correspondence_method="joint_structural_refinement", structural_refinement_visits=visits,
                  searched_to_end=complete)
    if order is None:
        return result | {"decision": "topology_error" if complete else "isolate",
                         "reason": "hard_source_has_changed_edges" if complete else "hard_source_topology_unresolved"}
    metrics = _evaluate_mapping(left, right, order, left_shape.lengths, result)
    if not metrics["edge_consistent"]:
        raise AssertionError("structural_topology_witness_invalid")
    result["attempts"].append(metrics)
    # An abstract graph isomorphism does not identify physical endpoints when
    # the model changed shape and no shared identifiers or frame locate them.
    return result | metrics | {"decision": "isolate", "reason": "hard_source_physical_correspondence_unresolved"}


def compare(left, right, max_visits=200_000, *, shapes=None):
    """Compare exact positions with endpoint consistency under one common mapping."""
    left_shape, right_shape = shapes if shapes is not None else (shape_index(left), shape_index(right))
    hard_source = _source_match(left, right)
    lmin = float(min(left_shape.lengths.min(), right_shape.lengths.min()))
    known_precision = left.step_m is not None and right.step_m is not None
    steps = [step for step in (left.step_m, right.step_m) if step is not None]
    if any(not np.isfinite(step) or step < 0 for step in steps):
        raise ValueError("invalid_coordinate_quantum")
    delta = max(steps, default=0.0)
    band = max(0.002, 20 * delta)
    result = {
        "left_id": left.identifier, "right_id": right.identifier, "hard_source": hard_source,
        "left_frame_id": left.frame_id, "right_frame_id": right.frame_id,
        "delta_m": delta if known_precision else None, "lmin_m": lmin,
        "ex_limit_m": max(1e-4, 2.5 * delta), "el_limit": max(1e-4, 5 * delta / lmin),
        "isolation_band_m": band, "attempts": [], "searched_to_end": True,
        "ex_m": None, "el": None, "det_rotation": None, "mapping": None, "candidate_visits": 0,
        "coordinate_candidate_visits": 0,
    }
    if (len(left.xyz) != len(right.xyz) or len(left.edges) != len(right.edges)
            or left_shape.degrees != right_shape.degrees):
        return result | {
            "decision": "topology_error" if hard_source else "distinct",
            "reason": "incompatible_graph_counts_or_degree_sequence",
        }
    if hard_source:
        return _hard_source_compare(left, right, (left_shape, right_shape), result, known_precision, max_visits)
    if known_precision and _radius_reject(left_shape, right_shape, band):
        return result | {"decision": "distinct", "reason": "conservative_radius_screen"}

    allowed = _candidate_sets(left, right, band) if known_precision else None
    matcher = _Matcher(left_shape.graph, right_shape.graph, allowed, max_visits)
    best = None
    ambiguous = False
    try:
        for node_map in matcher.isomorphisms_iter():
            order = np.asarray([node_map[index] for index in range(len(left.xyz))])
            metrics = _evaluate_mapping(left, right, order, left_shape.lengths, result)
            if not metrics["edge_consistent"]:
                raise AssertionError("mapped_edges_differ")
            result["attempts"].append(metrics)
            if best is None or (metrics["ex_m"], metrics["el"]) < (best["ex_m"], best["el"]):
                best = metrics
            decision = residual_decision(metrics["ex_m"], metrics["el"], delta, lmin)
            if known_precision and decision == "merge":
                return result | metrics | {
                    "decision": "merge", "reason": "proper_rigid_alignment_near_duplicate",
                    "searched_to_end": False, "candidate_visits": matcher.visits,
                }
            if decision == "isolate" or metrics["rms_m"] <= band or not known_precision:
                ambiguous = True
    except _SearchLimit:
        result["searched_to_end"] = False
        ambiguous = True
    finally:
        matcher.reset_recursion_limit()
    result["candidate_visits"] = matcher.visits
    if best is not None:
        result.update(best)
    if ambiguous:
        return result | {"decision": "isolate", "reason": "mixed_band_unknown_precision_or_search_limit"}
    return result | {"decision": "distinct", "reason": "excluded_all_spatial_topology_matches"}


def close_groups(geometries, rows):
    geometries = tuple(geometries)
    members_by_id = {g.identifier: g for g in geometries}
    if len(members_by_id) != len(geometries):
        raise ValueError("duplicate_geometry_id")
    if any(not isinstance(key, str) or not key.strip() for key in members_by_id):
        raise ValueError("invalid_geometry_id")
    parents = {key: key for key in members_by_id}

    def find(key):
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    quarantine = set()
    pairs = set()
    for row in rows:
        a, b = row["left_id"], row["right_id"]
        if a not in parents or b not in parents:
            raise ValueError("unknown_pair_member")
        if a == b:
            raise ValueError("self_pair")
        key = frozenset((a, b))
        if key in pairs:
            raise ValueError("duplicate_pair")
        pairs.add(key)
        if row["hard_source"] is not _source_match(members_by_id[a], members_by_id[b]):
            raise ValueError("pair_hard_source_mismatch")
        if row["decision"] not in {"merge", "distinct", "isolate", "topology_error"}:
            raise ValueError("unknown_pair_decision")
        if row["decision"] == "merge" or row["hard_source"]:
            parents[find(b)] = find(a)
        if row["decision"] in ("isolate", "topology_error"):
            quarantine.update((a, b))
    if len(pairs) != len(parents) * (len(parents) - 1) // 2:
        raise ValueError("pair_coverage_incomplete")
    members = {}
    for key in parents:
        members.setdefault(find(key), []).append(key)
    assigned = {}
    quarantined_groups = set()
    for keys in members.values():
        key = "group:" + sha256(json.dumps(sorted(keys), separators=(",", ":")).encode()).hexdigest()
        assigned.update({member: key for member in keys})
        if quarantine.intersection(keys):
            quarantined_groups.add(key)
    return assigned, quarantined_groups


def validate_split(groups, quarantine, roles, *, require_unique=False):
    from .schema import ContractError, validate_split as check_assignments

    if set(groups) != set(roles):
        raise ValueError("split_missing_geometry")
    if quarantine.intersection(groups.values()):
        raise ValueError("split_quarantined_group")
    assignments = [{"group_id": group, "use": roles[item]} for item, group in groups.items()]
    try:
        return check_assignments(assignments, require_unique=require_unique)
    except ContractError as exc:
        code = "split_cross_group" if exc.code == "forced_cross_group" else exc.code
        raise ValueError(code) from exc


def _rng(purpose, item):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(20261213, spawn_key=(10, purpose, item, 1))))


def _masked(normal, index):
    rng = _rng(2, index)
    nodes = rng.permutation(len(normal.xyz))
    members = rng.permutation(len(normal.edges))
    inverse = np.argsort(nodes)
    edges = inverse[normal.edges[members]].copy()
    directions = rng.integers(0, 2, size=len(edges), dtype=np.bool_)
    edges[directions] = edges[directions, ::-1]
    anonymous = UUID(bytes=_rng(4, index).bytes(16), version=4)
    return Geometry(str(anonymous), normal.xyz[nodes], edges, normal.step_m), nodes.tolist(), members.tolist(), directions.tolist()


def _compare_all(geometries, expected_groups, mode):
    rows = []
    shapes = [shape_index(g) for g in geometries]
    fingerprints = [canonical_fingerprint(g) for g in geometries]
    for (i, left), (j, right) in combinations(enumerate(geometries), 2):
        row = compare(left, right, shapes=(shapes[i], shapes[j]))
        expected = "merge" if expected_groups[i] == expected_groups[j] else "distinct"
        row.update({
            "mode": mode, "expected": expected, "passed": expected == row["decision"],
            "left_fingerprint": fingerprints[i], "right_fingerprint": fingerprints[j],
            "left_index": i, "right_index": j,
        })
        rows.append(row)
    groups, quarantine = close_groups(geometries, rows)
    valid_roles = {g.identifier: expected_groups[i] for i, g in enumerate(geometries)}
    forced = []
    for row in rows:
        if row["expected"] != "merge":
            continue
        cross_roles = valid_roles | {row["right_id"]: "forced_cross_sibling"}
        outcome = _split_outcome(groups, quarantine, cross_roles)
        forced.append({"left_id": row["left_id"], "right_id": row["right_id"],
                       "expected": "split_cross_group", "actual": outcome,
                       "passed": outcome == "split_cross_group"})
    cross_split = "split_cross_group" if len(forced) == 3 and all(row["passed"] for row in forced) else "unexpected_verdict"
    try:
        independent_count = validate_split(groups, quarantine, valid_roles)
    except ValueError:
        independent_count = None
    result = {
        "mode": mode, "groups": groups, "quarantine": sorted(quarantine),
        "independent_count": independent_count, "forced_cross_split": cross_split,
        "forced_cross_splits": forced,
        "passed": independent_count == 3 and cross_split == "split_cross_group"
        and len(set(groups.values())) == 3 and all(row["passed"] for row in rows),
    }
    return rows, result


def _split_outcome(groups, quarantine, roles, *, require_unique=False):
    try:
        validate_split(groups, quarantine, roles, require_unique=require_unique)
    except ValueError as exc:
        return str(exc)
    return "accepted"


def historical_evidence(root):
    from .schema import legacy_record, roundtrip, validate_record

    sources = load_historical(root)
    original = [Geometry(
        s.source_id, s.xyz_m, s.edges, s.coordinate_quantum_m, s.project_id, s.parent_design_id
    ) for s in sources]
    masked_specs = [_masked(g, index) for index, g in enumerate(original)]
    masked = [entry[0] for entry in masked_specs]
    expected = [s.project_id for s in sources]
    with_source, source_closure = _compare_all(original, expected, "source_retained")
    with_masks, masked_closure = _compare_all(masked, expected, "identities_masked_permuted")
    for row in with_source + with_masks:
        i, j = row["left_index"], row["right_index"]
        row["left_axis_to_si"] = sources[i].to_si
        row["right_axis_to_si"] = sources[j].to_si
        if row["mode"] == "source_retained":
            row["left_node_order"] = list(sources[i].node_ids)
            row["right_node_order"] = list(sources[j].node_ids)
        else:
            row["left_node_order"] = list(range(len(masked[i].xyz)))
            row["right_node_order"] = list(range(len(masked[j].xyz)))
    geometries = []
    for s, g in zip(sources, original, strict=True):
        result = legacy_record(
            source_id=s.source_id, source_path=s.source_path, source_sha256=s.source_sha256,
            project_id=s.project_id, parent_design_id=s.parent_design_id, source_length=s.source_length,
            coordinate_quantum_m=s.coordinate_quantum_m, source_convention=s.source_convention,
            to_si=s.to_si, node_ids=s.node_ids, member_ids=s.member_ids, xyz_m=s.xyz_m,
            edges=s.edges, member_roles=s.member_roles, group_id=source_closure["groups"][s.source_id],
            canonical_fingerprint=canonical_fingerprint(g), unknown_reason=s.unknown_reason,
        )
        validate_record(result, "legacy_geometry_regression", independent=s.independent_truth())
        geometries.append(result)
    masking = [
        {
            "geometry_id": g.identifier, "node_order_from_input": n, "member_order_from_input": m,
            "endpoint_flip_mask": f, "permutation_key": [10, 2, index, 1],
            "uuid_key": [10, 4, index, 1],
            "permutation_initial_sha256": sha256(json.dumps(_rng(2, index).bit_generator.state, sort_keys=True).encode()).hexdigest(),
            "uuid_initial_sha256": sha256(json.dumps(_rng(4, index).bit_generator.state, sort_keys=True).encode()).hexdigest(),
        }
        for index, (g, n, m, f) in enumerate(masked_specs)
    ]
    return {
        "sources": [s.provenance() for s in sources], "groups": with_source + with_masks,
        "closures": [source_closure, masked_closure], "geometries": geometries,
        "roundtrips": [roundtrip(record) for record in geometries], "masking": masking,
        "source_truth": [{"source_id": source.source_id, **source.independent_truth()} for source in sources],
        "source_precision_trace": [source.precision_trace() for source in sources],
        "passed": source_closure["passed"] and masked_closure["passed"],
    }


def _fixture_geometry(identifier="a", xyz=None, edges=None, step=0.0, parent=None):
    points = [[-0.5, 0, 0], [0.5, 0, 0], [-0.5, 2, 0], [1.5, 0, 2]]
    links = [[0, 1], [0, 2], [2, 3]]
    return Geometry(
        identifier, np.asarray(points if xyz is None else xyz, dtype=float),
        np.asarray(links if edges is None else edges, dtype=int), step, parent=parent,
    )


def _fixture_compare(case, expected, left, right):
    result = compare(left, right)
    return result | {"case": case, "expected": expected, "actual": result["decision"],
                     "detail": result["reason"], "passed": result["decision"] == expected}


def _fixture_transformed(case, quantized):
    a = _fixture_geometry()
    perm = np.asarray([2, 0, 3, 1])
    inverse = np.argsort(perm)
    angle = 0.11 if quantized else np.pi / 3
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                         [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    moved = a.xyz[perm] @ rotation + [47, -23, 71]
    b = _fixture_geometry("b", np.round(moved, 4) if quantized else moved,
                          inverse[a.edges[::-1, ::-1]], step=1e-4 if quantized else 0.0)
    return _fixture_compare(case, "merge", a, b)


def _fixture_curvature():
    a = _fixture_geometry(parent="base_design")
    x = a.xyz.copy()
    x[3, 2] += 2.0
    return _fixture_compare("DE-03", "merge", a, _fixture_geometry("b", x, parent="base_design"))


def _fixture_chain():
    a, b, c = _chain_inputs()
    rows = [compare(x, y) for x, y in combinations([a, b, c], 2)]
    groups, quarantine = close_groups([c, a, b], rows[::-1])
    decisions = [row["decision"] for row in rows]
    split = _split_outcome(groups, quarantine, {"a": "T", "b": "T", "c": "V"})
    passed = (decisions == ["merge", "distinct", "merge"]
              and len(set(groups.values())) == 1 and not quarantine and split == "split_cross_group")
    return {"case": "DE-04", "expected": "one_transitive_group",
            "actual": "one_transitive_group" if passed else "wrong_transitive_group",
            "detail": {"decisions": decisions, "independent_count": len(set(groups.values())),
                       "forced_end_split": split, "pairs": rows}, "passed": passed}


def _chain_inputs():
    a = _fixture_geometry(parent="base_design")
    points = a.xyz.copy()
    points[3, 2] += 2.0
    b = _fixture_geometry("b", points, parent="base_design")
    c = _fixture_geometry("c", points + [10, 12, -14])
    return a, b, c


def _fixture_mixed():
    a = _fixture_geometry(step=1e-6)
    moved = a.xyz.copy()
    moved[0, 0] -= 0.00008
    moved[1, 0] += 0.00008
    result = _fixture_compare("DE-06", "isolate", a, _fixture_geometry("b", moved, step=1e-6))
    result["passed"] &= (
        len(result["attempts"]) == 1 and abs(result["ex_m"] - 0.00008) < 1e-14
        and abs(result["el"] - 0.00016) < 1e-14
    )
    return result


def _fixture_boundary():
    actual = residual_decision(1e-4, 1e-4, 1e-6, 1.0)
    return {"case": "DE-07", "expected": "merge", "actual": actual,
            "ex_m": 1e-4, "el": 1e-4, "lmin_m": 1.0, "delta_m": 1e-6,
            "detail": "inclusive equality for both thresholds", "passed": actual == "merge"}


def _fixture_closure_quality(case, policy):
    a = _fixture_geometry()
    b = _fixture_geometry("b", a.xyz + [5, 0, 0])
    c = _fixture_geometry("c", 3 * a.xyz)
    rows = [compare(x, y) for x, y in combinations([a, b, c], 2)]
    if policy:
        rows = [row | {"decision": policy} for row in rows]
    groups, quarantine = close_groups([a, b, c], rows)
    try:
        count = validate_split(groups, quarantine, {"a": "development", "b": "development", "c": "development"})
    except ValueError:
        count = None
    actual = "correct" if count == 2 else "reject"
    expected = "reject" if policy else "correct"
    return {"case": case, "expected": expected, "actual": actual, "detail": count,
            "passed": actual == expected}


def _fixture_rewire():
    a = _fixture_geometry(parent="same_design")
    b = _fixture_geometry("b", edges=[[0, 1], [0, 3], [2, 3]], parent="same_design")
    return _fixture_compare("DE-11", "topology_error", a, b)


def _fixture_proper_only():
    a = _fixture_geometry()
    b = _fixture_geometry("b", a.xyz * [-1, 1, 1])
    return _fixture_compare("DE-12", "distinct", a, b)


def _fixture_unknown_or_limited(case, step, limit):
    a = _fixture_geometry()
    b = _fixture_geometry("b", a.xyz, step=step)
    result = compare(a, b, max_visits=limit)
    return result | {"case": case, "expected": "isolate", "actual": result["decision"],
                     "detail": result["reason"], "passed": result["decision"] == "isolate"}


def _fixture_later_mapping():
    points = np.array([[1., 1., 1.], [1., -1., -1.], [-1., 1., -1.], [-1., -1., 1.]])
    links = list(combinations(range(4), 2))
    a = _fixture_geometry(xyz=points, edges=links)
    b = _fixture_geometry("b", xyz=points * [-1, 1, 1], edges=links)
    result = _fixture_compare("DE-15", "merge", a, b)
    result["passed"] &= len(result["attempts"]) > 1
    return result


def _fixture_rewire_and_control(case, square, rewire, rotate=False):
    if square:
        points = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
        loops = [[0, 1], [1, 2], [2, 3], [0, 3]]
        edges = loops + [[0, 2]]
        target_edges = loops + [[1, 3]] if rewire else edges
    else:
        points = np.array([[1., 0., 0.], [.1, 1., 0.], [-1., 2., 0.], [0., 0., 4.]])
        edges = [[0, 1], [0, 2], [2, 3]]
        target_edges = [[0, 1], [0, 3], [2, 3]] if rewire else edges
    a = _fixture_geometry(xyz=points, edges=edges, parent="same_design")
    perm = np.array([0, 2, 1, 3])
    inverse = np.argsort(perm)
    xyz = points[perm]
    if rotate:
        xyz = xyz @ np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]) + [1., 2., 3.]
    b = _fixture_geometry("b", xyz, inverse[target_edges], parent="same_design")
    result = _fixture_compare(case, "topology_error" if rewire else "merge", a, b)
    groups, quarantine = close_groups([a, b], [result])
    outcome = _split_outcome(groups, quarantine, {"a": "T", "b": "T"})
    result.update(physical_left_edges=edges, physical_right_edges=target_edges, row_permutation=perm.tolist(),
                  affected_groups=sorted(quarantine), split_outcome=outcome,
                  left_order_x_mean_m=float(np.mean(points[:, 0])), right_order_x_mean_m=float(np.mean(xyz[:, 0])))
    result["passed"] &= len(set(groups.values())) == 1 and outcome == ("split_quarantined_group" if rewire else "accepted")
    return result


def _fixture_star():
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [-1., -1., 0.]])
    shifted = points.copy()
    shifted[0, 2] = .00016
    links = [[0, 1], [0, 2], [0, 3]]
    a = _fixture_geometry(xyz=points, edges=links)
    b = _fixture_geometry("b", shifted, links)
    result = _fixture_compare("DE-21", "merge", a, b)
    result["passed"] &= (abs(result["ex_m"] - .00008) < 1e-12
                         and abs(result["centroid_ex_m"] - .00012) < 1e-12
                         and result["el"] <= 1.28e-8 + 1e-14)
    return result


def _fixture_bad_pair_evidence(case, expected):
    a, b, c = _chain_inputs()
    rows = [compare(x, y) for x, y in combinations([a, b, c], 2)]
    geometries = [a, b, c]
    if expected == "pair_coverage_incomplete":
        rows.pop()
    elif expected == "duplicate_geometry_id":
        geometries.append(a)
    elif expected == "duplicate_pair":
        rows.append(rows[0] | {"left_id": "b", "right_id": "a"})
    elif expected == "unknown_pair_member":
        rows[0]["left_id"] = "foreign"
    try:
        close_groups(geometries, rows)
    except ValueError as exc:
        actual = str(exc)
    else:
        actual = "unexpected_accept"
    return {"case": case, "expected": expected, "actual": actual,
            "detail": [[row["left_id"], row["right_id"]] for row in rows], "passed": actual == expected}


def _fixture_whitespace():
    a = _fixture_geometry()
    left = Geometry("a", a.xyz, a.edges, project="  ", parent="\t")
    right = Geometry("b", 2 * a.xyz, a.edges, project=" ", parent="\t")
    result = _fixture_compare("DE-26", "distinct", left, right)
    result["passed"] &= not result["hard_source"]
    return result


def _fixture_split_controls(case, expected):
    a, b, c = _chain_inputs()
    records = [a, b, c]
    rows = [compare(x, y) for x, y in combinations(records, 2)]
    if expected == "split_quarantined_group":
        target = Geometry("d", c.xyz + np.array([[0.0, 0.0, .001], [0., 0., -.001],
                                                [0., 0., 0.], [0., 0., 0.]]), c.edges)
        rows += [compare(node, target) for node in records]
        records.append(target)
    groups, quarantine = close_groups(records, rows)
    roles = {record.identifier: "T" for record in records}
    actual = _split_outcome(groups, quarantine, roles, require_unique=expected == "same_use_repeated_group")
    details = {"decisions": [row["decision"] for row in rows], "quarantined_groups": len(quarantine),
               "groups": groups, "target_linked_only_by_isolation": expected == "split_quarantined_group"}
    transferred = expected != "split_quarantined_group" or (
        groups["a"] == groups["b"] == groups["c"] and groups["a"] in quarantine
        and groups["a"] != groups["d"] and groups["d"] in quarantine
    )
    return {"case": case, "expected": expected, "actual": actual, "detail": details,
            "passed": actual == expected and transferred}


def _fixture_structural_lattice():
    # One analytic graph stresses the topology search. It has no engineering
    # state, sample role, solver output, or connection to any later task.
    m, n = 24, 20
    first = (m + 1) * (n + 1)
    points = [(i, j, 0.) for i in range(m + 1) for j in range(n + 1)]
    points += [(i + .5, j + .5, -1.) for i in range(m) for j in range(n)]
    edges = []
    for i in range(m + 1):
        for j in range(n + 1):
            p = i * (n + 1) + j
            if i < m:
                edges.append((p, p + n + 1))
            if j < n:
                edges.append((p, p + 1))
            if i < m and j < n:
                q = first + i * n + j
                edges.extend((q, endpoint) for endpoint in (p, p + 1, p + n + 1, p + n + 2))
                if i < m - 1:
                    edges.append((q, q + n))
                if j < n - 1:
                    edges.append((q, q + 1))
    a = _fixture_geometry(xyz=points, edges=edges, parent="fixture_same_parent")
    transformed = a.xyz.copy()
    transformed[:, 2] += a.xyz[:, 0] ** 2 / 10
    perm = (np.arange(len(points)) * 101 + 83) % len(points)
    b = _fixture_geometry("b", transformed[perm], np.argsort(perm)[a.edges], parent="fixture_same_parent")
    result = _fixture_compare("DE-29", "merge", a, b)
    result.update(nodes=len(points), edges=len(edges))
    result["passed"] &= (
        result["correspondence_method"] == "unique_shared_plan_position"
        and result["edge_consistent"] and result["candidate_visits"] == 0
    )
    return result


def _fixture_radius():
    a = _fixture_geometry()
    b = _fixture_geometry("b", 2 * a.xyz)
    result = compare(a, b, shapes=(shape_index(a), shape_index(b)))
    return result | {"case": "DE-30", "expected": "distinct", "actual": result["decision"],
                     "detail": result["reason"], "passed": result["decision"] == "distinct"
                     and result["reason"] == "conservative_radius_screen" and result["candidate_visits"] == 0}


def _fixture_rotated_frames():
    points = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
    edges = np.array([[0, 1], [1, 2], [2, 3], [0, 3], [0, 2]])
    perm = np.array([0, 2, 1, 3])
    proper_rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    left = Geometry("a", points, edges, parent="same_design", frame_id="local_frame_a")
    rotated = points[perm] @ proper_rotation + [10., 20., 0.]
    right = Geometry("b", rotated, np.argsort(perm)[edges], parent="same_design", frame_id="local_frame_b")
    result = _fixture_compare("DE-31", "isolate", left, right)

    unknown = compare(left, replace(right, frame_id=None))
    keys = ("corner_0", "corner_1", "corner_2", "corner_3")
    keyed = compare(replace(left, node_keys=keys),
                    replace(right, node_keys=tuple(keys[i] for i in perm)))
    result["passed"] &= (
        result["reason"] == "hard_source_ambiguous_physical_edges"
        and result["initial_correspondence_method"] == "different_declared_frames"
        and result["coordinate_candidate_visits"] > 0 and result["candidate_visits"] == 0
        and unknown["decision"] == "isolate"
        and unknown["initial_correspondence_method"] == "unknown_declared_frame"
        and keyed["decision"] == "merge" and keyed["correspondence_method"] == "verified_parent_node_keys"
        and keyed["coordinate_candidate_visits"] == 0 and keyed["edge_consistent"]
    )
    result.update(unknown_frame_control=unknown, verified_parent_key_control=keyed,
                  injected_rotation=proper_rotation.tolist(), row_permutation=perm.tolist())
    return result


def fixture_cases():
    return {
        "DE-01": lambda: _fixture_transformed("DE-01", False),
        "DE-02": lambda: _fixture_transformed("DE-02", True),
        "DE-03": _fixture_curvature,
        "DE-04": _fixture_chain,
        "DE-05": lambda: _fixture_compare("DE-05", "distinct", _fixture_geometry(),
                                           _fixture_geometry("b", 2 * _fixture_geometry().xyz)),
        "DE-06": _fixture_mixed,
        "DE-07": _fixture_boundary,
        "DE-08": lambda: _fixture_closure_quality("DE-08", None),
        "DE-09": lambda: _fixture_closure_quality("DE-09", "merge"),
        "DE-10": lambda: _fixture_closure_quality("DE-10", "isolate"),
        "DE-11": _fixture_rewire,
        "DE-12": _fixture_proper_only,
        "DE-13": lambda: _fixture_unknown_or_limited("DE-13", None, 200_000),
        "DE-14": lambda: _fixture_unknown_or_limited("DE-14", 0.0, 1),
        "DE-15": _fixture_later_mapping,
        "DE-16": lambda: _fixture_rewire_and_control("DE-16", True, True),
        "DE-17": lambda: _fixture_rewire_and_control("DE-17", True, False),
        "DE-18": lambda: _fixture_rewire_and_control("DE-18", False, True),
        "DE-19": lambda: _fixture_rewire_and_control("DE-19", False, False),
        "DE-20": lambda: _fixture_rewire_and_control("DE-20", False, True, rotate=True),
        "DE-21": _fixture_star,
        "DE-22": lambda: _fixture_bad_pair_evidence("DE-22", "pair_coverage_incomplete"),
        "DE-23": lambda: _fixture_bad_pair_evidence("DE-23", "duplicate_geometry_id"),
        "DE-24": lambda: _fixture_bad_pair_evidence("DE-24", "duplicate_pair"),
        "DE-25": lambda: _fixture_bad_pair_evidence("DE-25", "unknown_pair_member"),
        "DE-26": _fixture_whitespace,
        "DE-27": lambda: _fixture_split_controls("DE-27", "split_quarantined_group"),
        "DE-28": lambda: _fixture_split_controls("DE-28", "same_use_repeated_group"),
        "DE-29": _fixture_structural_lattice,
        "DE-30": _fixture_radius,
        "DE-31": _fixture_rotated_frames,
    }
