"""Generate the three frozen P2.1-A double-layer geometry cards."""

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ..p2_schema.dedup import Geometry, canonical_fingerprint
from ..p2_schema.schema import VERSION, force_fingerprint, geometry_identity


FAMILIES = ("F1", "C1", "C2")


def load_targets(path):
    """Read the frozen card configuration supplied by the controller."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def topology(m, n):
    """Lay out upper and lower lattice indices, then number undirected edges."""
    upper = {(i, j): 1 + i * (n + 1) + j for i in range(m + 1) for j in range(n + 1)}
    first_lower = len(upper) + 1
    lower = {(i, j): first_lower + i * n + j for i in range(m) for j in range(n)}
    if set(upper.values()).intersection(lower.values()):
        raise ValueError("duplicate_node")

    roles = {"upper_chord": [], "lower_chord": [], "web": []}
    for layer, role in ((upper, "upper_chord"), (lower, "lower_chord")):
        for (i, j), here in layer.items():
            for neighbor in ((i + 1, j), (i, j + 1)):
                if neighbor in layer:
                    roles[role].append(tuple(sorted((here, layer[neighbor]))))
    for (i, j), bottom in lower.items():
        for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1)):
            roles["web"].append(tuple(sorted((bottom, upper[i + di, j + dj]))))

    ordered = [(role, a, b) for role, pairs in roles.items() for a, b in sorted(pairs)]
    members = [{"id": str(member_id), "ends": [str(a), str(b)], "role": role}
               for member_id, (role, a, b) in enumerate(ordered, 1)]
    return upper, lower, members


def surface_parameters(name, rule, grid):
    height = grid["h_m"]
    if name == "F1":
        return {"vertical_depth_m": height, "rise_m": 0.0, "analytic_crown_m": height,
                "depth_designation": rule["depth_designation"]}
    span = grid["Ly_m"] if name == "C1" else math.hypot(grid["Lx_m"], grid["Ly_m"])
    rise = span * rule["rise_over_reference"]
    radius = span**2 / (8 * rise) + rise / 2
    return {"vertical_depth_m": height, "rise_m": rise, "radius_m": radius,
            "reference_chord_m": span, "analytic_crown_m": height + rise,
            "depth_designation": rule["depth_designation"]}


def card_coordinates(name, grid, parameters, upper, lower):
    """Build coordinates with one domain check over both layers before taking roots."""
    node_grid, plan_xy = [], []
    for layer, lattice, inset in (("upper", upper, 0.0), ("lower", lower, 0.5)):
        for (i, j), index in lattice.items():
            node_grid.append({"id": str(index), "layer": layer, "i": i, "j": j})
            plan_xy.append((
                -grid["Lx_m"] / 2 + (i + inset) * grid["ax_m"],
                -grid["Ly_m"] / 2 + (j + inset) * grid["ay_m"],
            ))
    xy = np.asarray(plan_xy, dtype=np.float64)
    height = grid["h_m"]
    if name == "F1":
        z = np.full(len(xy), height, dtype=np.float64)
    else:
        radius = parameters["radius_m"]
        squares = xy[:, 1] ** 2 if name == "C1" else np.sum(xy**2, axis=1)
        radicands = radius**2 - squares
        negative = np.flatnonzero(radicands < 0)
        if negative.size:
            label = "sphere_domain_exceeded" if name == "C2" else "cylinder_domain_exceeded"
            failed_nodes = [node_grid[index]["id"] for index in negative]
            raise ValueError(f"{label}: {failed_nodes}")
        z = np.sqrt(radicands) - radius + parameters["rise_m"] + height
    z[len(upper):] -= height
    return node_grid, np.column_stack((xy, z))


def reference_case(target, grid, upper, node_ids):
    m, n = grid["m"], grid["n"]
    corner_ids = [str(upper[i, j]) for i, j in ((0, 0), (0, n), (m, 0), (m, n))]
    interior_ids = [str(upper[i, j]) for i in range(1, m) for j in range(1, n)]
    force = dict.fromkeys(interior_ids, target["force_per_loaded_node_n"])
    full = [force.get(node_id, [0.0, 0.0, 0.0]) for node_id in node_ids]
    material = dict(target["material"])
    diameter, thickness = material["outer_diameter_m"], material["wall_thickness_m"]
    material["area_m2"] = math.pi * thickness * (diameter - thickness)
    return {
        "supports": [{"node_id": node_id, "dofs": list(target["support_dofs"])} for node_id in corner_ids],
        "nodal_forces": [{"node_id": node_id, "xyz_n": list(force[node_id])} for node_id in interior_ids],
        "self_weight": target["self_weight"],
        "material": material,
        "force_fingerprint": force_fingerprint(node_ids, full),
    }


def generate_cards(config_path):
    """Generate P2.1-A cards, separating provenance and the reference loading case."""
    raw_config = Path(config_path).read_bytes()
    target = json.loads(raw_config.decode("utf-8"))
    grid = target["grid"]
    m, n = grid["m"], grid["n"]
    if (m, n) != (6, 5) or target["contract"] != VERSION or set(target["cards"]) != set(FAMILIES):
        raise ValueError("frozen_card_target_mismatch")
    upper, lower, members = topology(m, n)
    edge_indices = np.asarray([[int(a) - 1, int(b) - 1] for a, b in
                               (member["ends"] for member in members)], dtype=np.int64)
    parent = target["parent_design_id"]
    config_hash = hashlib.sha256(raw_config).hexdigest()
    code_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    axes = {"source_convention": target["coordinate_system"], "target_convention": target["coordinate_system"],
            "to_si": identity, "from_si": identity, "translation_m": [0.0, 0.0, 0.0]}
    cards = []
    for index, name in enumerate(FAMILIES):
        parameters = surface_parameters(name, target["cards"][name], grid)
        parameters.update({"Lx_m": grid["Lx_m"], "Ly_m": grid["Ly_m"], "m": m, "n": n})
        node_grid, coords = card_coordinates(name, grid, parameters, upper, lower)
        node_ids = [row["id"] for row in node_grid]
        node_map = {node_id: node_id for node_id in node_ids}
        member_map = {member["id"]: member["id"] for member in members}
        xyz = coords.tolist()
        source_id = f"{target['template_version']}_{name}"
        geometry_id = geometry_identity(dict(zip(node_ids, xyz, strict=True)), members)
        cards.append({
            "name": name,
            "card_index": index,
            "node_grid": node_grid,
            "reference_case": reference_case(target["reference_case"], grid, upper, node_ids),
            "l0": {
                "version": VERSION,
                "source_id": source_id,
                "project_id": "p2_source_cards",
                "parent_design_id": parent,
                "template_version": target["template_version"],
                "generator_config_sha256": config_hash,
                "generator_code_sha256": code_hash,
                "variant": name,
                "purpose": target["purpose"],
                "coordinate_quantum_m": 0.0,
                "units": {"source_length": "m", "length_to_m": 1.0, "target_system": "SI"},
                "axes": deepcopy(axes),
                "node_map": {"source_to_si": node_map, "si_to_source": node_map.copy()},
                "member_map": {"source_to_si": member_map, "si_to_source": member_map.copy()},
            },
            "l1": {
                "version": VERSION,
                "source_id": source_id,
                "geometry_id": geometry_id,
                "group_id": parent,
                "canonical_fingerprint": canonical_fingerprint(Geometry(geometry_id, coords, edge_indices)),
                "node_ids": node_ids,
                "xyz_m": xyz,
                "members": [{"id": row["id"], "ends": list(row["ends"]), "role": row["role"]}
                            for row in members],
                "surface": {"family": name, "parameters": parameters},
            },
        })
    return cards
