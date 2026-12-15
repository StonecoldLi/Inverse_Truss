"""Neutral SI record for linear static axial frames and their seven load cases."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
from math import fsum, isfinite
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if (HERE / "_deps").is_dir():
    sys.path.insert(0, str(HERE / "_deps"))

import numpy as np
from jsonschema import Draft202012Validator

VERSION = "p1-a3a-neutral-1"
DOFS = ("UX", "UY", "UZ")
BASIS = ("D", "Lr", "W+X", "W-X", "W+Y", "W-Y", "S_half")
MECHANISMS = ("axial_area_loss", "axial_modulus_loss")
G = 9.80665

integer_id = {"type": "integer", "minimum": 1}
number = {"type": "number"}
positive = {"type": "number", "exclusiveMinimum": 0}
xyz = {"type": "array", "minItems": 3, "maxItems": 3, "items": number}
dof3 = {"enum": list(DOFS)}
dof6 = {"enum": [*DOFS, "ROTX", "ROTY", "ROTZ"]}
fingerprint = {"type": "string", "pattern": "^[0-9a-f]{64}$"}


def struct(**properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


def sequence(items, minimum=0, maximum=None):
    result = {"type": "array", "items": items, "minItems": minimum}
    if maximum is not None:
        result["maxItems"] = maximum
    return result


SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    **struct(
        schema_version={"const": VERSION},
        case_id={"type": "string", "minLength": 1},
        units={"const": {"length": "m", "force": "N", "stress": "Pa", "mass": "kg", "temperature_difference": "K"}},
        mother_geometry_id=fingerprint,
        load_basis_id=fingerprint,
        split_role={"enum": ["unassigned", "train", "validation", "test"]},
        model=struct(
            family={"type": "string"},
            node_dofs={"const": list(DOFS)},
            nodes=sequence(struct(id=integer_id, xyz_m=xyz), 2),
            members=sequence(struct(id=integer_id, endpoints=sequence(integer_id, 2, 2),
                                    nominal_area=positive, nominal_modulus=positive,
                                    density=positive, poisson={"type": "number", "exclusiveMinimum": -1,
                                                               "exclusiveMaximum": 0.5}, role={"type": "string"}), 1),
            restraints=sequence(struct(node=integer_id, dof=dof3), 1),
        ),
        physics=struct(
            basis=sequence(struct(id={"enum": list(BASIS)}, includes_self_weight={"type": "boolean"},
                                  loads=sequence(struct(node=integer_id, dof=dof3, force_n=number), 1)), 7, 7),
            combinations=sequence(struct(id={"type": "string"}, coefficients=sequence(number, 7, 7)), 20, 20),
            self_weight_mode={"const": "explicit_nodal_in_D_only_no_solver_gravity"},
        ),
        state=struct(
            members=sequence(struct(member_id=integer_id, mechanism={"enum": list(MECHANISMS)},
                                    ratio={"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1})),
            damage_count={"type": "integer", "minimum": 0},
            damage_mechanism=sequence({"enum": list(MECHANISMS)}, 0, 2),
            state_space={"const": "member_axial_loss"},
        ),
        capability_profile=struct(damage_mechanism={"const": list(MECHANISMS)},
                                  quality_level={"const": "probe_only"}),
        provenance={"type": "object"},
    ),
}
# Reserved slots have documented SI shapes but are rejected by the axial solver when populated.
SCHEMA["properties"]["extensions"] = {
    "type": "object", "additionalProperties": False, "properties": {
        "beam188": sequence(struct(member_id=integer_id, node_dofs={"const": dof6["enum"]},
                                   iy_m4=positive, iz_m4=positive, j_m4=positive, local_z_hint=xyz)),
        "elastic_supports": sequence(struct(node=integer_id, dof=dof6, stiffness=positive,
                                            unit={"enum": ["N/m", "N*m/rad"]})),
        "uniform_temperature": struct(delta_t_k=number, alpha_per_k=number, reference_temperature_k=number),
    },
}
VALIDATOR = Draft202012Validator(SCHEMA)


def json_payload(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"


def fingerprint_of(value):
    packed = json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return sha256(packed).hexdigest()


def geometry_id(model):
    # Ignore ordering, edge direction, material, supports, labels and program IDs.
    nodes = sorted(model["nodes"], key=lambda node: tuple(node["xyz_m"]))
    indices = {row["id"]: i for i, row in enumerate(nodes)}
    coords = [[float(x) + 0.0 for x in node["xyz_m"]] for node in nodes]
    edges = sorted(sorted(indices[node] for node in member["endpoints"]) for member in model["members"])
    return fingerprint_of([coords, edges])


def load_id(basis):
    return fingerprint_of([
        [case["id"], [[row["node"], row["dof"], float(row["force_n"])] for row in case["loads"]]]
        for case in basis
    ])


def aggregate_loads(contributions):
    """Canonical loads, with all contributions at a shared node and DOF summed."""
    terms = defaultdict(list)
    for node, dof, value in contributions:
        if dof not in DOFS or not isfinite(value):
            raise ValueError("Invalid translation or load value")
        terms[node, dof].append(float(value))
    values = [(node, dof, fsum(terms[node, dof])) for node, dof in sorted(terms)]
    return [{"node": node, "dof": dof, "force_n": value} for node, dof, value in values if value]


def raw_terms(case, coefficient=1.0):
    return [(row["node"], row["dof"], coefficient * row["force_n"]) for row in case["loads"]]


def state_from(rows):
    rows = sorted(rows, key=lambda row: row["member_id"])
    return {"members": rows, "damage_count": len(rows),
            "damage_mechanism": sorted({row["mechanism"] for row in rows}), "state_space": "member_axial_loss"}


def combinations():
    # ASCE/SEI 7-22 Sec. 2.4.1 (16 wind rows + 3 gravity rows) and Sec. 2.3.1 (1a).
    rows = [(1., 0., 0.), (1., 1., 0.), (1., 0., .7), (1.4, 0., 0.)]
    vectors = [[d, lr, 0., 0., 0., 0., snow] for d, lr, snow in rows]
    for column in range(2, 6):
        for dead, live, wind, snow in ((1., 0., .6, 0.), (1., .75, .45, 0.),
                                       (1., 0., .45, .525), (.6, 0., .6, 0.)):
            values = [dead, live, 0., 0., 0., 0., snow]
            values[column] = wind
            vectors.append(values)
    return [{"id": f"C{i:02d}", "coefficients": values} for i, values in enumerate(vectors, 1)]


def validate(record):
    json_payload(record)  # Reject non-finite values even in provenance.
    VALIDATOR.validate(record)
    model, state, physics = (record[key] for key in ("model", "state", "physics"))
    nodes = {row["id"]: row["xyz_m"] for row in model["nodes"]}
    members = {row["id"] for row in model["members"]}
    supports = {(row["node"], row["dof"]) for row in model["restraints"]}
    if len(nodes) != len(model["nodes"]) or len(members) != len(model["members"]):
        raise ValueError("Duplicate node or member ID")
    if len({tuple(xyz) for xyz in nodes.values()}) != len(nodes):
        raise ValueError("Coincident node positions are unsupported by this probe")
    for row in model["members"]:
        a, b = row["endpoints"]
        if a == b or a not in nodes or b not in nodes:
            raise ValueError("Invalid member endpoints")
    if len(supports) != len(model["restraints"]) or not all(node in nodes for node, _ in supports):
        raise ValueError("Invalid or repeated restraint")
    if state != state_from(state["members"]) or len({row["member_id"] for row in state["members"]}) != state["damage_count"]:
        raise ValueError("Inconsistent member damage state")
    if not all(row["member_id"] in members for row in state["members"]):
        raise ValueError("Damage label refers to an unknown member")
    basis = physics["basis"]
    if tuple(case["id"] for case in basis) != BASIS or [case["includes_self_weight"] for case in basis] != [True] + [False] * 6:
        raise ValueError("Use the canonical seven loads, with self-weight in D only")
    for case in basis:
        contributions = raw_terms(case)
        if not all(node in nodes for node, _, _ in contributions) or case["loads"] != aggregate_loads(contributions):
            raise ValueError("Load rows must refer to existing nodes and be pre-summed by node and DOF")
    combo_rows = physics["combinations"]
    if len({row["id"] for row in combo_rows}) != len(combo_rows):
        raise ValueError("Duplicate combination ID")
    if (record["mother_geometry_id"] != geometry_id(model) or record["load_basis_id"] != load_id(basis)):
        raise ValueError("Input grouping fingerprint changed")


def reject_split_leakage(records):
    """Block assignment of a mother or a load-basis fingerprint across partitions."""
    assignments = {}
    for record in records:
        role = record["split_role"]
        if role == "unassigned":
            continue
        for key in ("mother_geometry_id", "load_basis_id"):
            group = (key, record[key])
            previous = assignments.setdefault(group, role)
            if previous != role:
                raise ValueError(f"{key} crosses data splits: {previous} and {role}")
