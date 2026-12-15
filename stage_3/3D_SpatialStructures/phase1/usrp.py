"""Phase 1 USRP draft adapter, view separation and executable semantic checks."""
from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import replace

import numpy as np

from benchmarks import (AXES, BeamSection, Case, Element, LoadCase, Model, NodalLoad,
                        Restraint)

VERSION = "usrp-spatial-0.1-draft"
UNITS = {"translation": "m", "rotation": "rad"}


def vector(values):
    result = tuple(float(value) for value in values)
    if len(result) != 3 or not np.isfinite(result).all():
        raise ValueError("Expected three finite vector components")
    return result


def direction(values):
    result = vector(values)
    if not np.isclose(np.linalg.norm(result), 1.0, atol=1e-12, rtol=0):
        raise ValueError("Direction must be a unit vector")
    return result


def scale_units(model, length, force, mass):
    """Convert source length, force and mass units to SI using scale factors."""
    if not np.isfinite([length, force, mass]).all() or min(length, force, mass) <= 0:
        raise ValueError("Unit factors must be finite and positive")
    elements = []
    for element in model.elements:
        beam = element.beam
        if beam:
            beam = BeamSection(beam.iy * length**4, beam.iz * length**4, beam.torsion * length**4,
                               beam.shear_y * force, beam.shear_z * force)
        elements.append(replace(element, area=element.area * length**2,
                                young=element.young * force / length**2,
                                density=element.density * mass / length**3, beam=beam))
    load_cases = tuple(replace(load, actions=tuple(
        replace(action, force=tuple(value * force for value in action.force),
                moment=tuple(value * force * length for value in action.moment))
        for action in load.actions)) for load in model.loads)
    return replace(model, nodes={node: tuple(value * length for value in xyz)
                                 for node, xyz in model.nodes.items()},
                   elements=tuple(elements), loads=load_cases)


def direction_is_fixed(restraints, node, quantity, axis):
    constraints = [bound.axis for bound in restraints if bound.node == node and bound.quantity == quantity]
    if not constraints:
        return False
    basis, _ = np.linalg.qr(np.asarray(constraints).T)
    return bool(np.linalg.norm(axis - basis @ (basis.T @ axis)) < 1e-12)


def model_view(model):
    mapping = defaultdict(list)
    elements = []
    for element in model.elements:
        mapping[element.member_id].append(element.id)
        section = {"area_m2": element.area, "young_pa": element.young,
                   "density_kg_m3": element.density, "poisson": element.poisson}
        row = {"id": element.id, "member_id": element.member_id, "nodes": list(element.nodes),
               "kind": element.kind, "nominal": section}
        if element.beam:
            beam = element.beam
            section.update(iy_m4=beam.iy, iz_m4=beam.iz, torsion_m4=beam.torsion,
                           shear_y_n=beam.shear_y, shear_z_n=beam.shear_z)
            row["local_z_hint"] = list(element.orientation)
        elements.append(row)
    return {
        "model_id": model.id, "family": model.family, "coordinates": "cartesian_xyz", "unit_system": "SI",
        "nodes": [{"id": node, "xyz_m": list(xyz),
                   "active_quantities": list(UNITS) if node in model.beam_nodes else ["translation"]}
                  for node, xyz in model.nodes.items()],
        "members": [{"id": member, "element_ids": pieces, "role": model.member_roles.get(member, "unspecified")}
                    for member, pieces in mapping.items()],
        "elements": elements,
        "restraints": [{"node": bound.node, "kind": "homogeneous_linear",
                         "quantity": bound.quantity, "axis": list(bound.axis)} for bound in model.restraints],
        "load_cases": [{"id": load.id, "actions": [{"node": action.node,
                         "force_n": list(action.force), "moment_nm": list(action.moment)}
                       for action in load.actions]} for load in model.loads],
        "modal_request": {"count": model.n_modes, "prestress": False, "mass": "element_default_lumpm_off"},
    }


def input_view(record):
    """Return a detached solver/model input view, with no label or audit access."""
    return json.loads(json.dumps(record["input_view"], allow_nan=False))


def encode_case(case, results=None):
    observations = {"source": "simulation", "static": [], "modes": [],
                    "reference": {"relation": "paired" if case.healthy_reference else "none",
                                  "case_id": case.healthy_reference}}
    view = {"model": model_view(case.model), "observations": observations}
    record = {"schema_version": VERSION, "case_id": case.id, "input_view": view,
              "supervision_view": {"targets": [{"member_id": member, "parameter": "section_area_loss",
                                               "ratio": ratio}
                                              for member, ratio in sorted(case.area_losses.items())]},
              "audit_view": {"purpose": "phase1_benchmark", "archive_case_id": case.archive_id}}
    if results is not None:
        model = case.model
        nodes = list(model.nodes)
        beam_nodes = sorted(model.beam_nodes)
        for case_id, responses in results["static"].items():
            channels = []
            for quantity, ids, name in (("translation", nodes, "displacements"),
                                        ("rotation", beam_nodes, "rotations")):
                for node, values in zip(ids, responses.get(name, ())):
                    for axis, value in zip(AXES, values):
                        fixed = direction_is_fixed(model.restraints, node, quantity, axis)
                        channels.append({"node": node, "quantity": quantity, "axis": list(axis),
                                         "unit": UNITS[quantity], "value": float(value),
                                         "status": "constrained" if fixed else "observed"})
            observations["static"].append({"load_case_id": case_id, "channels": channels})
        for index, frequency in enumerate(results["frequencies"]):
            mode = {"id": index + 1, "frequency_hz": float(frequency),
                    "normalization": "mass_normalized",
                    "translations": [{"node": node, "value": list(map(float, values))}
                                     for node, values in zip(nodes, results["modes_u"][index])]}
            if beam_nodes:
                mode["rotations"] = [{"node": node, "value": list(map(float, values))}
                                     for node, values in zip(beam_nodes, results["modes_rot"][index])]
            observations["modes"].append(mode)
        record["audit_view"]["solver_messages"] = results["solver_messages"]
    return record


def unique(rows, key):
    out = {row[key]: row for row in rows}
    if len(out) != len(rows):
        raise ValueError(f"Duplicate {key}")
    return out


def decode_model(data):
    if (data["coordinates"], data["unit_system"]) != ("cartesian_xyz", "SI"):
        raise ValueError("Phase 1 solver expects Cartesian SI")
    nodes = {key: vector(row["xyz_m"]) for key, row in unique(data["nodes"], "id").items()}
    elements = []
    member_elements = defaultdict(list)
    beams = set()
    for eid, row in unique(data["elements"], "id").items():
        endpoints = tuple(row["nodes"])
        if (len(endpoints) != 2 or not all(node in nodes for node in endpoints)
                or np.linalg.norm(np.subtract(nodes[endpoints[0]], nodes[endpoints[1]])) <= 1e-12):
            raise ValueError(f"Invalid endpoints of element {eid}")
        values = row["nominal"]
        props = [values[key] for key in ("area_m2", "young_pa", "density_kg_m3", "poisson")]
        if not np.isfinite(props).all() or min(props[:3]) <= 0 or not -1 < props[3] < 0.5:
            raise ValueError(f"Invalid nominal properties of element {eid}")
        beam = axis = None
        if row["kind"] == "beam":
            section = [values[key] for key in ("iy_m4", "iz_m4", "torsion_m4", "shear_y_n", "shear_z_n")]
            if not np.isfinite(section).all() or min(section) <= 0:
                raise ValueError(f"Invalid beam section of element {eid}")
            beam, axis = BeamSection(*section), direction(row["local_z_hint"])
            delta = np.subtract(nodes[endpoints[1]], nodes[endpoints[0]])
            if np.linalg.norm(np.cross(delta / np.linalg.norm(delta), axis)) < 1e-10:
                raise ValueError(f"Invalid local frame of element {eid}")
            beams.update(endpoints)
        elif row["kind"] != "axial_bar":
            raise ValueError(f"Unregistered element type: {row['kind']}")
        elements.append(Element(eid, row["member_id"], endpoints, *props, beam, axis))
        member_elements[row["member_id"]].append(eid)
    members = unique(data["members"], "id")
    if {key: row["element_ids"] for key, row in members.items()} != dict(member_elements):
        raise ValueError("Physical member to FE mesh mapping does not agree with elements")
    if any(set(row["active_quantities"]) != (set(UNITS) if row["id"] in beams else {"translation"})
           for row in data["nodes"]):
        raise ValueError("Nodal capabilities do not match active element types")
    restraints = []
    frames = defaultdict(list)
    for row in data["restraints"]:
        node, quantity, axis = row["node"], row["quantity"], direction(row["axis"])
        if (row["kind"] != "homogeneous_linear" or node not in nodes or quantity not in UNITS
                or (quantity == "rotation" and node not in beams)):
            raise ValueError("Unsupported restraint")
        restraints.append(Restraint(node, axis, quantity))
        frames[node, quantity].append(axis)
    if any(np.linalg.matrix_rank(axes) != len(axes) for axes in frames.values()):
        raise ValueError("Dependent restraints")
    loads = []
    for key, row in unique(data["load_cases"], "id").items():
        actions = []
        for action in unique(row["actions"], "node").values():
            node = action["node"]
            force, moment = vector(action["force_n"]), vector(action["moment_nm"])
            if node not in nodes or (any(moment) and node not in beams):
                raise ValueError("Load acts on an invalid node or inactive rotational DOF")
            actions.append(NodalLoad(node, force, moment))
        loads.append(LoadCase(key, tuple(actions)))
    modal = data["modal_request"]
    dofs = 3 * (len(nodes) + len(beams)) - len(restraints)
    if (modal["prestress"] or modal["mass"] != "element_default_lumpm_off"
            or not isinstance(modal["count"], int) or not 0 < modal["count"] <= dofs):
        raise ValueError("Unsupported mass/modal settings")
    return Model(data["model_id"], data["family"], nodes, tuple(elements), tuple(restraints), tuple(loads),
                 modal["count"], {key: row["role"] for key, row in members.items()})


def decode_case(record):
    if record["schema_version"] != VERSION:
        raise ValueError("Unsupported schema version")
    view = input_view(record)
    model = decode_model(view["model"])
    targets = unique(record["supervision_view"]["targets"], "member_id")
    if any(target["parameter"] != "section_area_loss" for target in targets.values()):
        raise ValueError("Unsupported benchmark target")
    labels = {key: row["ratio"] for key, row in targets.items()}
    reference = view["observations"]["reference"]
    relation = "paired" if reference["case_id"] else "none"
    if reference["relation"] != relation or reference["case_id"] == record["case_id"]:
        raise ValueError("Invalid healthy reference")
    validate_observations(model, view["observations"])
    return Case(record["case_id"], model, labels, reference["case_id"],
                record["audit_view"].get("archive_case_id"))


def validate_observations(model, observations):
    if observations["source"] != "simulation":
        raise ValueError("Only simulated benchmark observations are enabled")
    loads = unique(observations["static"], "load_case_id")
    if loads and set(loads) != {load.id for load in model.loads}:
        raise ValueError("Static observations do not match load cases")
    for row in loads.values():
        channels = set()
        for channel in row["channels"]:
            quantity, node, axis = channel["quantity"], channel["node"], direction(channel["axis"])
            key = node, quantity, axis
            if (key in channels or node not in model.nodes or quantity not in UNITS
                    or (quantity == "rotation" and node not in model.beam_nodes)
                    or channel["unit"] != UNITS[quantity]):
                raise ValueError("Unsupported or duplicated observation channel")
            channels.add(key)
            status, value = channel["status"], channel["value"]
            fixed = direction_is_fixed(model.restraints, node, quantity, axis)
            if status == "missing" and value is None:
                continue
            if (status != ("constrained" if fixed else "observed") or value is None
                    or not np.isfinite(value) or (fixed and abs(value) > 1e-12)):
                raise ValueError("Channel status conflicts with its constraint or value")
    modes = observations["modes"]
    if modes and (len(modes) != model.n_modes or not loads):
        raise ValueError("Modal outputs are incomplete")
    previous_hz = 0.0
    for index, mode in enumerate(modes, 1):
        hz = mode["frequency_hz"]
        if (mode["id"] != index or not np.isfinite(hz) or hz <= 0 or hz < previous_hz
                or mode["normalization"] != "mass_normalized"):
            raise ValueError("Modes must be ordered, positive and mass normalized")
        previous_hz = hz
        for name, expected in (("translations", set(model.nodes)), ("rotations", model.beam_nodes)):
            rows = unique(mode.get(name, []), "node")
            if set(rows) != expected:
                raise ValueError("Modal vectors do not cover expected nodal quantities")
            for entry in rows.values():
                vector(entry["value"])


def verify_reference(record, healthy):
    reference = record["input_view"]["observations"]["reference"]
    if (reference["case_id"] != healthy["case_id"] or healthy["supervision_view"]["targets"]
            or record["input_view"]["model"] != healthy["input_view"]["model"]):
        raise ValueError("Paired observations must share nominal geometry, boundary and load cases")
