"""Versioned software-neutral P2.0 records and contract checks."""

from __future__ import annotations

from copy import deepcopy
from functools import partial
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np


VERSION = "unified-spatial-v1"
LEVELS = ("legacy_geometry_regression", "geometry_only", "solvable_model", "verified_response")
ROLES = {"upper_chord", "lower_chord", "web"}
MECHANISMS = {"axial_area_loss", "axial_modulus_loss"}
WEIGHT_MODES = {"fixed_load", "coupled_self_weight"}
CASE_TYPES = {"basis", "direct_combo", "reconstructed_combo", "ood_direct", "probe"}
SOURCE_TYPES = {
    "basis": {"direct"},
    "direct_combo": {"direct"},
    "reconstructed_combo": {"superposition"},
    "ood_direct": {"direct"},
    "probe": {"direct", "superposition"},
}
UNIT_SCALES = {
    "length": ("m", {"m": 1.0, "mm": 1e-3, "cm": 1e-2}),
    "force": ("N", {"N": 1.0, "kN": 1e3}),
    "stress": ("Pa", {"Pa": 1.0, "MPa": 1e6, "GPa": 1e9, "kN/m²": 1e3, "kN/m^2": 1e3}),
    "mass": ("kg", {"kg": 1.0, "g": 1e-3, "t": 1e3}),
}
AXIS_CONVENTIONS = {
    "right_handed_z_up": (1, 1),
    "left_handed_z_up": (-1, 1),
    "right_handed_z_down": (1, -1),
    "left_handed_z_down": (-1, -1),
}
MODEL_SCALARS = {
    "E_Pa", "nu", "density_kg_m3", "outer_diameter_m", "wall_m", "area_m2", "member_mass_kg",
    "ball_mass_kg", "other_mass_kg", "gravity_m_s2",
}


class ContractError(ValueError):
    def __init__(self, code, detail=""):
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


def require(condition, code, detail=""):
    if not condition:
        raise ContractError(code, detail)


def require_fields(value, fields, code):
    require(isinstance(value, dict), code, "expected object")
    missing = set(fields) - value.keys()
    require(not missing, code, ",".join(sorted(missing)))


def canonical_json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-fA-F]{64}", value) is not None


def numeric_array(value, code, shape=None):
    try:
        native = np.asarray(value)
        require(native.dtype.kind in "fiu", code, "expected numeric data")
        array = native.astype(np.float64, copy=False)
    except ContractError:
        raise
    except (ValueError, TypeError, OverflowError) as exc:
        raise ContractError(code, str(exc)) from exc
    require(np.isfinite(array).all(), code, "nonfinite")
    if shape is not None:
        require(array.shape == shape, code, f"expected {shape}, got {array.shape}")
    return array


def stable_ids(values, code):
    require(all(isinstance(value, str) and value for value in values), code, "nonempty string IDs required")
    require(len(set(values)) == len(values), code, "duplicate ID")


def force_fingerprint(node_order, force):
    """Hash XYZ in the stated canonical node order, with normalized positive zeros."""
    stable_ids(node_order, "bad_node_order")
    values = numeric_array(force, "invalid_force", (len(node_order), 3)).astype("<f8", copy=True)
    values[values == 0] = 0.0
    return {
        "node_order_sha256": digest(node_order),
        "force_sha256": hashlib.sha256(values.tobytes(order="C")).hexdigest(),
    }


def state_fingerprint(config_id, damage, self_weight_mode):
    physical_damage = [
        {"member_id": row["member_id"], "mechanism": row["mechanism"], "d": float(row["d"])}
        for row in damage
    ]
    return digest([config_id, physical_damage, self_weight_mode])


def positive_zero(value):
    values = np.asarray(value, dtype=np.float64).copy()
    values[values == 0] = 0.0
    return values.tolist()


def geometry_identity(xyz_by_id, members):
    """Exact solver-coordinate identity, different from the fast grouping fingerprint."""
    return digest({
        "xyz_m": {key: positive_zero(value) for key, value in xyz_by_id.items()},
        "members": sorted((member["id"], *sorted(member["ends"]), member["role"]) for member in members),
    })


def mech_config_identity(model):
    """Content identity of the nominal configuration; states only refer to it."""
    nominal = {name: positive_zero(model[name]) for name in MODEL_SCALARS}
    nominal.update(geometry_id=model["geometry_id"], member_ids=model["member_ids"],
                   node_ids=model["node_ids"], modal_mass_model=model["modal_mass_model"],
                   supports=sorted((row["node_id"], row["axis"], 0.0 if row["value_m"] == 0
                                    else float(row["value_m"])) for row in model["supports"]))
    return digest(nominal)


def check_inverse(mapping, ids, kind):
    require_fields(mapping, ("source_to_si", "si_to_source"), "missing_inverse_map")
    forward = mapping["source_to_si"]
    inverse = mapping["si_to_source"]
    require(isinstance(forward, dict) and isinstance(inverse, dict), "missing_inverse_map", kind)
    require(set(inverse) == set(ids) and len(forward) == len(ids), "missing_inverse_map", kind)
    require(all(forward.get(source) == normalized for normalized, source in inverse.items()),
            "missing_inverse_map", kind)


def _check_independent_source(source, geometry, truth, transform, inverse, translation):
    if "source_convention" in truth:
        require(truth["source_convention"].replace("-", "_") ==
                source["axes"]["source_convention"].replace("-", "_"), "axis_convention", "independent source axes")
    if "coordinate_quantum_m" in truth:
        require(truth["coordinate_quantum_m"] == source["coordinate_quantum_m"], "source_precision")
    if "source_xyz_by_id" in truth:
        raw = {str(key): xyz for key, xyz in truth["source_xyz_by_id"].items()}
        mapping = source["node_map"]["si_to_source"]
        require(set(raw) == set(mapping.values()), "source_node_mismatch", "source row keys")
        original = np.asarray([raw[mapping[key]] for key in geometry["node_ids"]], dtype=np.float64)
        coords = np.asarray(geometry["xyz_m"], dtype=np.float64)
        scale = source["units"]["length_to_m"]
        mapped = original * scale @ transform.T + translation
        reverted_m = (coords - translation) @ inverse.T
        error = max(float(np.max(np.abs(mapped - coords))), float(np.max(np.abs(reverted_m - original * scale))))
        require(error <= 1e-14, "source_node_mismatch", f"inverse coordinate error {error:.17g} m")
    if "source_members" in truth:
        node_map, member_map = (source[key]["si_to_source"] for key in ("node_map", "member_map"))
        actual = {member_map[row["id"]]: (frozenset(node_map[node] for node in row["ends"]), row["role"])
                  for row in geometry["members"]}
        expected = {str(row["id"]): (frozenset(map(str, row["ends"])), row["role"])
                    for row in truth["source_members"]}
        require(actual == expected, "source_member_mismatch", "inverse member ID, endpoints or role")


def _check_origin(source, geometry, legacy, truth, physical_units_required):
    require_fields(source, ("version", "source_id", "project_id", "parent_design_id", "template_version",
                            "variant", "purpose", "coordinate_quantum_m", "units", "axes",
                            "node_map", "member_map"), "l0_fields")
    require(isinstance(source["source_id"], str) and source["source_id"], "l0_fields", "source_id")
    if source.get("source_path"):
        require(is_sha256(source.get("source_sha256")), "source_hash")
    else:
        require(is_sha256(source.get("generator_config_sha256")) and
                is_sha256(source.get("generator_code_sha256")), "source_hash")
    quantum = source["coordinate_quantum_m"]
    if quantum is not None:
        require(float(numeric_array(quantum, "source_precision", ())) >= 0, "source_precision")
    units = source["units"]
    require_fields(units, ("source_length", "length_to_m", "target_system"), "unit_masquerade")
    require(units["target_system"] == "SI", "unit_masquerade")
    for quantity, (si_unit, scales) in UNIT_SCALES.items():
        original = units.get(f"source_{quantity}")
        multiplier = units.get(f"{quantity}_to_{si_unit}")
        if original is None and multiplier is None and quantity != "length" and not physical_units_required:
            continue
        require(isinstance(original, str) and original in scales and
                type(multiplier) in (int, float) and multiplier == scales[original], "unit_masquerade", quantity)
    axes = source["axes"]
    require_fields(axes, ("source_convention", "target_convention", "to_si", "from_si",
                          "translation_m"), "axis_convention")
    transform = numeric_array(axes["to_si"], "axis_convention", (3, 3))
    inverse = numeric_array(axes["from_si"], "axis_convention", (3, 3))
    translation = numeric_array(axes["translation_m"], "axis_convention", (3,))
    require(isinstance(axes["source_convention"], str), "axis_convention", "source convention")
    convention = axes["source_convention"].replace("-", "_")
    require(convention in AXIS_CONVENTIONS, "axis_convention", convention)
    handedness, vertical = AXIS_CONVENTIONS[convention]
    require(axes["target_convention"] == "right_handed_z_up"
            and np.allclose(transform.T @ transform, np.eye(3), atol=1e-14, rtol=0)
            and np.allclose(transform @ inverse, np.eye(3), atol=1e-14, rtol=0)
            and np.isclose(np.linalg.det(transform), handedness, atol=1e-14, rtol=0)
            and np.allclose(transform[:, 2], [0, 0, vertical], atol=1e-14, rtol=0), "axis_convention")
    check_inverse(source["node_map"], geometry["node_ids"], "node")
    check_inverse(source["member_map"], [row["id"] for row in geometry["members"]], "member")
    if legacy:
        require(source["purpose"] == "legacy_geometry_regression", "legacy_training_forbidden")
        unknown = source.get("unknown_reason")
        if geometry.get("surface") is None or quantum is None:
            require(isinstance(unknown, (dict, str)) and bool(unknown), "missing_unknown_reason")
    else:
        require(source["purpose"] != "legacy_geometry_regression", "legacy_training_forbidden")
        require(source["purpose"] and source["parent_design_id"] and source["template_version"]
                and source["variant"] and quantum is not None, "incomplete_origin")
    for kind, field in (("node", "source_xyz_by_id"), ("member", "source_members")):
        mapping = source[f"{kind}_map"]["si_to_source"]
        if any(key != original for key, original in mapping.items()):
            require(truth is not None and field in truth, "source_mapping_unverified", kind)
    if truth is not None:
        for quantity in UNIT_SCALES:
            key = f"source_{quantity}"
            if key in truth:
                require(truth[key] == units.get(key), "unit_masquerade", f"independent source {quantity}")
        if "span_m" in truth:
            span = np.ptp(numeric_array(geometry["xyz_m"], "geometry_xyz"), axis=0)
            require(np.allclose(span, truth["span_m"], rtol=1e-12, atol=1e-14),
                    "unit_masquerade", f"span {span.tolist()}")
        if "members" in truth:
            links = {row["id"]: frozenset(row["ends"]) for row in geometry["members"]}
            expected = {row["id"]: frozenset(row["ends"]) for row in truth["members"]}
            require(links == expected, "topology_changed", "independent reference edges")
        _check_independent_source(source, geometry, truth, transform, inverse, translation)


def _check_geometry(geometry, legacy):
    require_fields(geometry, ("version", "source_id", "geometry_id", "canonical_fingerprint",
                              "group_id", "node_ids", "xyz_m", "members", "surface"), "l1_fields")
    require(all(isinstance(geometry[key], str) and geometry[key] for key in
                ("source_id", "geometry_id", "canonical_fingerprint", "group_id")), "l1_fields")
    ids = geometry["node_ids"]
    stable_ids(ids, "invalid_node_ids")
    require(bool(ids), "invalid_node_ids")
    xyz = numeric_array(geometry["xyz_m"], "geometry_xyz", (len(ids), 3))
    require(bool(geometry["members"]), "invalid_members")
    indices = {key: row for row, key in enumerate(ids)}
    links = set()
    for member in geometry["members"]:
        require_fields(member, ("id", "ends", "role"), "invalid_members")
        require(len(member["ends"]) == 2 and all(key in indices for key in member["ends"]),
                "bad_member_endpoints", member["id"])
        link = frozenset(member["ends"])
        require(len(link) == 2 and link not in links, "bad_member_endpoints", member["id"])
        links.add(link)
        a, b = (indices[key] for key in member["ends"])
        length = float(np.linalg.norm(xyz[a] - xyz[b]))
        require(math.isfinite(length) and length > 0, "zero_member_length", member["id"])
        if not legacy:
            require(member["role"] in ROLES, "invalid_member_role", member["id"])
    stable_ids([row["id"] for row in geometry["members"]], "invalid_member_ids")
    if not legacy:
        surface = geometry["surface"]
        require_fields(surface, ("family", "parameters"), "incomplete_surface")
        require(surface["family"] in {"F1", "C1", "C2"} and bool(surface["parameters"]),
                "incomplete_surface")


def _check_mechanics(model, geometry):
    require_fields(model, ("version", "geometry_id", "mech_config_id", "member_ids", "node_ids", "E_Pa", "nu",
                           "density_kg_m3", "outer_diameter_m", "wall_m", "area_m2", "supports",
                           "member_mass_kg", "ball_mass_kg", "other_mass_kg", "gravity_m_s2",
                           "modal_mass_model", "states"), "l2_fields")
    require(model["geometry_id"] == geometry["geometry_id"], "orphan_configuration")
    require(isinstance(model["mech_config_id"], str) and model["mech_config_id"], "l2_fields")
    member_ids = [row["id"] for row in geometry["members"]]
    require(model["member_ids"] == member_ids and model["node_ids"] == geometry["node_ids"],
            "l2_index_mismatch")
    n_m = len(member_ids)
    n_n = len(geometry["node_ids"])
    for name in ("E_Pa", "density_kg_m3", "outer_diameter_m", "wall_m", "area_m2", "member_mass_kg"):
        require((numeric_array(model[name], "invalid_mechanics", (n_m,)) > 0).all(),
                "invalid_mechanics", name)
    nu = numeric_array(model["nu"], "invalid_mechanics", (n_m,))
    require(((nu > -1) & (nu < 0.5)).all(), "invalid_mechanics", "nu")
    diam = numeric_array(model["outer_diameter_m"], "invalid_mechanics")
    wall = numeric_array(model["wall_m"], "invalid_mechanics")
    area = numeric_array(model["area_m2"], "invalid_mechanics")
    require((diam > 2 * wall).all() and np.allclose(area, np.pi * wall * (diam - wall), atol=0, rtol=1e-12),
            "section_inconsistent")
    coords = dict(zip(geometry["node_ids"], np.asarray(geometry["xyz_m"], dtype=float)))
    lengths = np.asarray([np.linalg.norm(coords[row["ends"][0]] - coords[row["ends"][1]])
                          for row in geometry["members"]])
    require(np.allclose(np.asarray(model["member_mass_kg"]),
                        np.asarray(model["density_kg_m3"]) * area * lengths, atol=0, rtol=1e-12),
            "member_mass_inconsistent")
    for name in ("ball_mass_kg", "other_mass_kg"):
        require((numeric_array(model[name], "invalid_mechanics", (n_n,)) >= 0).all(),
                "invalid_mechanics", name)
    gravity = numeric_array(model["gravity_m_s2"], "invalid_mechanics", (3,))
    require(gravity[0] == gravity[1] == 0 and gravity[2] <= 0, "invalid_mechanics", "gravity")
    require(isinstance(model["modal_mass_model"], str) and model["modal_mass_model"], "missing_mass_model")
    constraints = set()
    for row in model["supports"]:
        require_fields(row, ("node_id", "axis", "value_m"), "invalid_support")
        key = row["node_id"], row["axis"]
        require(key[0] in geometry["node_ids"] and key[1] in {"X", "Y", "Z"} and key not in constraints
                and row["value_m"] == 0, "invalid_support", str(key))
        constraints.add(key)
    require(model["mech_config_id"] == mech_config_identity(model), "mech_config_identity_mismatch")
    require(bool(model["states"]), "missing_states")
    state_ids = {}
    for state in model["states"]:
        require_fields(state, ("state_id", "damage", "self_weight_mode"), "state_fields")
        damage = state["damage"]
        require(isinstance(damage, list), "damage_table")
        seen = set()
        for row in damage:
            require_fields(row, ("member_id", "mechanism"), "damage_fields")
            require("d" in row, "damage_missing_amplitude")
            require(row["member_id"] in member_ids, "unknown_damage_member", row["member_id"])
            require(row["member_id"] not in seen, "repeated_damage_member", row["member_id"])
            seen.add(row["member_id"])
            require(row["mechanism"] in MECHANISMS and
                    0 < float(numeric_array(row["d"], "invalid_damage", ())) < 1, "invalid_damage")
        require(len(damage) <= 1, "multi_member_damage")
        mode = state["self_weight_mode"]
        require(mode in WEIGHT_MODES, "unknown_self_weight_mode")
        require(state["state_id"] == state_fingerprint(model["mech_config_id"], damage, mode),
                "state_fingerprint_mismatch")
        require(state["state_id"] not in state_ids, "duplicate_state")
        state_ids[state["state_id"]] = state
    return state_ids, constraints


def _check_loads(load, geometry, model, state_ids, constraints, truth):
    from .schema_forces import check_loads

    return check_loads(load, geometry, model, state_ids, constraints, truth)


FEATURE_CHANNELS = {
    "xyz_m", "connectivity", "member_role", "supports", "E_Pa", "nu", "density_kg_m3",
    "outer_diameter_m", "wall_m", "area_m2", "nominal_material", "nominal_section",
    "continuous_damage", "actual_force_N",
}


def _check_feature(feature):
    require(isinstance(feature, dict) and set(feature) == {"channels"} and isinstance(feature["channels"], list),
            "feature_domain_leakage")
    channels = feature["channels"]
    require(all(isinstance(name, str) and name in FEATURE_CHANNELS for name in channels) and
            len(channels) == len(set(channels)), "feature_domain_leakage")


def _check_response_evidence(row, key, truth):
    source = row["raw_output_ref"]
    checks = row.get("validation_ref")
    external = (truth or {}).get("response_evidence", {}).get(key)
    refs = {}
    for label, ref in (("raw_output", source), ("validation", checks)):
        require_fields(ref, ("path", "sha256"), "response_evidence_binding")
        path = ref["path"]
        require(isinstance(path, str) and bool(path) and not (path.startswith(("/", "\\")) or ":" in path
                or ".." in path.replace("\\", "/").split("/")) and is_sha256(ref["sha256"]), "response_evidence_binding")
        refs[label] = ref
    relative_residuals = row["validation"]
    require(all(isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0
                for value in relative_residuals.values()), "response_evidence_binding")
    expected = {**refs, "passed": True, "record_sha256": digest(row)}
    require(isinstance(external, dict) and external == expected, "response_evidence_binding")


def _check_outputs(output, geometry, model, state_id, case_ids, constraints, truth, fixture):
    require_fields(output, ("version", "load_set_id", "feature", "labels", "audit"), "l4_fields")
    require(isinstance(output["audit"], dict) and isinstance(output["labels"], list), "response_domains")
    _check_feature(output["feature"])
    marked_fixture = output["audit"].get("fixture_only") is True
    require(marked_fixture == fixture, "response_not_verified", "fixture context")
    require(bool(output["labels"]), "no_response")
    require(output["audit"].get("N_convention") == "tension_positive"
            and output["audit"].get("R_convention") == "support_on_structure", "response_sign_convention")
    keys = set()
    referenced_clusters = set()
    cluster_index = {}
    for cluster in output.get("mode_clusters", []):
        require_fields(cluster, ("cluster_id", "solver_id", "mode_indices"), "modal_cluster")
        cid = cluster["solver_id"], cluster["cluster_id"]
        modes = cluster["mode_indices"]
        require(all(cid) and cid not in cluster_index and bool(modes) and
                all(type(index) is int and index > 0 for index in modes) and modes == sorted(set(modes)),
                "modal_cluster")
        cluster_index[cid] = set(modes)
    response_units = {"u": "m", "N": "N", "R": "N"}
    node_order = geometry["node_ids"]
    member_order = model["member_ids"]
    xyz = [(node_id, axis) for node_id in node_order for axis in "XYZ"]
    orders = {
        "u": [list(key) for key in xyz if key not in constraints],
        "N": member_order,
        "R": [list(key) for key in xyz if key in constraints],
    }
    for row in output["labels"]:
        require_fields(row, ("geometry_id", "mech_config_id", "state_id", "case_type", "solver_id",
                             "raw_output_ref", "validation", "status", "channels"), "response_fields")
        prefix = (row["geometry_id"], row["mech_config_id"], row["state_id"])
        require(prefix == (geometry["geometry_id"], model["mech_config_id"], state_id),
                "orphan_response")
        require(row["raw_output_ref"] and row["solver_id"] and row["status"] and row["validation"],
                "response_fields")
        require(row["status"] == ("fixture" if fixture else "verified"), "response_not_verified", row["status"])
        for value in row["validation"].values():
            numeric_array(value, "response_validation")
        case_type = row["case_type"]
        modal = case_type == "modal"
        if modal:
            require_fields(row, ("mass_model", "mode_index", "cluster_id"), "modal_fields")
            require(row["mass_model"] == model["modal_mass_model"]
                    and type(row["mode_index"]) is int and row["mode_index"] > 0
                    and bool(row["cluster_id"]), "modal_fields")
            cid = row["solver_id"], row["cluster_id"]
            require(row["mode_index"] in cluster_index.get(cid, set()), "modal_cluster")
            referenced_clusters.add((*cid, row["mode_index"]))
            key = (*prefix, case_type, row["mass_model"], row["solver_id"], row["mode_index"])
        else:
            require_fields(row, ("case_id", "solve_source"), "response_fields")
            require(case_type in CASE_TYPES and row["case_id"] in case_ids[case_type], "orphan_response")
            require(row["solve_source"] in SOURCE_TYPES[case_type], "response_source")
            bindings = case_ids[case_type][row["case_id"]]
            require(all(row.get(field) == fingerprint for field, fingerprint in bindings.items()),
                    "response_evidence_binding", row["case_id"])
            key = (*prefix, case_type, row["case_id"], row["solver_id"], row["solve_source"])
        require(key not in keys, "duplicate_response_key", str(key))
        keys.add(key)
        expected_channels = {"frequency", "mode_shape"} if modal else set(response_units)
        names = [channel["name"] for channel in row["channels"]]
        require(len(names) == len(set(names)), "duplicate_response_channel")
        require(set(names) == expected_channels, "missing_response_channel")
        for channel in row["channels"]:
            require_fields(channel, ("name", "units", "index", "values"), "response_channel_fields")
            name = channel["name"]
            if modal:
                unit, order = ("Hz", [row["mode_index"]]) if name == "frequency" else ("kg^-0.5", orders["u"])
            else:
                unit, order = response_units[name], orders[name]
            require(channel["units"] == unit, "response_unit")
            require(channel["index"] == order, "response_index")
            numeric_array(channel["values"], "response_nonfinite", (len(order),))
        if not fixture:
            _check_response_evidence(row, key, truth)
    require(referenced_clusters == {(*cid, index) for cid, indices in cluster_index.items() for index in indices},
            "modal_cluster")
    return keys


def validate_split(group_assignments, require_unique=False):
    groups = {}
    for row in group_assignments:
        require_fields(row, ("group_id", "use"), "split_fields")
        require(bool(row["group_id"]) and bool(row["use"]), "split_fields")
        if row["group_id"] in groups:
            require(groups[row["group_id"]] == row["use"], "forced_cross_group", row["group_id"])
            require(not require_unique, "same_use_repeated_group", row["group_id"])
        groups[row["group_id"]] = row["use"]
    return len(groups)


def validate_record(record, level, independent=None, *, fixture=False):
    """Validate one state's L3/L4 against its shared nominal L2. Fixtures yield no label eligibility."""
    require(level in LEVELS, "unknown_validation_level", level)
    legacy = level == "legacy_geometry_regression"
    layers = ("l0", "l1") if level in LEVELS[:2] else (("l0", "l1", "l2", "l3", "l4")
                                                       if level == "verified_response" else ("l0", "l1", "l2", "l3"))
    require_fields(record, layers, "missing_layer")
    require(all(isinstance(record[layer], dict) and record[layer].get("version") == VERSION for layer in layers),
            "schema_version")
    require(not legacy or not any(layer in record for layer in ("l2", "l3", "l4")), "legacy_training_forbidden")
    source, geometry = record["l0"], record["l1"]
    _check_geometry(geometry, legacy)
    _check_origin(source, geometry, legacy, independent, level not in LEVELS[:2])
    require(geometry["source_id"] == source["source_id"], "orphan_geometry")
    require(geometry["geometry_id"] != geometry["canonical_fingerprint"] and
            geometry["geometry_id"] == geometry_identity(dict(zip(geometry["node_ids"], geometry["xyz_m"], strict=True)),
                                                         geometry["members"]), "geometry_identity_mismatch")
    result = {"level": level, "layers": len(layers), "nodes": len(geometry["node_ids"]),
              "members": len(geometry["members"])}
    if level not in LEVELS[:2]:
        model, load = record["l2"], record["l3"]
        states, constraints = _check_mechanics(model, geometry)
        cases = _check_loads(load, geometry, model, states, constraints, independent)
        result.update(states=len(states), bases=load["basis_count"], combos=load["combo_count"],
                      rank_full=load["rank_full"], rank_free=load["rank_free"])
        if level == "verified_response":
            output = record["l4"]
            require(output.get("load_set_id") == load["load_set_id"], "orphan_response")
            keys = _check_outputs(output, geometry, model, load["state_id"], cases, constraints, independent, fixture)
            result["response_keys"] = sorted(keys)
            result["response_eligible"] = not fixture
    return result


def roundtrip(record):
    rebuilt = json.loads(canonical_json(record))
    first = record["l1"]
    second = rebuilt["l1"]
    require(first["node_ids"] == second["node_ids"] and first["members"] == second["members"]
            and all(record["l0"][key] == rebuilt["l0"][key] for key in ("node_map", "member_map")),
            "roundtrip_index")
    diff = float(np.max(np.abs(np.asarray(first["xyz_m"]) - np.asarray(second["xyz_m"]))))
    require(diff <= 1e-14, "roundtrip_coordinates", str(diff))
    return {"max_abs_coordinate_diff_m": diff, "indices_and_edges_exact": True, "record_sha256": digest(rebuilt)}


def _id_map(ids):
    return {"source_to_si": {key: key for key in ids}, "si_to_source": {key: key for key in ids}}


def legacy_record(*, source_id, source_path, source_sha256, project_id, parent_design_id,
                  source_length, coordinate_quantum_m, source_convention, to_si, node_ids, member_ids,
                  xyz_m, edges, member_roles, group_id, canonical_fingerprint, unknown_reason):
    """Wrap a historical geometry probe without promoting it to a model."""
    nodes = list(map(str, node_ids))
    rods = list(map(str, member_ids))
    coords = np.asarray(xyz_m, dtype=float).tolist()
    matrix = np.asarray(to_si, dtype=float)
    if matrix.shape == (3,):
        matrix = np.diag(matrix)
    members = [{"id": rod, "ends": [nodes[a], nodes[b]], "role": role}
               for rod, (a, b), role in zip(rods, edges, member_roles, strict=True)]
    return {
        "l0": {
            "version": VERSION, "source_id": source_id, "source_path": str(source_path),
            "source_sha256": source_sha256, "project_id": project_id, "parent_design_id": parent_design_id,
            "template_version": None, "variant": None, "purpose": "legacy_geometry_regression",
            "coordinate_quantum_m": coordinate_quantum_m, "unknown_reason": unknown_reason,
            "units": {"source_length": source_length, "target_system": "SI",
                      "length_to_m": {"m": 1.0, "mm": 0.001, "cm": 0.01}.get(source_length)},
            "axes": {"source_convention": source_convention, "target_convention": "right_handed_z_up",
                     "to_si": matrix.tolist(), "from_si": matrix.T.tolist(), "translation_m": [0, 0, 0]},
            "node_map": _id_map(nodes), "member_map": _id_map(rods),
        },
        "l1": {
            "version": VERSION, "source_id": source_id,
            "geometry_id": geometry_identity(dict(zip(nodes, coords)), members),
            "group_id": group_id, "canonical_fingerprint": canonical_fingerprint,
            "node_ids": nodes, "xyz_m": coords, "members": members, "surface": None,
        },
    }


def _refresh_loads(record):
    from .schema_forces import FORCE_KEYS, load_set_identity

    model, load, output = (record[key] for key in ("l2", "l3", "l4"))
    order = load["node_order"]
    cases = {}
    for row in load["bases"]:
        row["actual_force_N"] = np.sum([part["force_N"] for part in row["components"]], axis=0).tolist()
        row.update(force_fingerprint(order, row["actual_force_N"]))
        cases[("basis", row["id"])] = row
    matrix = np.column_stack([np.asarray(row["actual_force_N"]).reshape(-1) for row in load["bases"]])
    constraints = {(row["node_id"], row["axis"]) for row in model["supports"]}
    free = [(node, axis) not in constraints for node in order for axis in "XYZ"]
    for name, rows in (("full", matrix), ("free", matrix[free])):
        spectrum = np.linalg.svd(rows, compute_uv=False)
        load[f"spectrum_{name}"] = spectrum.tolist()
        load[f"rank_{name}"] = int(np.linalg.matrix_rank(rows))
    for row in load["combos"]:
        forces = (matrix @ row["coefficients"]).reshape(len(order), 3)
        row.update(force_fingerprint(order, forces))
        cases[("direct_combo", row["id"])] = cases[("reconstructed_combo", row["id"])] = row
    for case in ("ood", "probe"):
        for row in load.get(f"{case}_loads", []):
            cases[("ood_direct" if case == "ood" else "probe", row["id"])] = row
    load["load_set_id"] = load_set_identity(load)
    output["load_set_id"] = load["load_set_id"]
    for row in output["labels"]:
        if row["case_type"] != "modal":
            source = cases[(row["case_type"], row["case_id"])]
            row.update({key: source[key] for key in FORCE_KEYS})


def _fixture(node_count=3):
    xyz = [[0, 0, 0], [1, 0, 0], [0, math.sqrt(2), 0]]
    xyz.extend([[float(i), 1.0, 0.5] for i in range(3, node_count)])
    nodes = list(map(str, range(1, node_count + 1)))
    rods = list(map(str, range(101, 100 + node_count)))
    record = legacy_record(
        source_id="fixture_source", source_path="analytic_fixture", source_sha256=digest(xyz),
        project_id=None, parent_design_id="fixture_parent", source_length="m",
        coordinate_quantum_m=0, source_convention="right_handed_z_up", to_si=np.eye(3),
        node_ids=nodes, member_ids=rods, xyz_m=xyz, edges=[[0, i] for i in range(1, node_count)],
        member_roles=["upper_chord", *(["web"] * (node_count - 2))], group_id="fixture_group",
        canonical_fingerprint=digest([3, 2, [1, 1, 2]]), unknown_reason={"surface": "not in record"},
    )
    source, geom = record["l0"], record["l1"]
    source.update(purpose="contract_fixture", template_version="1", variant="baseline",
                  generator_config_sha256=digest(["F1", xyz]),
                  generator_code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    source.pop("source_path")
    source.pop("source_sha256")
    source["units"].update(source_force="N", force_to_N=1.0, source_stress="Pa", stress_to_Pa=1.0,
                           source_mass="kg", mass_to_kg=1.0)
    geom["surface"] = {"family": "F1", "parameters": {"length_x_m": 1.0, "length_y_m": math.sqrt(2)}}
    geom_id = geom["geometry_id"]
    outer, wall, density = 0.114, 0.004, 7850
    area = math.pi * wall * (outer - wall)
    model = {
        "version": VERSION, "geometry_id": geom_id, "member_ids": rods,
        "node_ids": nodes, "E_Pa": [2.06e11] * len(rods), "nu": [0.3] * len(rods),
        "density_kg_m3": [density] * len(rods), "outer_diameter_m": [outer] * len(rods),
        "wall_m": [wall] * len(rods), "area_m2": [area] * len(rods),
        "member_mass_kg": [density * area * math.hypot(*point) for point in xyz[1:]],
        "supports": [{"node_id": "1", "axis": axis, "value_m": 0} for axis in "XYZ"],
        "ball_mass_kg": [5] * node_count, "other_mass_kg": [2] * node_count, "gravity_m_s2": [0, 0, -9.81],
        "modal_mass_model": "consistent_rod_plus_lumped_nodes",
    }
    model["mech_config_id"] = mech_id = mech_config_identity(model)
    state_id = state_fingerprint(mech_id, [], "fixed_load")
    model["states"] = [{"state_id": state_id, "damage": [], "self_weight_mode": "fixed_load"}]
    # The analytical input is assembled independently of the production rod endpoint loop.
    rods_z = -9.81 * np.asarray(model["member_mass_kg"]) / 2
    parts = {part: np.zeros((node_count, 3)) for part in
             ("bare_member_weight", "ball_weight", "other_nodal_weight")}
    parts["bare_member_weight"][:, 2] = [rods_z.sum(), *rods_z]
    parts["ball_weight"][:, 2] = -9.81 * 5
    parts["other_nodal_weight"][:, 2] = -9.81 * 2
    force = sum(parts.values()).tolist()
    item = {"physical_source": "analytic_gravity", "region": "structure", "normal": [0, 0, -1],
            "area_m2": 0, "self_weight": True, "force_N": force,
            "part_forces_N": {part: values.tolist() for part, values in parts.items()}}
    basis = {"id": "01", "components": [item], "actual_force_N": deepcopy(force),
             "solver_automatic_gravity": False, "role": "reference", **force_fingerprint(nodes, force)}
    load = {
        "version": VERSION, "geometry_id": geom_id,
        "mech_config_id": mech_id, "state_id": state_id, "node_order": nodes, "bases": [basis],
        "basis_count": 1, "self_weight_basis": "01", "combos": [{"id": "01", "coefficients": [1.0]}],
        "combo_count": 1, "combo_coefficient_precision": "fixture decimal", "ood_ids": [], "probe_ids": [],
    }
    free = [[node, axis] for node in nodes[1:] for axis in "XYZ"]
    fixed = [["1", axis] for axis in "XYZ"]
    channel = {"u": free, "N": rods, "R": fixed}
    labels = [{"geometry_id": geom_id, "mech_config_id": mech_id, "state_id": state_id,
               "case_type": case, "case_id": "01", "solver_id": "fixture_solver",
               "solve_source": "superposition" if case == "reconstructed_combo" else "direct",
               "raw_output_ref": "fixture://static/01",
               "validation": {"fixture_only": 0}, "status": "fixture",
               "channels": [
                   {"name": name, "units": "m" if name == "u" else "N", "index": order,
                    "values": [0.0] * len(order)} for name, order in channel.items()
               ]} for case in ("basis", "direct_combo", "reconstructed_combo")]
    labels.append({"geometry_id": geom_id, "mech_config_id": mech_id, "state_id": state_id, "case_type": "modal",
                   "mass_model": model["modal_mass_model"], "cluster_id": "fixture_cluster", "mode_index": 1,
                   "solver_id": "fixture_solver", "raw_output_ref": "fixture://modal/1", "status": "fixture",
                   "validation": {"fixture_only": 0},
                   "channels": [{"name": "frequency", "units": "Hz", "index": [1], "values": [1.0]},
                                {"name": "mode_shape", "units": "kg^-0.5", "index": free,
                                 "values": [1, *([0] * (len(free) - 1))]}]})
    output = {"version": VERSION,
              "feature": {"channels": ["xyz_m", "supports", "actual_force_N"]},
              "labels": labels, "audit": {"fixture_only": True, "N_convention": "tension_positive",
                                          "R_convention": "support_on_structure"},
              "mode_clusters": [{"cluster_id": "fixture_cluster", "solver_id": "fixture_solver",
                                 "mode_indices": [1]}]}
    record.update(l2=model, l3=load, l4=output)
    _refresh_loads(record)
    truth = {"source_length": "m", "span_m": np.ptp(xyz, axis=0).tolist(),
             "members": deepcopy(geom["members"]), "net_force_N": {"01": np.sum(force, axis=0).tolist()}}
    return record, truth


CONTRACT_CASES = {
    "A11-01": ("geometry_only", "完整 L0/L1 解析夹具", "accept"),
    "A11-02": ("solvable_model", "固定载健康空表，两个质量拆层，逐力校核", "accept"),
    "A11-03": ("verified_response", "同号基/组合、直解/重构与模态通道键共存", "accept"),
    "A11-04": ("verified_response", "JSON 浮点、节点/杆双向 ID 与连边往返", "accept"),
    "A11-05": ("solvable_model", "单杆记录指向虚构杆", "unknown_damage_member"),
    "A11-06": ("solvable_model", "同杆异幅", "repeated_damage_member"),
    "A11-07": ("solvable_model", "缺少幅度 d", "damage_missing_amplitude"),
    "A11-08": ("verified_response", "孤立的响应状态外键", "orphan_response"),
    "A11-09": ("verified_response", "同键覆盖", "duplicate_response_key"),
    "A11-10": ("solvable_model", "将源单位和换算一并冒名为 mm", "unit_masquerade"),
    "A11-11": ("geometry_only", "删除杆件逆映射", "missing_inverse_map"),
    "A11-12": ("geometry_only", "坐标与节点数不变，换一条边", "topology_changed"),
    "A11-13": ("solvable_model", "双自重标记", "duplicate_self_weight_tag"),
    "A11-14": ("solvable_model", "另外添加未标记的同一自重向量", "hidden_duplicate_self_weight"),
    "A11-15": ("solvable_model", "显式自重与求解器自动重力叠加", "automatic_plus_explicit_gravity"),
    "A11-16": ("geometry_only", "同分量强行分给两个用途", "forced_cross_group"),
    "A11-17": ("solvable_model", "同一损伤表两行同杆同幅", "repeated_damage_member"),
    "A11-18": ("solvable_model", "多杆损坏", "multi_member_damage"),
    "A11-19": ("verified_response", "同响应主键的通道重复", "duplicate_response_channel"),
    "A11-20": ("solvable_model", "外力单位被放大 1000，独立合力不符", "unit_masquerade"),
    "A11-21": ("solvable_model", "力矢量哈希归一 -0 和 +0，节点顺序仍经绑定", "accept"),
    "A11-22": ("solvable_model", "等值同杆不同机制、不同自重模式分别可寻址", "accept"),
    "A11-23": ("verified_response", "平移精确坐标并保留旧几何键与响应", "geometry_identity_mismatch"),
    "A11-24": ("verified_response", "折半首杆名义 E 并保留旧配置键与响应", "mech_config_identity_mismatch"),
    "A11-25": ("verified_response", "重建几何、配置、状态与荷载键，仍指向旧响应前缀", "orphan_response"),
    "A11-26": ("geometry_only", "无外部边表时换一根合法边并保留旧几何键", "geometry_identity_mismatch"),
    "A11-27": ("verified_response", "翻转无向杆端序及坐标零的符号", "accept"),
    "A11-28": ("geometry_only", "同时错换两方向的源杆 ID 映射", "source_member_mismatch"),
    "A11-29": ("geometry_only", "右手 +Z 向上来源使用反射矩阵", "axis_convention"),
    "A11-30": ("geometry_only", "非恒等源节点与杆号准确反译", "accept"),
    "A11-31": ("verified_response", "十节点数值序贯通 L1–L4", "accept"),
    "A11-32": ("solvable_model", "同符号与反号的未标记自重成对抵消且无独立真值", "hidden_duplicate_self_weight"),
    "A11-33": ("solvable_model", "拆成两半的附加自重均不标记且无独立真值", "hidden_duplicate_self_weight"),
    "A11-34": ("solvable_model", "显式自重漏报球重分项", "self_weight_missing"),
    "A11-35": ("solvable_model", "截面损失联动态沿用健康自重", "self_weight_mismatch"),
    "A11-36": ("solvable_model", "解析健康与 M/A/G 三态、零和非零恒载系数", "accept"),
    "A11-37": ("verified_response", "仅登记名字的 OOD 响应", "missing_load_entity"),
    "A11-38": ("verified_response", "仅登记名字的 probe 响应", "missing_load_entity"),
    "A11-39": ("verified_response", "额外荷载实体的力哈希错误", "load_fingerprint_mismatch"),
    "A11-40": ("verified_response", "额外荷载实体的自由掩码过期", "load_binding_mismatch"),
    "A11-41": ("verified_response", "残差合格但 OOD 来源未得到独立核实", "ood_source_unverified"),
    "A11-42": ("verified_response", "实体齐备的 OOD 直解与探针，按力摘要、支承及来源绑定", "accept"),
    "A11-43": ("verified_response", "特征通道夹带状态 ID", "feature_domain_leakage"),
    "A11-44": ("verified_response", "特征通道夹带 FE 轴力", "feature_domain_leakage"),
    "A11-45": ("verified_response", "嵌套特征数据夹带标签", "feature_domain_leakage"),
    "A11-46": ("verified_response", "失败响应保有非空且有限的校验值", "response_not_verified"),
    "A11-47": ("verified_response", "合格响应原件和验收证明通过独立引用接口绑定", "accept"),
    "A11-48": ("verified_response", "响应原件摘要与独立验收证明错配", "response_evidence_binding"),
    "A11-49": ("geometry_only", "历史回归用途冒充几何样板", "legacy_training_forbidden"),
    "A11-50": ("geometry_only", "用快速指纹替代精确几何主键", "geometry_identity_mismatch"),
    "A11-51": ("solvable_model", "幅度 d=0 的非空损伤行", "invalid_damage"),
    "A11-52": ("solvable_model", "幅度 d=1 的损伤行", "invalid_damage"),
    "A11-53": ("verified_response", "两个不同求解器合法复用同一模态簇号", "accept"),
    "A11-54": ("geometry_only", "应力单位及系数自洽但与源记录不符", "unit_masquerade"),
    "A11-55": ("solvable_model", "未标记的第二基工况复用整图自重并与自重组合", "hidden_duplicate_self_weight"),
    "A11-56": ("solvable_model", "原 OOD 来源不变，换实际力并刷新摘要及响应键", "ood_source_unverified"),
    "A11-57": ("solvable_model", "独立面积积分证实面载与自重数值成比例", "accept"),
}


def contract_case_ids():
    return list(CONTRACT_CASES)


def contract_cases():
    return {case_id: partial(run_contract_case, case_id) for case_id in CONTRACT_CASES}


def _alter_fixture(case_id, record):
    state = record["l2"]["states"][0]
    damage = {"member_id": "101", "mechanism": "axial_modulus_loss", "d": 0.1}
    basis = record["l3"]["bases"][0]
    labels = record["l4"]["labels"]
    if case_id == "A11-05":
        state["damage"] = [{**damage, "member_id": "999"}]
    elif case_id == "A11-06":
        state["damage"] = [damage, {**damage, "d": 0.25}]
    elif case_id == "A11-07":
        del damage["d"]
        state["damage"] = [damage]
    elif case_id == "A11-08":
        labels[0]["state_id"] = "unregistered_state"
    elif case_id == "A11-09":
        labels.append(deepcopy(labels[0]))
    elif case_id == "A11-10":
        record["l0"]["units"].update(source_length="mm", length_to_m=0.001)
    elif case_id == "A11-11":
        del record["l0"]["member_map"]["si_to_source"]
    elif case_id == "A11-12":
        record["l1"]["members"][1]["ends"] = ["2", "3"]
    elif case_id in {"A11-13", "A11-14"}:
        item = deepcopy(basis["components"][0])
        item.update(physical_source="extra_component", self_weight=case_id == "A11-13")
        basis["components"].append(item)
        basis["actual_force_N"] = (2 * np.asarray(basis["actual_force_N"])).tolist()
    elif case_id == "A11-15":
        basis["solver_automatic_gravity"] = True
    elif case_id == "A11-17":
        state["damage"] = [damage, deepcopy(damage)]
    elif case_id == "A11-18":
        state["damage"] = [damage, {**damage, "member_id": "102"}]
    elif case_id == "A11-19":
        labels[0]["channels"].append(deepcopy(labels[0]["channels"][0]))
    elif case_id == "A11-20":
        basis["actual_force_N"] = (1e3 * np.asarray(basis["actual_force_N"])).tolist()
    elif case_id == "A11-22":
        config_id = record["l2"]["mech_config_id"]
        for mechanism, mode in (("axial_modulus_loss", "fixed_load"), ("axial_area_loss", "fixed_load"),
                                ("axial_area_loss", "coupled_self_weight")):
            rows = [{**damage, "mechanism": mechanism}]
            record["l2"]["states"].append({"state_id": state_fingerprint(config_id, rows, mode),
                                           "damage": rows, "self_weight_mode": mode})


def _state(record, mechanism, mode):
    model, load = record["l2"], record["l3"]
    damage = [{"member_id": "101", "mechanism": mechanism, "d": 0.1}]
    key = state_fingerprint(model["mech_config_id"], damage, mode)
    model["states"].append({"state_id": key, "damage": damage, "self_weight_mode": mode})
    load["state_id"] = key
    for row in record["l4"]["labels"]:
        row["state_id"] = key


def _bind_source_truth(record, truth):
    geometry = record["l1"]
    truth.update(source_xyz_by_id=dict(zip(geometry["node_ids"], deepcopy(geometry["xyz_m"]), strict=True)),
                 source_members=deepcopy(geometry["members"]),
                 source_convention=record["l0"]["axes"]["source_convention"], coordinate_quantum_m=0.0)


def _add_external_basis_and_combos(record):
    load = record["l3"]
    force = np.zeros((len(load["node_order"]), 3))
    force[1, 0] = -3
    item = {"physical_source": "separate_analytic_wind", "region": "fixture_node_2", "normal": [-1, 0, 0],
            "area_m2": 0, "self_weight": False, "force_N": force.tolist()}
    load["bases"].append({"id": "W+X", "components": [item], "solver_automatic_gravity": False, "role": "reference"})
    load["basis_count"] = 2
    load["combos"] = [{"id": "01", "coefficients": [1.0, 0.0]},
                      {"id": "zero_alpha", "coefficients": [0.0, 1.0]},
                      {"id": "partial_alpha", "coefficients": [0.6, 1.0]}]
    load["combo_count"] = 3
    _refresh_loads(record)


def _state_force_checks():
    from .schema_forces import weight_parts

    record, truth = _fixture()
    _add_external_basis_and_combos(record)
    result = validate_record(record, "solvable_model", independent=truth)
    geometry, model, load = (record[key] for key in ("l1", "l2", "l3"))
    gforce = np.asarray(load["bases"][0]["actual_force_N"])
    wforce = np.asarray(record["l3"]["bases"][1]["actual_force_N"])
    recorded_parts = load["bases"][0]["components"][0]["part_forces_N"]
    rebuilt_parts = weight_parts(geometry, model, model["states"][0])
    result["healthy_weight"] = {
        "node_order": geometry["node_ids"],
        "member_order": model["member_ids"],
        "member_mass_kg": model["member_mass_kg"],
        "ball_mass_kg": model["ball_mass_kg"],
        "other_mass_kg": model["other_mass_kg"],
        "gravity_m_s2": model["gravity_m_s2"],
        "weight_parts_N": recorded_parts,
        "force_N": gforce.tolist(),
        "resultant_N": gforce.sum(axis=0).tolist(),
        "component_max_abs_residual_N": {
            name: float(np.max(np.abs(np.asarray(recorded_parts[name]) - rebuilt)))
            for name, rebuilt in rebuilt_parts.items()
        },
    }
    old_mass = model["member_mass_kg"][0]
    area_mass = math.pi * 0.004 * (0.114 - 0.004) * 7850 * (1 - 0.1)
    difference = np.zeros_like(gforce)
    difference[:2, 2] = 9.81 * (old_mass - area_mass) / 2
    results = {}
    for tag, mechanism, mode in (
        ("M", "axial_modulus_loss", "fixed_load"),
        ("A", "axial_area_loss", "fixed_load"),
        ("G", "axial_area_loss", "coupled_self_weight"),
    ):
        updated = deepcopy(record)
        _state(updated, mechanism, mode)
        expected = difference if tag == "G" else np.zeros_like(difference)
        component = updated["l3"]["bases"][0]["components"][0]
        component["part_forces_N"]["bare_member_weight"] = (
            np.asarray(component["part_forces_N"]["bare_member_weight"]) + expected).tolist()
        component["force_N"] = (gforce + expected).tolist()
        _refresh_loads(updated)
        validate_record(updated, "solvable_model")
        measured = np.asarray(updated["l3"]["bases"][0]["actual_force_N"]) - gforce
        entry = {"mass_change_kg": 0 if tag == "M" else area_mass - old_mass,
                 "delta_basis_N": measured.tolist(), "analytic_delta_basis_N": expected.tolist(),
                 "basis_max_abs_residual_N": float(np.max(np.abs(measured - expected))),
                 "delta_combo_N": {}, "delta_combo_max_abs_residual_N": {}}
        for alpha in (0, 0.6, 1):
            actual = (alpha * np.asarray(updated["l3"]["bases"][0]["actual_force_N"]) + wforce) - (
                alpha * gforce + wforce)
            residual = float(np.max(np.abs(actual - alpha * expected)))
            require(residual <= 1e-12, "fixture_state_force_delta")
            entry["delta_combo_N"][str(alpha)] = actual.tolist()
            entry["delta_combo_max_abs_residual_N"][str(alpha)] = residual
        entry["max_delta_combo_abs_residual_N"] = max(entry["delta_combo_max_abs_residual_N"].values())
        results[tag] = entry
    result["state_force_checks"] = results
    return result


def _additional_entities(record, truth):
    from .schema_forces import FORCE_KEYS, PROJECTION_VERSION, load_binding

    load = record["l3"]
    order = load["node_order"]
    model = record["l2"]
    constraints = {(row["node_id"], row["axis"]) for row in model["supports"]}
    binding, _ = load_binding(load, constraints)
    basis_sha = digest([{"id": row["id"], "sha256": row["force_sha256"]} for row in load["bases"]])
    for kind in ("ood", "probe"):
        candidate = np.zeros((len(order), 3))
        candidate[1, 0] = -1000.0
        if kind == "probe":
            candidate[0, 2] = 10.0
        source = {"source_id": f"fixture_{kind}_source", "source_role": f"analytical_{kind}",
                  "sha256": digest([kind, candidate.tolist()])}
        row = {"id": f"fixture_{kind}", "actual_force_N": candidate.tolist(), "binding": dict(binding),
               "source": source, **force_fingerprint(order, candidate)}
        if kind == "ood":
            source.update(independent=True, known_old_combo=False)
            row["projection"] = {"version": PROJECTION_VERSION, "basis_sha256": basis_sha,
                                 "healthy_state_id": load["state_id"], "decision": "novel",
                                 "eta": 1.0, "eta_raw": 1.0}
            independent = {"source": source, "binding": binding, **{key: row[key] for key in FORCE_KEYS}}
            truth["ood_sources"] = {row["id"]: deepcopy(independent)}
        load[f"{kind}_ids"] = [row["id"]]
        load[f"{kind}_loads"] = [row]
        label = deepcopy(record["l4"]["labels"][0])
        label.update(case_type="ood_direct" if kind == "ood" else "probe", case_id=row["id"])
        record["l4"]["labels"].append(label)
    _refresh_loads(record)


def _add_proportional_external_basis(record, truth, corroborated):
    load = record["l3"]
    source, region = "fixture_roof_pressure", "roof"
    pressure = -500.0
    force = deepcopy(load["bases"][0]["actual_force_N"])
    # Analytic equivalent tributary areas use the fixture's two lengths and closed-form mass.
    end_weight = 9.81 * math.pi * 0.004 * (0.114 - 0.004) * 7850 / 2
    area = (9.81 * 7 + end_weight * np.array([1 + math.sqrt(2), 1, math.sqrt(2)])) / -pressure
    component = {"physical_source": source, "region": region, "normal": [0, 0, -1],
                 "area_m2": float(area.sum()), "self_weight": False, "force_N": force}
    load["bases"].append({"id": "Lr", "components": [component],
                          "solver_automatic_gravity": False, "role": "reference"})
    load["basis_count"] = 2
    load["combos"][0]["coefficients"] = [1.0, 1.0]
    if corroborated:
        external = np.zeros_like(force)
        external[:, 2] = pressure * area
        truth["external_forces_N"] = {"Lr": {source: {region: external.tolist()}}}
    _refresh_loads(record)


def _mock_verified_outputs(record, truth):
    record["l4"]["audit"]["fixture_only"] = False
    evidence = {}
    for index, row in enumerate(record["l4"]["labels"]):
        row["status"] = "verified"
        row["raw_output_ref"] = {"path": f"junction/pair_{index}/result.bin", "sha256": digest(["result", index])}
        row["validation_ref"] = {"path": f"junction/pair_{index}/checks.json", "sha256": digest(["checks", index])}
        row["validation"] = {"synthetic_evidence_residual": 0.0}
        key = (row["geometry_id"], row["mech_config_id"], row["state_id"], row["case_type"])
        if row["case_type"] == "modal":
            key = (*key, row["mass_model"], row["solver_id"], row["mode_index"])
        else:
            key = (*key, row["case_id"], row["solver_id"], row["solve_source"])
        evidence[key] = {"raw_output": deepcopy(row["raw_output_ref"]), "validation": deepcopy(row["validation_ref"]),
                         "passed": True, "record_sha256": digest(row)}
    truth["response_evidence"] = evidence


def _alter_review_fixture(case_id, record, truth):
    geometry, model, load, outputs = (record[key] for key in ("l1", "l2", "l3", "l4"))
    if case_id in {"A11-23", "A11-25"}:
        for point in geometry["xyz_m"]:
            point[0] += 1
        if case_id == "A11-25":
            geometry["geometry_id"] = model["geometry_id"] = load["geometry_id"] = geometry_identity(
                dict(zip(geometry["node_ids"], geometry["xyz_m"], strict=True)), geometry["members"])
            model["mech_config_id"] = load["mech_config_id"] = mech_config_identity(model)
            model["states"][0]["state_id"] = load["state_id"] = state_fingerprint(
                model["mech_config_id"], [], "fixed_load")
            _refresh_loads(record)
    elif case_id == "A11-24":
        model["E_Pa"][0] /= 2
    elif case_id == "A11-26":
        geometry["members"][1]["ends"] = ["2", "3"]
        truth.clear()
    elif case_id == "A11-27":
        geometry["xyz_m"][0][0] = -0.0
        for row in geometry["members"]:
            row["ends"].reverse()
    elif case_id == "A11-28":
        _bind_source_truth(record, truth)
        mapping = {"101": "102", "102": "101"}
        record["l0"]["member_map"] = {"source_to_si": mapping, "si_to_source": mapping}
    elif case_id == "A11-29":
        mirror = [[1, 0, 0], [0, 1, 0], [0, 0, -1]]
        record["l0"]["axes"].update(to_si=mirror, from_si=mirror)
    elif case_id == "A11-30":
        _bind_source_truth(record, truth)
        permutation = {"1": "node-B", "2": "node-C", "3": "node-A",
                       "101": "rod-2", "102": "rod-1"}
        truth["source_xyz_by_id"] = {permutation[key]: value for key, value in truth["source_xyz_by_id"].items()}
        truth["source_members"] = [{**row, "id": permutation[row["id"]],
                                    "ends": [permutation[key] for key in row["ends"]]}
                                   for row in truth["source_members"]]
        for key, ids in (("node_map", geometry["node_ids"]), ("member_map", model["member_ids"])):
            record["l0"][key] = {"source_to_si": {permutation[item]: item for item in ids},
                                 "si_to_source": {item: permutation[item] for item in ids}}
    elif case_id in {"A11-32", "A11-33"}:
        component = load["bases"][0]["components"][0]
        scales = (1, -1) if case_id == "A11-32" else (0.5, 0.5)
        for number, factor in enumerate(scales):
            load["bases"][0]["components"].append({key: value for key, value in component.items()
                                                  if key != "part_forces_N"} | {
                "self_weight": False, "physical_source": f"external_{number}",
                "force_N": (factor * np.asarray(component["force_N"])).tolist(),
            })
        truth.clear()
        _refresh_loads(record)
    elif case_id == "A11-34":
        del load["bases"][0]["components"][0]["part_forces_N"]["ball_weight"]
    elif case_id == "A11-35":
        _state(record, "axial_area_loss", "coupled_self_weight")
        _refresh_loads(record)
    elif case_id in {"A11-37", "A11-38"}:
        kind = "ood" if case_id == "A11-37" else "probe"
        load[f"{kind}_ids"] = ["ghost"]
        outputs["labels"][0].update(case_type="ood_direct" if kind == "ood" else "probe", case_id="ghost")
    elif case_id in {"A11-39", "A11-40", "A11-41", "A11-42"}:
        _additional_entities(record, truth)
        candidate = load["ood_loads"][0]
        if case_id == "A11-39":
            candidate["force_sha256"] = "a" * 64
        elif case_id == "A11-40":
            candidate["binding"]["free_mask_sha256"] = "a" * 64
        elif case_id == "A11-41":
            del truth["ood_sources"]
    elif case_id in {"A11-43", "A11-44"}:
        outputs["feature"]["channels"].append("state_id" if case_id == "A11-43" else "N")
    elif case_id == "A11-45":
        outputs["feature"]["payload"] = {"labels": [1]}
    elif case_id == "A11-46":
        outputs["labels"][0]["status"] = "failed"
    elif case_id in {"A11-47", "A11-48"}:
        _mock_verified_outputs(record, truth)
        if case_id == "A11-48":
            outputs["labels"][0]["raw_output_ref"]["sha256"] = "a" * 64
    elif case_id == "A11-49":
        record["l0"]["purpose"] = "legacy_geometry_regression"
    elif case_id == "A11-50":
        geometry["geometry_id"] = geometry["canonical_fingerprint"]
    elif case_id in {"A11-51", "A11-52"}:
        model["states"][0]["damage"] = [{"member_id": "101", "mechanism": "axial_area_loss",
                                        "d": 0.0 if case_id == "A11-51" else 1.0}]
    elif case_id == "A11-53":
        modal = deepcopy(outputs["labels"][-1])
        modal["solver_id"] = "second_fixture_solver"
        cluster = deepcopy(outputs["mode_clusters"][0])
        cluster["solver_id"] = modal["solver_id"]
        outputs["labels"].append(modal)
        outputs["mode_clusters"].append(cluster)
    elif case_id == "A11-54":
        truth["source_stress"] = "Pa"
        record["l0"]["units"].update(source_stress="kN/m²", stress_to_Pa=1e3)
    elif case_id in {"A11-55", "A11-57"}:
        _add_proportional_external_basis(record, truth, corroborated=case_id == "A11-57")
    elif case_id == "A11-56":
        _additional_entities(record, truth)
        candidate = load["ood_loads"][0]
        candidate["actual_force_N"][1][0] *= 2
        candidate.update(force_fingerprint(load["node_order"], candidate["actual_force_N"]))
        _refresh_loads(record)


def run_contract_case(case_id):
    level, input_description, expected = CONTRACT_CASES[case_id]
    record, truth = _fixture(10 if case_id == "A11-31" else 3)
    _alter_fixture(case_id, record)
    _alter_review_fixture(case_id, record, truth)
    details = {}
    try:
        if case_id == "A11-16":
            validate_split([{"group_id": "g", "use": "fit"}, {"group_id": "g", "use": "validation"}])
        elif case_id == "A11-36":
            details = _state_force_checks()
        else:
            details = validate_record(record, level, independent=truth, fixture=case_id not in {"A11-47", "A11-48"})
        if case_id in {"A11-04", "A11-30", "A11-42"}:
            details.update(roundtrip(record))
        if case_id == "A11-42":
            details["projection"] = record["l3"]["ood_loads"][0]["projection"]
        if case_id == "A11-47":
            details["evidence_provider"] = "synthetic_test_double"
        if case_id == "A11-21":
            basis = record["l3"]["bases"][0]
            order = record["l3"]["node_order"]
            original = force_fingerprint(order, basis["actual_force_N"])
            values = np.asarray(basis["actual_force_N"])
            positive = force_fingerprint(order, np.where(values == 0, 0.0, values))
            swapped = force_fingerprint(order[::-1], basis["actual_force_N"][::-1])
            require(original == positive and original["node_order_sha256"] != swapped["node_order_sha256"],
                    "force_hash_convention")
            details.update(original=original, positive_zero=positive, swapped=swapped)
        actual = "accept"
    except ContractError as exc:
        actual = exc.code
        details["error_detail"] = exc.detail
    return {"id": case_id, "input": input_description, "level": level, "expected": expected,
            "actual": actual, "passed": expected == actual, "metrics": details}
