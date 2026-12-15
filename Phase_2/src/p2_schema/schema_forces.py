"""Binding and physical checks for L3 nodal forces."""

import numpy as np

from .load_space import analyze_projection, load_rank_diagnostics
from .schema import digest, force_fingerprint, is_sha256, numeric_array, require, require_fields, stable_ids


WEIGHT_PARTS = ("bare_member_weight", "ball_weight", "other_nodal_weight")
PROJECTION_VERSION = "unified-spatial-v1-local-projection"
FORCE_KEYS = ("node_order_sha256", "force_sha256")


def _equal_force(actual, reference):
    return np.linalg.norm(actual - reference) <= 1e-10 * max(np.linalg.norm(reference), 1.0)


def weight_parts(geometry, model, state):
    """Rebuild the three weight tables; only coupled area loss changes rod-end forces."""
    node_index = {node: index for index, node in enumerate(geometry["node_ids"])}
    gravity = np.asarray(model["gravity_m_s2"], dtype=np.float64)
    rods = np.zeros((len(node_index), 3))
    loss = {}
    if state["self_weight_mode"] == "coupled_self_weight":
        loss = {row["member_id"]: row["d"] for row in state["damage"] if row["mechanism"] == "axial_area_loss"}
    for row, mass in zip(geometry["members"], model["member_mass_kg"], strict=True):
        force = 0.5 * mass * (1.0 - loss.get(row["id"], 0.0)) * gravity
        for node in row["ends"]:
            rods[node_index[node]] += force
    return {
        "bare_member_weight": rods,
        "ball_weight": np.asarray(model["ball_mass_kg"], dtype=np.float64)[:, None] * gravity,
        "other_nodal_weight": np.asarray(model["other_mass_kg"], dtype=np.float64)[:, None] * gravity,
    }


def _proportional_weight(force, references):
    if np.linalg.norm(force) <= 1e-10:
        return False
    for expected in references:
        denom = float(np.sum(expected * expected))
        if denom and _equal_force(force, float(np.sum(force * expected)) / denom * expected):
            return True
    return False


def _entity_force(row, order):
    require_fields(row, ("id", "actual_force_N", *FORCE_KEYS), "missing_load_entity")
    force = numeric_array(row["actual_force_N"], "invalid_force", (len(order), 3))
    require(all(row[key] == value for key, value in force_fingerprint(order, force).items()),
            "load_fingerprint_mismatch", row["id"])
    return force


def _basis_force(basis, order, expected_parts, gravity_basis, truth):
    require_fields(basis, ("id", "components", "actual_force_N", *FORCE_KEYS,
                           "solver_automatic_gravity", "role"), "load_fields")
    require(type(basis["solver_automatic_gravity"]) is bool, "load_fields", "solver_automatic_gravity")
    require(bool(basis["components"]), "empty_load")
    components = []
    identities = set()
    for row in basis["components"]:
        require_fields(row, ("physical_source", "region", "normal", "area_m2", "self_weight", "force_N"),
                       "load_component_fields")
        identity = row["physical_source"], row["region"]
        require(all(isinstance(value, str) and value for value in identity) and
                type(row["self_weight"]) is bool, "load_component_fields")
        require(identity not in identities, "duplicate_load_component", str(identity))
        identities.add(identity)
        numeric_array(row["normal"], "invalid_load_normal", (3,))
        require(float(numeric_array(row["area_m2"], "invalid_load_area", ())) >= 0, "invalid_load_area")
        components.append((row, numeric_array(row["force_N"], "invalid_force", (len(order), 3))))
    marked = [(row, force) for row, force in components if row["self_weight"]]
    require(len(marked) <= 1, "duplicate_self_weight_tag")
    require(not marked or not basis["solver_automatic_gravity"], "automatic_plus_explicit_gravity")
    require(not basis["solver_automatic_gravity"], "automatic_gravity_forbidden")
    require(len(marked) == int(basis["id"] == gravity_basis), "self_weight_missing" if not marked
            else "self_weight_unexpected", basis["id"])
    total = sum(expected_parts.values())
    if marked:
        tagged, gravity_force = marked[0]
        supplied_parts = tagged.get("part_forces_N")
        require(isinstance(supplied_parts, dict) and set(supplied_parts) == set(WEIGHT_PARTS), "self_weight_missing")
        for key, expected in expected_parts.items():
            actual = numeric_array(supplied_parts[key], "invalid_force", expected.shape)
            require(_equal_force(actual, expected), "self_weight_mismatch", key)
        require(_equal_force(gravity_force, total), "self_weight_mismatch", "gravity aggregate")
    references = [*expected_parts.values(), total] if gravity_basis is not None else []
    external_truth = (truth or {}).get("external_forces_N", {}).get(basis["id"], {})
    unverified = []
    for row, force in components:
        if row["self_weight"]:
            continue
        require("part_forces_N" not in row, "hidden_duplicate_self_weight", row["physical_source"])
        by_source = external_truth.get(row["physical_source"], {})
        if row["region"] in by_source:
            reference = numeric_array(by_source[row["region"]], "invalid_force", force.shape)
            require(_equal_force(force, reference), "unverified_external_force", row["physical_source"])
            continue
        require(not _proportional_weight(force, references),
                "hidden_duplicate_self_weight", row["physical_source"])
        if np.any(force):
            unverified.append(force)
    if len(unverified) > 1:
        require(not _proportional_weight(sum(unverified), references),
                "hidden_duplicate_self_weight", basis["id"])
    require(not marked or not unverified, "unverified_external_force", basis["id"])
    force = numeric_array(basis["actual_force_N"], "invalid_force", (len(order), 3))
    expected_force = (truth or {}).get("net_force_N", {}).get(basis["id"])
    if expected_force is not None:
        require(_equal_force(force.sum(axis=0), np.asarray(expected_force)), "unit_masquerade",
                f"{basis['id']} resultant {force.sum(axis=0).tolist()}")
    require(_equal_force(force, sum(values for _, values in components)), "load_accumulation")
    return _entity_force(basis, order)


def load_binding(load, constraint_pairs):
    free = [(node, axis) not in constraint_pairs for node in load["node_order"] for axis in "XYZ"]
    binding = {field: load[field] for field in ("geometry_id", "mech_config_id", "state_id")}
    binding.update(node_order_sha256=digest(load["node_order"]), free_mask_sha256=digest(free))
    return binding, np.asarray(free, dtype=bool)


def load_set_identity(load):
    # The content, ordering, provenance and actual nodal-force hashes all bind the records.
    return digest({key: value for key, value in load.items() if key not in {"load_set_id"}})


def _additional_cases(load, binding, free, matrix, truth, model, state):
    tables = {}
    order = load["node_order"]
    healthy = next((row for row in model["states"] if not row["damage"] and row["self_weight_mode"] == "fixed_load"),
                   None)
    basis_hash = digest([{"id": row["id"], "sha256": row["force_sha256"]} for row in load["bases"]])
    for kind, table in (("ood", "ood_loads"), ("probe", "probe_loads")):
        rows = load.get(table, [])
        ids = load.get(f"{kind}_ids", [])
        stable_ids(ids, f"duplicate_{kind}_load")
        require(isinstance(rows, list) and all(isinstance(row, dict) and "id" in row for row in rows),
                "missing_load_entity", kind)
        stable_ids([row["id"] for row in rows], f"duplicate_{kind}_load")
        if f"{kind}_ids" in load:
            require(set(ids) == {row["id"] for row in rows}, "missing_load_entity", kind)
        entities = {}
        for row in rows:
            force = _entity_force(row, order)
            require(row.get("binding") == binding, "load_binding_mismatch", row["id"])
            source = row.get("source")
            require_fields(source, ("source_id", "source_role", "sha256"), "load_source_unverified")
            require(all(isinstance(source[key], str) and source[key].strip()
                        for key in ("source_id", "source_role")) and is_sha256(source["sha256"]),
                    "load_source_unverified", row["id"])
            if kind == "ood":
                by_id = (truth or {}).get("ood_sources", {})
                provenance = {"source": source, "binding": binding, **{key: row[key] for key in FORCE_KEYS}}
                require(source.get("independent") is True and source.get("known_old_combo") is False and
                        by_id.get(row["id"]) == provenance, "ood_source_unverified", row["id"])
                required = {"version": PROJECTION_VERSION, "basis_sha256": basis_hash,
                            "healthy_state_id": healthy and healthy["state_id"], "decision": "novel"}
                evidence = row.get("projection")
                require_fields(evidence, (*required, "eta", "eta_raw"), "ood_projection_binding")
                require(healthy is not None and state == healthy and
                        all(evidence[key] == value for key, value in required.items()), "ood_projection_binding")
                recomputed = analyze_projection(matrix, free, force.reshape(-1), independent_source=True,
                                                known_old_combo=False)
                require(recomputed["decision"] == "novel", "ood_projection_failed", recomputed["decision"])
                for name in ("eta", "eta_raw"):
                    claimed = float(numeric_array(evidence[name], "ood_projection_binding", ()))
                    require(abs(claimed - recomputed[name]) <= 1e-12, "ood_projection_binding", name)
            entities[row["id"]] = {key: row[key] for key in FORCE_KEYS}
        tables["ood_direct" if kind == "ood" else "probe"] = entities
    return tables


def check_loads(load, geometry, model, states, constraints, truth):
    require_fields(load, ("version", "load_set_id", "geometry_id", "mech_config_id", "state_id", "node_order",
                          "bases", "basis_count", "rank_full", "rank_free", "spectrum_full", "spectrum_free",
                          "combos", "combo_count", "combo_coefficient_precision", "self_weight_basis"),
                   "l3_fields")
    require(load["geometry_id"] == geometry["geometry_id"] and load["mech_config_id"] == model["mech_config_id"]
            and load["state_id"] in states, "orphan_load")
    order = load["node_order"]
    require(order == geometry["node_ids"], "bad_node_order")
    bases = load["bases"]
    require(bool(bases) and len(bases) == load["basis_count"], "basis_count_mismatch")
    require(all(isinstance(row, dict) and "id" in row for row in bases), "load_fields")
    basis_ids = [row["id"] for row in bases]
    stable_ids(basis_ids, "duplicate_basis")
    weight_id = load["self_weight_basis"]
    require(weight_id is None or weight_id in basis_ids, "self_weight_missing", str(weight_id))
    if "D" in basis_ids:
        require(weight_id == "D", "self_weight_missing", "D")
    state = states[load["state_id"]]
    parts = weight_parts(geometry, model, state)
    matrix = np.column_stack([_basis_force(row, order, parts, weight_id, truth).reshape(-1) for row in bases])
    binding, free = load_binding(load, constraints)
    for label, rows in (("full", matrix), ("free", matrix[free])):
        diagnostic = load_rank_diagnostics(rows)
        spectrum = np.asarray(diagnostic["original_singular_values_N"])
        claimed = numeric_array(load[f"spectrum_{label}"], "load_spectrum", spectrum.shape)
        require(np.allclose(spectrum, claimed, atol=1e-12, rtol=1e-12), "load_spectrum", label)
        rank = diagnostic["rank"]
        require(rank is not None and load[f"rank_{label}"] == rank, "load_rank", label)
    combos = load["combos"]
    require(len(combos) == load["combo_count"], "combo_count_mismatch")
    require(isinstance(load["combo_coefficient_precision"], str) and bool(load["combo_coefficient_precision"]),
            "combo_precision")
    for row in combos:
        require_fields(row, ("id", "coefficients", *FORCE_KEYS), "combo_fields")
    stable_ids([row["id"] for row in combos], "duplicate_combo")
    for row in combos:
        coefficients = numeric_array(row["coefficients"], "combo_coefficients", (len(bases),))
        force = (matrix @ coefficients).reshape(len(order), 3)
        require(all(row[key] == value for key, value in force_fingerprint(order, force).items()),
                "load_fingerprint_mismatch", row["id"])
    extras = _additional_cases(load, binding, free, matrix, truth, model, state)
    require(load["load_set_id"] == load_set_identity(load), "load_identity_mismatch")
    case_index = lambda rows: {row["id"]: {key: row[key] for key in FORCE_KEYS} for row in rows}
    return {"basis": case_index(bases), "direct_combo": case_index(combos),
            "reconstructed_combo": case_index(combos), **extras}
