"""Independent dense stiffness checks for the three P2.1-A reference cards."""

from copy import deepcopy
import math
from pathlib import Path

import numpy as np
import scipy.linalg


AXES = ("X", "Y", "Z")
MATERIAL = {
    "youngs_modulus_pa": 206000000000.0,
    "density_kg_m3": 7850.0,
    "poisson_ratio": 0.3,
    "outer_diameter_m": 0.114,
    "wall_thickness_m": 0.004,
}


def _assemble(xyz, ends, material):
    a, b = ends.T
    difference = xyz[b] - xyz[a]
    lengths = np.linalg.norm(difference, axis=1)
    if not np.isfinite(lengths).all() or np.any(lengths <= 0):
        raise ValueError("invalid_member_length")
    direction = difference / lengths[:, None]
    diameter = material["outer_diameter_m"]
    inner = diameter - 2 * material["wall_thickness_m"]
    area = math.pi * (diameter**2 - inner**2) / 4
    reference_area_error = abs(material["area_m2"] - area)
    if inner <= 0 or area <= 0 or reference_area_error > 1e-14:
        raise ValueError("reference_section_mismatch")

    # An edge extension is the difference of projected endpoint displacement.
    b_matrix = np.zeros((len(ends), 3 * len(xyz)), dtype=np.float64)
    row = np.arange(len(ends))[:, None]
    components = np.arange(3)
    b_matrix[row, 3 * a[:, None] + components] = -direction
    b_matrix[row, 3 * b[:, None] + components] = direction
    axial_stiffness = material["youngs_modulus_pa"] * area / lengths
    stiffness = b_matrix.T @ (axial_stiffness[:, None] * b_matrix)
    return stiffness, area, reference_area_error


def _read_card(card):
    geometry = card["l1"]
    ids = geometry["node_ids"]
    xyz = np.asarray(geometry["xyz_m"], dtype=np.float64)
    rows = {node_id: index for index, node_id in enumerate(ids)}
    ends = np.asarray([[rows[a], rows[b]] for a, b in
                       (member["ends"] for member in geometry["members"])], dtype=np.int64)
    return ids, xyz, rows, ends


def _support_rows(supports, id_rows):
    flattened = [(row["node_id"], axis) for row in supports for axis in row["dofs"]]
    if len(set(flattened)) != len(flattened):
        raise ValueError("support_duplicate_dof")
    return {3 * id_rows[node_id] + AXES.index(axis) for node_id, axis in flattened}


def _independent_boundaries(xyz):
    xy = xyz[:, :2]
    minimum, maximum = xy.min(axis=0), xy.max(axis=0)
    at_outer_bounds = np.isclose(xy, minimum, rtol=0, atol=1e-10) | np.isclose(
        xy, maximum, rtol=0, atol=1e-10)
    corners = np.flatnonzero(at_outer_bounds.all(axis=1))
    support_dofs = {3 * int(i) + axis for i in corners for axis in range(3)}

    upper_x = np.linspace(minimum[0], maximum[0], num=7)[1:-1]
    upper_y = np.linspace(minimum[1], maximum[1], num=6)[1:-1]
    internal = np.isclose(xy[:, 0, None], upper_x, rtol=0, atol=1e-10).any(axis=1) & np.isclose(
        xy[:, 1, None], upper_y, rtol=0, atol=1e-10).any(axis=1)
    force = np.zeros((len(xyz), 3), dtype=np.float64)
    force[internal, 2] = -5000.0
    return support_dofs, force


def _force_rows(rows, id_rows, node_count):
    node_ids = [row["node_id"] for row in rows]
    if len(set(node_ids)) != len(node_ids):
        raise ValueError("duplicate_force_node")
    full = np.zeros((node_count, 3), dtype=np.float64)
    for row in rows:
        full[id_rows[row["node_id"]]] = row["xyz_n"]
    if not np.isfinite(full).all():
        raise ValueError("nonfinite_force")
    return full


def _reduce(stiffness, fixed):
    free = np.asarray(sorted(set(range(len(stiffness))) - fixed), dtype=np.int64)
    return free, stiffness[np.ix_(free, free)]


def _inspect_spectrum(stiffness):
    norm = float(np.linalg.norm(stiffness, ord="fro"))
    if not np.isfinite(norm) or not np.isfinite(stiffness).all() or norm <= 0:
        return {"spectral_status": "nonfinite_or_zero_stiffness"}
    symmetry = float(np.linalg.norm(stiffness - stiffness.T, ord="fro") / norm)
    if symmetry > 1e-12:
        return {"spectral_status": "stiffness_not_symmetric", "stiffness_symmetry_rel": symmetry}
    try:
        factor = scipy.linalg.cholesky(stiffness, lower=True, check_finite=False)
        cholesky_ok = True
    except scipy.linalg.LinAlgError:
        factor = None
        cholesky_ok = False

    try:
        eigenvalues = np.linalg.eigvalsh(stiffness)
        pairs = [scipy.linalg.eigh(stiffness, subset_by_index=[i, i], check_finite=False)
                 for i in (0, len(stiffness) - 1)]
    except (scipy.linalg.LinAlgError, np.linalg.LinAlgError):
        return {"spectral_status": "eigensolver_nonconvergence", "stiffness_symmetry_rel": symmetry}

    low, high = float(eigenvalues[0]), float(eigenvalues[-1])
    residuals = []
    for expected, (actual, vector) in zip((low, high), pairs, strict=True):
        v = vector[:, 0]
        # Check independently extracted extrema against the eigvalsh extrema.
        residuals.append(float(np.linalg.norm(stiffness @ v - expected * v) /
                               (norm * np.linalg.norm(v))))
    ratio = low / high if high > 0 else None
    condition = high / low if low > 0 else None
    if not np.isfinite(residuals).all() or max(residuals) > 1e-9:
        status = "spectral_residual_exceeded"
    elif not cholesky_ok or ratio is None or ratio <= 1e-10:
        status = "mechanism_or_nonpositive_stiffness"
    elif condition > 1e8:
        status = "spectrum_review_required"
    else:
        status = "pass"
    return {
        "spectral_status": status,
        "stiffness_symmetry_rel": symmetry,
        "lambda_min_n_per_m": low,
        "lambda_max_n_per_m": high,
        "lambda_min_over_max": ratio,
        "condition_number": condition,
        "lambda_min_residual": residuals[0],
        "lambda_max_residual": residuals[1],
        "cholesky_ok": cholesky_ok,
        "_cholesky": factor,
    }


def _reaction_symmetry(xyz, reactions):
    denominator = max(1.0, np.linalg.norm(reactions))
    metrics = {}
    for coordinate, name in ((0, "reflect_x"), (1, "reflect_y")):
        transform = np.ones(3)
        transform[coordinate] = -1.0
        transformed = xyz * transform
        distance = np.linalg.norm(transformed[:, None, :] - xyz[None, :, :], axis=2)
        order = np.argmin(distance, axis=1)
        mapping_error = float(distance[np.arange(len(xyz)), order].max())
        metrics[name] = {
            "applicable": mapping_error <= 1e-10 and len(set(order)) == len(xyz),
            "coordinate_match_max_m": mapping_error,
            "reaction_residual_rel": float(np.linalg.norm(reactions[order] - reactions * transform) / denominator),
        }
    return metrics


def validate_kinematics(card):
    """Assemble and check the reference static problem from its exported card."""
    ids, xyz, rows, ends = _read_card(card)
    reference = card["reference_case"]
    fixed = _support_rows(reference["supports"], rows)
    wanted_fixed, wanted_force = _independent_boundaries(xyz)
    force = _force_rows(reference["nodal_forces"], rows, len(ids))
    material = reference["material"]
    errors = []
    if len(wanted_fixed) != 12 or fixed != wanted_fixed:
        errors.append("support_dof_mismatch")
    if np.count_nonzero(wanted_force[:, 2]) != 20 or not np.array_equal(force, wanted_force) or reference["self_weight"]:
        errors.append("reference_force_mismatch")
    if {key: material.get(key) for key in MATERIAL} != MATERIAL:
        errors.append("reference_material_mismatch")
    summary = {
        "card": card["name"],
        "fixed_dofs": len(fixed),
        "free_dofs": xyz.size - len(fixed),
        "loaded_nodes": int(np.count_nonzero(np.linalg.norm(force, axis=1))),
        "total_applied_force_n": force.sum(axis=0).tolist(),
        "max_nodal_force_difference_n": float(np.max(np.abs(force - wanted_force))),
        "dof_mismatch_count": len(fixed.symmetric_difference(wanted_fixed)),
    }
    evidence = {"summary": summary, "supports": [], "displacements": [], "reactions": []}
    evidence["supports"] = [
        {"node_id": node_id, "dof": axis, "actual": 3 * node_index + j in fixed,
         "expected": 3 * node_index + j in wanted_fixed}
        for node_index, node_id in enumerate(ids) for j, axis in enumerate(AXES)
        if 3 * node_index + j in fixed | wanted_fixed
    ]
    if not errors:
        stiffness, area, area_error = _assemble(xyz, ends, material)
        free, reduced = _reduce(stiffness, fixed)
        spectrum = _inspect_spectrum(reduced)
        factor = spectrum.pop("_cholesky", None)
        summary.update(spectrum, area_m2=area, area_error_m2=area_error)
        if summary["spectral_status"] != "pass":
            errors.append(summary["spectral_status"])
    if not errors:
        displacement = np.zeros(xyz.size, dtype=np.float64)
        vector_force = force.reshape(-1)
        displacement[free] = scipy.linalg.cho_solve((factor, True), vector_force[free], check_finite=False)
        imbalance = stiffness @ displacement - vector_force
        reactions = np.zeros_like(displacement)
        fixed_ordered = sorted(fixed)
        reactions[fixed_ordered] = imbalance[fixed_ordered]
        reactions = reactions.reshape(-1, 3)
        symmetry = _reaction_symmetry(xyz, reactions)
        force_scale = max(1.0, float(np.linalg.norm(force, axis=1).sum()))
        moment_scale = max(1.0, float(np.ptp(xyz[:, :2], axis=0).max()) * force_scale)
        free_residual = float(np.linalg.norm(imbalance[free]) /
                              max(1e-12, np.linalg.norm(vector_force[free])))
        p = force + reactions
        force_balance = float(np.linalg.norm(p.sum(axis=0)) / force_scale)
        moment_balance = float(np.linalg.norm(np.cross(xyz, p).sum(axis=0)) / moment_scale)
        summary.update(
            support_reaction_symmetry=symmetry,
            max_reaction_symmetry_rel=max(item["reaction_residual_rel"] for item in symmetry.values()),
            free_equilibrium_rel=free_residual,
            force_balance_rel=force_balance,
            moment_balance_rel=moment_balance,
            total_reaction_n=reactions.sum(axis=0).tolist(),
        )
        if not np.isfinite(displacement).all() or not np.isfinite(reactions).all():
            errors.append("nonfinite_static_response")
        if any(not item["applicable"] or item["reaction_residual_rel"] > 1e-8 for item in symmetry.values()):
            errors.append("reference_reaction_symmetry")
        if max(free_residual, force_balance, moment_balance) > 1e-10:
            errors.append("reference_equilibrium")
        evidence["displacements"] = [
            {"node_id": node_id, "ux_m": float(ux), "uy_m": float(uy), "uz_m": float(uz)}
            for node_id, (ux, uy, uz) in zip(ids, displacement.reshape(-1, 3), strict=True)
        ]
        evidence["reactions"] = [
            {"node_id": node_id, "rx_n": float(rx), "ry_n": float(ry), "rz_n": float(rz)}
            for i, (node_id, (rx, ry, rz)) in enumerate(zip(ids, reactions, strict=True))
            if any(3 * i + axis in fixed for axis in range(3))
        ]
    return {"passed": not errors, "errors": errors, **evidence}


def _reference_fixture():
    # The generator provides the subject under test, while assembly and reference checks
    # use only the resulting card data and independent imposed constraints.
    from .grid_templates import generate_cards

    path = Path(__file__).resolve().parents[2] / "configs" / "cards_target_6x5.json"
    return generate_cards(path)[0]


def _mechanism_fixture():
    card = _reference_fixture()
    _, xyz, rows, ends = _read_card(card)
    stiffness, _, _ = _assemble(xyz, ends, card["reference_case"]["material"])
    constraint = [
        {"node_id": "1", "dofs": ["X", "Y", "Z"]},
        {"node_id": "37", "dofs": ["Y", "Z"]},
        {"node_id": "6", "dofs": ["Z"]},
    ]
    fixed = _support_rows(constraint, rows)
    _, reduced = _reduce(stiffness, fixed)
    metrics = _inspect_spectrum(reduced)
    metrics.pop("_cholesky", None)
    expected = "mechanism_or_nonpositive_stiffness"
    return {"input": "F1 3-2-1 fixed node rows 1, 37, 6", "expected": expected,
            "actual": metrics["spectral_status"], "metrics": metrics,
            "passed": len(fixed) == 6 and metrics["spectral_status"] == expected}


def _extra_support_fixture():
    card = _reference_fixture()
    with_extra = deepcopy(card)
    with_extra["reference_case"]["supports"].extend(
        {"node_id": node["id"], "dofs": ["Z"]}
        for node in card["node_grid"] if node["layer"] == "upper" and node["j"] == 0 and 0 < node["i"] < 6
    )
    output = validate_kinematics(with_extra)
    expected = "support_dof_mismatch"
    return {"input": "F1 with five additional Z restraints on its upper edge", "expected": expected,
            "actual": output["errors"], "metrics": output["summary"],
            "passed": output["errors"] == [expected]}


def _zero_eigen_fixture():
    spectrum = _inspect_spectrum(np.diag([10.0, 9.0, 0.0, 11.0]))
    spectrum.pop("_cholesky", None)
    expected = "mechanism_or_nonpositive_stiffness"
    return {"input": "diag([10,9,0,11])", "expected": expected, "actual": spectrum["spectral_status"],
            "metrics": spectrum, "passed": spectrum["spectral_status"] == expected
            and spectrum["lambda_min_n_per_m"] == 0.0 and spectrum["lambda_max_n_per_m"] == 11.0}


def fixture_cases():
    return {"B-KIN-01": _mechanism_fixture, "B-KIN-02": _extra_support_fixture, "B-KIN-03": _zero_eigen_fixture}
