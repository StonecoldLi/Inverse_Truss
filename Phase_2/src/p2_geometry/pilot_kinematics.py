"""Independent P2.1-B support, tubular-section and free stiffness checks.

This path reads the exported model. There is no applied load in gate C, hence
no static response or reaction-symmetry case. No penalty springs or shifts.
"""

import hashlib
import json
import math
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy import linalg, sparse
from scipy.sparse import linalg as spla

from .pilot_spectral_bounds import certify, screen


_AXES = "XYZ"
_MATERIAL = {"E_Pa": 2.06e11, "nu": 0.30, "density_kg_m3": 7850.0}
_SECTIONS = {"upper_chord": (0.159, 0.006), "lower_chord": (0.159, 0.006), "web": (0.114, 0.004)}
_SPARSE_SCALES = {"S3", "S4", "S5"}


def _supports(ids, xyz, seat, rows):
    """Locate restraints from bounding coordinates, independently of grid metadata."""
    family, m, n = seat["family"], seat["m"], seat["n"]
    x, y = xyz[:, 0], xyz[:, 1]
    edge_x = (x == x.min()) | (x == x.max())
    edge_y = (y == y.min()) | (y == y.max())
    on_corner = edge_x & edge_y
    mask = np.zeros_like(xyz, dtype=bool)
    if family == "F1":
        mask[on_corner, :] = True
    elif family == "C1":
        mask[edge_y, 1:] = True
        mask[(x == x.min()) & (y == y.min()), 0] = True
    elif family == "C2":
        mask[on_corner, :] = True
        mask[edge_x | edge_y, 2] = True
    else:
        raise ValueError("support_family_unknown")
    expected_count = {"F1": 12, "C1": 4 * (m + 1) + 1, "C2": 2 * (m + n) + 8}[family]
    id_row = {node: index for index, node in enumerate(ids)}
    if (int(mask.sum()) != expected_count or int(on_corner.sum()) != 4 or
            int(edge_x.sum()) != 2 * (n + 1) or int(edge_y.sum()) != 2 * (m + 1)):
        raise ValueError("support_boundary_geometry_mismatch")
    actual = np.zeros_like(mask)
    for row in rows:
        node, axes = row["node_id"], row["dofs"]
        if (node not in id_row or not isinstance(axes, list) or not axes
                or not all(a in ("X", "Y", "Z") for a in axes)):
            raise ValueError("invalid_support_dof")
        index = id_row[node]
        if row["z_m"] != xyz[index, 2]:
            raise ValueError("support_elevation_mismatch")
        if row.get("value_m", 0.0) != 0.0:
            raise ValueError("support_displacement_nonzero")
        for axis in axes:
            col = _AXES.index(axis)
            if actual[index, col]:
                raise ValueError("support_duplicate_dof")
            actual[index, col] = True
    fixed = np.flatnonzero(actual.ravel())
    details = [{"node_id": ids[i], "axis": _AXES[j], "z_m": float(xyz[i, 2]),
                "expected": bool(mask[i, j]), "actual": bool(actual[i, j])}
               for i, j in np.argwhere(actual | mask)]
    return fixed, int((mask != actual).sum()), details


def _section_table(material, sections):
    if any(material.get(k) != v for k, v in _MATERIAL.items()):
        raise ValueError("material_mismatch")
    if set(sections) != set(_SECTIONS):
        raise ValueError("section_mismatch")
    table = {}
    for role, expected in _SECTIONS.items():
        supplied = sections[role]
        outer, t = supplied["outer_diameter_m"], supplied["wall_m"]
        inner = outer - 2 * t
        if (outer, t) != expected or inner <= 0 or t <= 0:
            raise ValueError("section_mismatch")
        area = math.pi * (outer**2 - inner**2) / 4
        if supplied["area_m2"] not in (area, math.pi * t * (outer - t)):
            raise ValueError("section_mismatch")
        table[role] = {"outer_diameter_m": outer, "wall_m": t, "inner_diameter_m": inner,
                       "area_m2": area, "radius_of_gyration_m": math.sqrt(outer**2 + inner**2) / 4,
                       "area_abs_error_m2": abs(area - supplied["area_m2"]), "members": 0}
    return table


def _assemble(record, ids, xyz):
    """Direct compatibility assembly K=HᵀH from member endpoints, H=diag(sqrt(EA/L))B."""
    sections = _section_table(record["material"], record["sections"])
    row = {node: i for i, node in enumerate(ids)}
    members = record["l1"]["members"]
    upper_count = (record["l1"]["surface"]["parameters"]["m"] + 1) * (
        record["l1"]["surface"]["parameters"]["n"] + 1)
    ends = []
    area = []
    for rod in members:
        a, b = rod["ends"]
        upper_ends = int(int(a) <= upper_count) + int(int(b) <= upper_count)
        role = ("lower_chord", "web", "upper_chord")[upper_ends]
        if rod["role"] != role:
            raise ValueError("section_role_mismatch")
        sections[role]["members"] += 1
        area.append(sections[role]["area_m2"])
        ends.append((row[a], row[b]))
    indices = np.asarray(ends, dtype=np.int64)
    a, b = indices.T
    delta = xyz[b] - xyz[a]
    length = np.linalg.norm(delta, axis=1)
    if not np.isfinite(length).all() or np.any(length <= 0):
        raise ValueError("invalid_member_length")
    direction = delta / length[:, None]
    factor = np.sqrt(record["material"]["E_Pa"] * np.array(area) / length)
    data = np.column_stack((-direction, direction)) * factor[:, None]
    cols = 3 * indices[:, :, None] + np.arange(3)
    h = sparse.csr_matrix((data.ravel(), cols.ravel(), np.arange(len(area) + 1) * 6),
                          shape=(len(area), xyz.size))
    stiffness = (h.T @ h).tocsr()
    stiffness.eliminate_zeros()
    stiffness.sort_indices()
    return stiffness, sections, float(length.min()), float(length.max())


def _digest_arrays(*arrays):
    digest = hashlib.sha256()
    for data in arrays:
        digest.update(np.asarray(data, dtype="<f8" if data.dtype.kind == "f" else "<i8").tobytes(order="C"))
    return digest.hexdigest()


def _matrix_id(matrix, free):
    return _digest_arrays(np.array(matrix.shape), matrix.indptr, matrix.indices, matrix.data, free)


def _norm(matrix):
    return float(np.linalg.norm(matrix.data))


def _symmetry(matrix):
    norm = _norm(matrix)
    if not math.isfinite(norm) or norm <= 0:
        raise ValueError("nonfinite_or_zero_stiffness")
    return norm, _norm(matrix - matrix.T) / norm


def _spectrum(matrix, sparse_path, v0=None):
    """Return scalar checks and both extremal vectors in free-DOF order."""
    n = matrix.shape[0]
    norm, symmetry = _symmetry(matrix)
    out = {"stiffness_symmetry_rel": symmetry, "frobenius_n_per_m": norm,
           "method": "eigsh_SA_LA" if sparse_path else "cholesky_eigvalsh",
           "spectrum_review_required": False, "kappa": None}
    evidence = {}

    def finish(status):
        out["spectral_status"] = status
        out["spectrum_review_required"] = status == "spectrum_review_required" or status.endswith("_unresolved")
        return out, evidence

    if not math.isfinite(symmetry) or symmetry > 1e-12:
        return finish("stiffness_not_symmetric")
    if n < 2:
        return finish("insufficient_free_dofs")
    try:
        if sparse_path:
            if (v0 is None or v0.shape != (n,) or not np.isfinite(v0).all()
                    or np.linalg.norm(v0) == 0):
                return finish("invalid_spectral_start")
            params = {"k": 1, "tol": 1e-10, "maxiter": 5000, "ncv": min(80, n)}
            evidence.update(eigsh=params, v0_sha256=_digest_arrays(v0),
                            v0_rule="same initial vector for SA and LA, no spectral shift")
            pairs = []
            for side in ("SA", "LA"):
                values, vectors = spla.eigsh(matrix, which=side, v0=v0.copy(), **params)
                pairs.append((float(values[0]), vectors[:, 0]))
                if not math.isfinite(float(values[0])):
                    return finish("nonfinite_eigenvalue")
                evidence[side] = {"eigenvalue_n_per_m": float(values[0])}
            # An exact zero column gives a null vector, even if the Krylov
            # iteration converged to the smallest *nonzero* eigenpair.
            empty = np.flatnonzero(matrix.getnnz(axis=0) == 0)
            if empty.size:
                null = np.zeros(n)
                null[empty[0]] = 1.
                evidence["zero_column"] = int(empty[0])
                evidence["null_residual_norm"] = float(np.linalg.norm(matrix @ null))
                out["raw_SA_n_per_m"] = pairs[0][0]
                if pairs[0][0] >= 0 and evidence["null_residual_norm"] == 0:
                    pairs[0] = (0.,null)
        else:
            dense = matrix.toarray()
            try:
                linalg.cholesky(dense, lower=True, check_finite=False)
                out["cholesky_ok"] = True
            except linalg.LinAlgError:
                out["cholesky_ok"] = False
            roots = np.linalg.eigvalsh(dense)
            if not np.isfinite(roots).all():
                return finish("nonfinite_eigenvalue")
            pairs = []
            for idx in (0, n - 1):
                _, vectors = linalg.eigh(dense, subset_by_index=(idx, idx), check_finite=False)
                pairs.append((float(roots[idx]), vectors[:, 0]))
            evidence["all_roots_sha256"] = _digest_arrays(roots)
    except (np.linalg.LinAlgError, spla.ArpackError) as exc:
        evidence["solver_error"] = {"kind": type(exc).__name__, "message": str(exc)}
        if sparse_path:
            evidence["solver_error"]["which"] = side
        return finish("eigensolver_nonconvergence")

    low, high = (pair[0] for pair in pairs)
    if not all(math.isfinite(value) for value in (low, high)):
        return finish("nonfinite_eigenvalue")
    out.update(lambda_min_n_per_m=low, lambda_max_n_per_m=high)
    for label, (value, vector) in zip(("min", "max"), pairs, strict=True):
        denom = norm * float(np.linalg.norm(vector))
        if not math.isfinite(denom) or denom <= 0:
            return finish("invalid_eigenvector")
        residual = float(np.linalg.norm(matrix @ vector - value * vector)) / denom
        if not math.isfinite(residual):
            return finish("spectral_residual_exceeded")
        out[f"lambda_{label}_residual"] = residual
        evidence[f"eigenvector_{label}"] = vector.tolist()
    out["max_eigen_residual"] = max(out["lambda_min_residual"], out["lambda_max_residual"])
    if out["max_eigen_residual"] > 1e-9:
        return finish("spectral_residual_exceeded")
    if high > 0:
        out["lambda_min_over_max"] = low / high
    if low <= 0 or low > high or not out.get("cholesky_ok", True):
        return finish("mechanism_or_nonpositive_stiffness")
    if sparse_path and low > 1e-10 * high:
        # Independent inertia check also covers null directions involving
        # several coupled DOFs. No stiffness or eigenpair in the model is modified.
        shift = high * 1e-10
        test = (matrix - sparse.eye(n,format="csr") * shift).tocsc()
        try:
            factor = spla.splu(test,permc_spec="MMD_AT_PLUS_A",diag_pivot_thresh=0.,
                               options={"SymmetricMode":True,"Equil":False})
        except RuntimeError as exc:
            evidence["inertia_error"] = str(exc)
            return finish("inertia_unresolved")
        diagonal = factor.U.diagonal()
        out.update(inertia_floor_n_per_m=shift, positive_pivots=int(np.sum(diagonal>0.)),
                   inertia_dimension=n, symmetric_permutation=bool(np.array_equal(factor.perm_c,factor.perm_r)))
        evidence["pivots_sha256"] = _digest_arrays(diagonal)
        if not out["symmetric_permutation"] or not np.isfinite(diagonal).all():
            return finish("inertia_unresolved")
        if out["positive_pivots"] != n:
            return finish("mechanism_or_nonpositive_stiffness")
    bounds = certify(matrix, pairs)
    evidence["endpoint_bounds"] = bounds
    out.update(low_certified=bounds["low_certified"], high_certified=bounds["high_certified"])
    # The original hard floor takes precedence. Unproven endpoints cannot
    # qualify a design, even when the returned eigenvectors are exact.
    if low <= 1e-10 * high:
        return finish("mechanism_or_nonpositive_stiffness")
    if bounds["status"].endswith("_unresolved"):
        return finish(bounds["status"])
    out["kappa"] = high / low
    return finish(bounds["status"])


def validate(record, seat, rng):
    """Check sample eligibility. A spectrum flag separately holds the gate for manual review."""
    summary = {"spectrum_review_required": False, "kappa": None,
               "reaction_symmetry": "not_applicable_no_load_case_in_C"}
    details = {"seat": seat["seat_id"], "coordinate_units": "m", "stiffness_units": "N/m"}

    def result(code=None):
        return {"passed": code is None, "errors": [code] if code else [],
                "summary": summary, "details": details}

    try:
        g = record["l1"]
        ids = g["node_ids"]
        xyz = np.asarray(g["xyz_m"], dtype=np.float64)
        if (not ids or len(ids) != len(set(ids)) or xyz.shape != (len(ids), 3)
                or not np.isfinite(xyz).all()):
            return result("invalid_node_table")
        if seat["scale"] not in {"S1", "S2", *_SPARSE_SCALES}:
            return result("unknown_stiffness_scale")
        fixed, mismatches, directions = _supports(ids, xyz, seat, record["supports"])
        free = np.setdiff1d(np.arange(xyz.size), fixed)
        summary.update(fixed_dofs=int(fixed.size), free_dofs=int(free.size), dof_mismatch_count=mismatches)
        details.update(supports=directions, geometry_id=g["geometry_id"])
        if mismatches:
            return result("support_dof_mismatch")
        stiffness, tables, min_length, max_length = _assemble(record, ids, xyz)
        full_norm, full_symmetry = _symmetry(stiffness)
        summary.update(full_stiffness_symmetry_rel=full_symmetry, minimum_length_m=min_length,
                       maximum_length_m=max_length, area_max_abs_error_m2=max(
                           t["area_abs_error_m2"] for t in tables.values()))
        if not math.isfinite(full_symmetry) or full_symmetry > 1e-12:
            return result("stiffness_not_symmetric")
        reduced = stiffness[free][:, free].tocsr()
        reduced.sort_indices()
        summary.update(matrix_id=_matrix_id(reduced, free), matrix_nnz=int(reduced.nnz))
        details.update(free_dofs_zero_based=free.tolist(), dof_order="L1 node order, interleaved XYZ",
                       full_frobenius_n_per_m=full_norm, sections=tables,
                       matrix_hash_rule="SHA256 CSR Kff shape, indptr, indices, data and free DOFs, LE int64/float64")
        sparse_path = seat["scale"] in _SPARSE_SCALES
        v0 = rng.standard_normal(len(free)) if sparse_path else None
        metrics, evidence = _spectrum(reduced, sparse_path, v0)
        summary.update(metrics)
        details["spectrum"] = evidence
        if sparse_path:
            details["spectrum"]["initial_vector"] = "PCG64, purpose 9, standard_normal(n_free)"
        if metrics["spectral_status"] not in ("pass", "spectrum_review_required"):
            return result(metrics["spectral_status"])
    except (ValueError, KeyError, TypeError, IndexError) as exc:
        details["exception_type"] = type(exc).__name__
        details["exception"] = str(exc)
        return result(str(exc) if isinstance(exc, ValueError) else "invalid_stiffness_input")
    return result()


def audit_spectrum(record, seat, saved):
    """Rebuild Kff and audit the archived eigenpairs without drawing or solving again."""
    errors = []
    report = {"passed": False, "seat_id": seat["seat_id"], "errors": errors,
              "matrix_match": False, "free_dofs_match": False, "low_certified": False,
              "high_certified": False, "max_residual": None, "bounds": {}}

    def check(condition, name):
        if not condition:
            errors.append(name)

    try:
        g = record["l1"]
        summary = saved["summary"]
        details = saved["details"]
        spectrum = details["spectrum"]
        ids = g["node_ids"]
        xyz = np.asarray(g["xyz_m"], dtype=np.float64)
        if (not ids or len(ids) != len(set(ids)) or xyz.shape != (len(ids), 3)
                or not np.isfinite(xyz).all()):
            raise ValueError("invalid_node_table")
        check(details["seat"] == record["seat_id"] == seat["seat_id"] and
              details["geometry_id"] == g["geometry_id"], "spectral_identity_mismatch")
        check(saved["passed"] is True and saved["errors"] == [], "archived_stiffness_failed")
        fixed, mismatches, directions = _supports(ids, xyz, seat, record["supports"])
        free = np.setdiff1d(np.arange(xyz.size), fixed)
        fixed_ok = (mismatches == summary["dof_mismatch_count"] == 0 and
                    summary["fixed_dofs"] == len(fixed) and directions == details["supports"])
        free_ok = (summary["free_dofs"] == len(free) and details["free_dofs_zero_based"] == free.tolist()
                   and details["dof_order"] == "L1 node order, interleaved XYZ")
        report.update(fixed_dofs=len(fixed), free_dofs=len(free), fixed_dofs_match=bool(fixed_ok),
                      free_dofs_match=bool(free_ok))
        check(fixed_ok, "spectral_support_mismatch")
        check(free_ok, "spectral_free_dofs_mismatch")
        full, tables, _, _ = _assemble(record, ids, xyz)
        check(details["sections"] == tables, "spectral_section_mismatch")
        matrix = full[free][:, free].tocsr()
        matrix.sort_indices()
        matrix_id = _matrix_id(matrix, free)
        norm, symmetry = _symmetry(matrix)
        full_norm, full_symmetry = _symmetry(full)
        matrix_ok = matrix_id == summary["matrix_id"] and matrix.nnz == summary["matrix_nnz"]
        report.update(matrix_id=matrix_id, matrix_match=bool(matrix_ok), stiffness_symmetry_rel=symmetry,
                      full_stiffness_symmetry_rel=full_symmetry, stiffness_frobenius_n_per_m=norm)
        check(matrix_ok, "spectral_matrix_mismatch")
        check(max(symmetry, full_symmetry) <= 1e-12, "stiffness_not_symmetric")
        check(symmetry == summary["stiffness_symmetry_rel"] and
              full_symmetry == summary["full_stiffness_symmetry_rel"] and
              norm == summary["frobenius_n_per_m"] and full_norm == details["full_frobenius_n_per_m"],
              "spectral_norm_mismatch")
        pairs = []
        residuals = []
        for label in ("min", "max"):
            value = float(summary[f"lambda_{label}_n_per_m"])
            v = np.asarray(spectrum[f"eigenvector_{label}"], dtype=np.float64)
            if not math.isfinite(value) or v.shape != (len(free),) or not np.isfinite(v).all():
                raise ValueError("invalid_eigenpair")
            denom = norm * float(np.linalg.norm(v))
            if not math.isfinite(denom) or denom <= 0:
                raise ValueError("invalid_eigenvector")
            residual = float(np.linalg.norm(matrix @ v - value * v)) / denom
            if not math.isfinite(residual):
                raise ValueError("nonfinite_eigen_residual")
            report[f"lambda_{label}_residual"] = residual
            report[f"eigenvector_{label}_sha256"] = _digest_arrays(v)
            check(residual == summary[f"lambda_{label}_residual"], f"archived_{label}_residual_mismatch")
            pairs.append((value, v))
            residuals.append(residual)
        low, high = (item[0] for item in pairs)
        report.update(low=low, high=high, max_residual=max(residuals))
        check(max(residuals) <= 1e-9, "spectral_residual_exceeded")
        check(max(residuals) == summary["max_eigen_residual"], "archived_residual_max_mismatch")
        if not 0 < low <= high:
            raise ValueError("mechanism_or_nonpositive_stiffness")
        report.update(kappa=high/low, lambda_min_over_max=low/high)
        check(low/high == summary["lambda_min_over_max"] and high/low == summary["kappa"],
              "spectral_ratio_mismatch")
        if seat["scale"] in _SPARSE_SCALES:
            check(summary["method"] == "eigsh_SA_LA" and
                  spectrum["SA"]["eigenvalue_n_per_m"] == low and spectrum["LA"]["eigenvalue_n_per_m"] == high and
                  summary["symmetric_permutation"] is True and summary["inertia_floor_n_per_m"] == 1e-10 * high
                  and summary["positive_pivots"] == summary["inertia_dimension"] == len(free),
                  "archived_sparse_check_mismatch")
        else:
            check(seat["scale"] in ("S1", "S2") and summary["method"] == "cholesky_eigvalsh"
                  and summary["cholesky_ok"] is True, "archived_dense_check_mismatch")
        bounds = certify(matrix, pairs)
        report.update(bounds=bounds, low_certified=bounds["low_certified"],
                      high_certified=bounds["high_certified"], spectral_status=bounds["status"])
        check(bounds["status"] in ("pass", "spectrum_review_required"), bounds["status"])
        check(bounds["status"] == screen(low, high) == summary["spectral_status"] and
              summary["spectrum_review_required"] is (bounds["status"] == "spectrum_review_required"),
              "archived_spectral_status_mismatch")
        report["passed"] = not errors
    except (ValueError, KeyError, IndexError, TypeError, OverflowError, ZeroDivisionError) as exc:
        errors.append(str(exc) if isinstance(exc, ValueError) else "invalid_spectral_record")
        report["diagnostic"] = f"{type(exc).__name__}: {exc}"
    return report


# Controls use original card coordinates and connectivity or small algebraic matrices.
# Their fixed analytic initial vectors do not consume any candidate's random stream.
def _card(family="F1"):
    directory = Path(__file__).resolve().parents[2] / "runs/1.2/p2_1a/20261213T225951_96890d9b/cards"
    card = json.loads((directory / family / "geometry.json").read_text(encoding="utf-8"))
    record = {"l1": card["l1"], "material": dict(_MATERIAL), "sections": {}, "supports": []}
    for role, (outer, wall) in _SECTIONS.items():
        record["sections"][role] = dict(outer_diameter_m=outer, wall_m=wall,
                                        area_m2=math.pi * wall * (outer - wall))
    return record


def _support_record(record, restrictions):
    g = record["l1"]
    by_node = dict(zip(g["node_ids"], g["xyz_m"], strict=True))
    record["supports"] = [{"node_id": str(node), "dofs": list(axes), "z_m": by_node[str(node)][2]}
                          for node, axes in restrictions]


def _card_matrix(record, fixed_ids):
    g = record["l1"]
    ids, xyz = g["node_ids"], np.asarray(g["xyz_m"])
    full = _assemble(record, ids, xyz)[0]
    fixed = np.array([3 * ids.index(str(node)) + _AXES.index(axis)
                      for node, axes in fixed_ids for axis in axes])
    free = np.setdiff1d(np.arange(xyz.size), fixed)
    return full[free][:, free], fixed, free


def _measured(expected, metrics, extra=True, **details):
    actual = metrics["spectral_status"]
    return {"expected": expected, "actual": actual, "passed": bool(actual == expected and extra),
            "metrics": metrics, **details}


_FOUR_CORNERS = [(node, "XYZ") for node in (1, 6, 37, 42)]


def _warping():
    record = _card()
    reduced, fixed, free = _card_matrix(record, [(1, "XYZ"), (37, "YZ"), (6, "Z")])
    metrics, _ = _spectrum(reduced, False)
    x, y, z = np.asarray(record["l1"]["xyz_m"]).T
    witness = np.column_stack((-z * (y + 7.5), (1.5 - z) * (x + 9), (x + 9) * (y + 7.5))).ravel() / 270
    residual = float(np.linalg.norm(reduced @ witness[free]) / (_norm(reduced) * np.linalg.norm(witness[free])))
    matches = (len(fixed) == 6 and len(free) == 210 and not witness[fixed].any()
               and witness[3 * record["l1"]["node_ids"].index("42") + 2] == 1.0 and residual <= 1e-9)
    return _measured("mechanism_or_nonpositive_stiffness", metrics, matches,
                     free_dofs=len(free), fixed_dofs=len(fixed), warping_witness_residual=residual)


def _support_fault(mode):
    family = "C1" if mode == "relocated" else "F1"
    record = _card(family)
    seat = {"seat_id": "reference_fixture", "family": family, "scale": "S1", "m": 6, "n": 5}
    expected, restrictions = "support_dof_mismatch", list(_FOUR_CORNERS)
    if mode == "extra":
        restrictions += [(node, "Z") for node in (7, 13, 19, 25, 31)]
    elif mode == "relocated":
        # Replace the sole X lock at grid (0,0) with an X lock at (6,0).
        restrictions = [(node, "XYZ" if node == 37 else "YZ")
                        for i in range(7) for node in (6 * i + 1, 6 * i + 6)]
    elif mode == "section":
        expected = "section_mismatch"
        record["sections"]["web"] = record["sections"]["upper_chord"].copy()
    _support_record(record, restrictions)
    outcome = validate(record, seat, None)
    mismatch = {"extra": 5, "relocated": 2, "section": 0}[mode]
    actual = next(iter(outcome["errors"]), "pass")
    return {"expected": expected, "actual": actual, "metrics": outcome["summary"],
            "passed": outcome["errors"] == [expected] and outcome["summary"]["dof_mismatch_count"] == mismatch}


def _dense_sparse():
    reduced, _, free = _card_matrix(_card(), _FOUR_CORNERS)
    dense, _ = _spectrum(reduced, False)
    # A deterministic, non-mirror-symmetric start on a card with known nonzero extrema.
    v0 = np.cos(np.arange(len(free)) * math.sqrt(2.0))
    iterative, _ = _spectrum(reduced, True, v0)
    err = max(abs(iterative[k] / dense[k] - 1) for k in ("lambda_min_n_per_m", "lambda_max_n_per_m"))
    return _measured("pass", iterative, dense["spectral_status"] == "pass" and err <= 1e-9,
                     dense_metrics=dense, extreme_root_relative_difference=err)


def _small(mode):
    if mode == "singular":
        mat = sparse.diags(np.r_[0.0, np.arange(10.0, 105.0)], format="csr")
        metrics, evidence = _spectrum(mat, True, np.linspace(1.0, 2.0, mat.shape[0]))
        # Force two valid positive eigenpairs while omitting the coupled null vector (1,1,0,0).
        coupled = sparse.csr_matrix([[1.,-1.,0,0],[-1.,1.,0,0],[0,0,10.,0],[0,0,0,104.]])
        with patch.object(spla, "eigsh", side_effect=[(np.array([10.]), np.eye(4)[:,2:3]),
                                                       (np.array([104.]), np.eye(4)[:,3:4])]):
            omitted, _ = _spectrum(coupled,True,np.ones(4))
        return _measured("mechanism_or_nonpositive_stiffness", metrics,
                         abs(metrics["lambda_min_n_per_m"]) <= 1e-10 * 104 and
                         abs(metrics["lambda_max_n_per_m"] / 104 - 1) <= 1e-9 and
                         omitted["spectral_status"]=="mechanism_or_nonpositive_stiffness" and
                         omitted["positive_pivots"]==3, evidence=evidence, coupled_zero=omitted)
    if mode == "asymmetric":
        metrics, _ = _spectrum(sparse.csr_matrix([[3., 1.], [0., 2.]]), False)
        return _measured("stiffness_not_symmetric", metrics, "cholesky_ok" not in metrics)
    if mode in ("nonconvergence", "vector"):
        mat = sparse.diags(np.arange(1., 5.), format="csr")
        if mode == "nonconvergence":
            injection = spla.ArpackNoConvergence("offline fixture", np.empty(0), np.empty((4, 0)))
            expected = "eigensolver_nonconvergence"
        else:
            injection = [(np.array([1.]), np.eye(4)[:, 3:4]), (np.array([4.]), np.eye(4)[:, :1])]
            expected = "spectral_residual_exceeded"
        with patch.object(spla, "eigsh", side_effect=injection) as solver:
            metrics, evidence = _spectrum(mat, True, np.ones(4))
        sides = [item.kwargs["which"] for item in solver.call_args_list]
        return _measured(expected, metrics, sides == (["SA"] if mode == "nonconvergence" else ["SA", "LA"]),
                         solver_calls=sides, evidence=evidence)
    high, expected = {
        "ratio": (1e10, "mechanism_or_nonpositive_stiffness"),
        "review": (2e8, "spectrum_review_required"), "equality": (1e8, "pass"),
    }[mode]
    metrics, _ = _spectrum(sparse.diags([1., high], format="csr"), False)
    return _measured(expected, metrics, metrics["spectrum_review_required"] == (mode == "review"))


def _endpoint_fixture(side, recompute=False):
    # B5: both injected residuals vanish, even at the missing end.
    diagonal = [1e-9, 1., 2., 4.] if side == "low" else [1., 2., 3., 1e11]
    mat = sparse.diags(diagonal, format="csr")
    if recompute:
        # Solve the same tiny matrix separately by the dense path. The
        # production sparse solver never substitutes a different algorithm.
        metrics, evidence = _spectrum(mat, False)
        expected = "spectrum_review_required" if side == "low" else "mechanism_or_nonpositive_stiffness"
        matched = (metrics["lambda_min_n_per_m"] == diagonal[0] and
                   metrics["lambda_max_n_per_m"] == diagonal[-1] and
                   metrics["spectrum_review_required"] is (side == "low") and
                   metrics["low_certified"] and metrics["high_certified"] and
                   evidence["endpoint_bounds"]["status"] == expected)
    else:
        indices = (1, 3) if side == "low" else (0, 2)
        injection = [(np.array([diagonal[i]]), np.eye(4)[:, i:i+1]) for i in indices]
        with patch.object(spla, "eigsh", side_effect=injection) as solver:
            metrics, evidence = _spectrum(mat, True, np.ones(4))
        expected = f"spectrum_{side}_endpoint_unresolved"
        matched = ([call.kwargs["which"] for call in solver.call_args_list] == ["SA", "LA"] and
                   metrics["max_eigen_residual"] == 0 and metrics["positive_pivots"] == 4 and
                   metrics["spectrum_review_required"] and
                   metrics["low_certified"] is (side != "low") and metrics["high_certified"] is (side != "high"))
    return _measured(expected, metrics, matched, evidence=evidence, diagonal=diagonal,
                     branch="dense_recomputation" if recompute else "sparse_omitted_" + side)


def fixture_cases():
    return {
        "C-KIN-01": _warping,
        "C-KIN-02": lambda: _support_fault("extra"),
        "C-KIN-03": lambda: _small("singular"),
        "C-KIN-04": _dense_sparse,
        "C-KIN-05": lambda: _small("nonconvergence"),
        "C-KIN-06": lambda: _small("asymmetric"),
        "C-KIN-07": lambda: _small("ratio"),
        "C-KIN-08": lambda: _small("review"),
        "C-KIN-09": lambda: _small("equality"),
        "C-KIN-10": lambda: _support_fault("relocated"),
        "C-KIN-11": lambda: _support_fault("section"),
        "C-KIN-12": lambda: _small("vector"),
        "C-KIN-13": lambda: _endpoint_fixture("low"),
        "C-KIN-14": lambda: _endpoint_fixture("high"),
        "C-KIN-15": lambda: _endpoint_fixture("low", recompute=True),
        "C-KIN-16": lambda: _endpoint_fixture("high", recompute=True),
    }
