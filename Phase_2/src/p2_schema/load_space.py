"""P2.0 local free-DOF novelty checks for a frozen load basis."""

from fractions import Fraction
from functools import partial
from math import isclose, sqrt

import numpy as np
from scipy import linalg

_FORCE_FLOOR_N = 1e-6
_RANK_FACTOR = Fraction(1, 10**10)
_ETA_LIMIT = Fraction(3, 10)
_ETA2_LIMIT = _ETA_LIMIT**2
_BOUNDARY_WINDOW = 1e-12


def _space(columns):
    norms = linalg.norm(columns, axis=0)
    if not np.isfinite(norms).all():
        raise ValueError("Basis column norms must be finite")
    valid = norms > _FORCE_FLOOR_N
    raw_spectrum = linalg.svdvals(columns)
    if not np.isfinite(raw_spectrum).all():
        raise ValueError("Basis singular values must be finite")
    normalized = columns[:, valid] / norms[valid]
    left, spectrum, _ = linalg.svd(normalized, full_matrices=False)
    cutoff_factor = _RANK_FACTOR * max(columns.shape)
    cutoff = float(spectrum[0] * float(cutoff_factor)) if spectrum.size else 0.0
    rank = int(np.count_nonzero(spectrum > cutoff))
    roundoff = np.finfo(float).eps * 32 * max(columns.shape)
    evidence = {
        "row_count": columns.shape[0],
        "column_count": columns.shape[1],
        "original_singular_values_N": raw_spectrum.tolist(),
        "normalized_singular_values": spectrum.tolist(),
        "column_norms_N": norms.tolist(),
        "removed_columns": [
            {"column": int(i), "reason": "at_or_below_force_floor"}
            for i in np.flatnonzero(~valid)
        ],
        "initial_rank": rank,
        "initial_rank_cutoff": cutoff,
        "initial_normalized_singular_values": spectrum.tolist(),
        "initial_singular_value_error_band": float(roundoff * spectrum[0]) if spectrum.size else 0.0,
        "rank_cutoff": cutoff,
        "rank": rank,
        "rank_method": "float64_svd",
        "rank_sensitive": bool(
            spectrum.size and np.any(np.abs(spectrum - cutoff) <= roundoff * spectrum[0])
        ),
    }
    return left[:, :rank], valid, evidence


def _gram(columns, candidate):
    """Dot products of the exact binary numbers stored in FP64."""
    values = np.column_stack((columns, candidate))
    width = values.shape[1]
    result = [[Fraction(0) for _ in range(width)] for _ in range(width)]
    for row in values:
        nonzero = [(i, Fraction(float(row[i]))) for i in np.flatnonzero(row)]
        for index, (i, x) in enumerate(nonzero):
            for j, y in nonzero[index:]:
                result[i][j] += x * y
    for i in range(width):
        for j in range(i):
            result[i][j] = result[j][i]
    return result


def _independent(gram):
    """Choose principal pivots of a positive semidefinite Gram matrix."""
    reduced = [row.copy() for row in gram]
    size = len(gram)
    selected = []
    for i in range(size):
        pivot = reduced[i][i]
        if pivot == 0:
            continue
        if pivot < 0:
            raise ArithmeticError("Negative exact Gram pivot")
        selected.append(i)
        for j in range(i + 1, size):
            for k in range(j, size):
                reduced[j][k] -= reduced[i][j] * reduced[i][k] / pivot
                reduced[k][j] = reduced[j][k]
    return selected


def _solve_exact(matrix, rhs):
    rows = [list(row) + [value] for row, value in zip(matrix, rhs)]
    for i, row in enumerate(rows):
        pivot = row[i]
        rows[i] = [value / pivot for value in row]
        for j, other in enumerate(rows):
            if j != i:
                rows[j] = [a - other[i] * b for a, b in zip(other, rows[i])]
    return [row[-1] for row in rows]


def _exact_residual(gram):
    reference = gram[-1][-1]
    columns = [row[:-1] for row in gram[:-1]]
    independent = _independent(columns)
    rhs = [gram[i][-1] for i in independent]
    coeffs = _solve_exact([[gram[i][j] for j in independent] for i in independent], rhs)
    residual = (reference - sum(x * y for x, y in zip(rhs, coeffs))) / reference
    if not 0 <= residual <= 1:
        raise ArithmeticError("Exact squared residual outside [0, 1]")
    return residual, independent, coeffs


def _raw_qr(columns, b, bnorm):
    orthogonal, triangular, permutation = linalg.qr(columns, mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(triangular))
    lead = float(diagonal[0]) if diagonal.size else 0.0
    guard = lead * float(_RANK_FACTOR * max(columns.shape))
    sensitive = (
        diagonal.size < columns.shape[1] or not diagonal.size or diagonal[-1] <= guard
    )
    diagnostic = {
        "method": "pivoted_qr" if not sensitive else "pivoted_qr_rank_sensitive",
        "permutation": permutation.tolist(),
        "qr_diagonal_N": diagonal.tolist(),
        "qr_guard_N": guard,
        "rank_sensitive": bool(sensitive),
    }
    if sensitive:
        return None, diagnostic
    coeffs = linalg.solve_triangular(triangular, orthogonal.T @ b)
    ordered = np.empty_like(coeffs)
    ordered[permutation] = coeffs
    projected = columns @ ordered
    residual = float(linalg.norm(b - projected) / bnorm)
    orthogonal_projection = orthogonal @ (orthogonal.T @ b)
    diagnostic.update(
        rank=len(ordered),
        coefficients=ordered.tolist(),
        explicit_vs_qr_projection_difference=float(
            linalg.norm(projected - orthogonal_projection) / bnorm
        ),
    )
    return residual, diagnostic


def _two_column_rank(gram, cutoff_factor):
    """Resolve an exact two-vector cutoff using the normalized Gram eigenvalues 1±rho."""
    if cutoff_factor >= 1:
        return 0, None
    relative_cutoff = cutoff_factor**2
    correlation2 = gram[0][1]**2 / (gram[0][0] * gram[1][1])
    margin = (1 - relative_cutoff)**2 - (1 + relative_cutoff)**2 * correlation2
    return 1 + int(margin > 0), str(margin)


def _refine_space(columns, valid, evidence, candidate=None):
    """Refine uncertain rank and residual decisions using the exact binary Gram."""
    from mpmath import mp

    ctx = mp.clone()
    ctx.dps = 84
    kept = columns[:, valid]
    gram = _gram(kept, candidate if candidate is not None else np.zeros(columns.shape[0]))
    size = kept.shape[1]
    cutoff_factor = _RANK_FACTOR * max(columns.shape)

    def as_mp(value):
        return ctx.mpf(value.numerator) / value.denominator

    exact = [[as_mp(cell) for cell in row] for row in gram]
    norms = [ctx.sqrt(exact[i][i]) for i in range(size)]
    normalized = ctx.matrix([
        [exact[i][j] / (norms[i] * norms[j]) for j in range(size)]
        for i in range(size)
    ])
    eigenvalues, vectors = ctx.eigsy(normalized)
    relative_cutoff = as_mp(cutoff_factor)**2
    cutoff = eigenvalues[size - 1] * relative_cutoff
    invariant_error = ctx.norm(normalized - vectors * ctx.diag(eigenvalues) * vectors.T)
    orthogonality_error = ctx.norm(vectors.T * vectors - ctx.eye(size))
    gram_norm = max(ctx.norm(normalized), 1)
    gram_error = 4 * (invariant_error + orthogonality_error * gram_norm + ctx.mpf("1e-70"))
    comparison_error = gram_error * (1 + relative_cutoff)
    ambiguous = [i for i, value in enumerate(eigenvalues) if abs(value - cutoff) <= comparison_error]
    keep = [i for i, value in enumerate(eigenvalues) if value > cutoff]
    rank = len(keep)
    method = "high_precision_normalized_gram"
    diagnostic = {
        "method": method,
        "precision_digits": ctx.dps,
        "initial_rank": evidence["initial_rank"],
        "eigenvalue_cutoff": ctx.nstr(cutoff, 30),
        "eigenvalue_error_bound": ctx.nstr(gram_error, 10),
        "gram_error_bound": ctx.nstr(gram_error, 10),
        "ambiguous_eigenvalue_indices_ascending": ambiguous,
        "eigenvalues_ascending": [ctx.nstr(value, 35) for value in eigenvalues],
    }
    if cutoff_factor >= 1:
        rank = 0
        method = "exact_cutoff_at_or_above_largest"
        keep = []
    elif ambiguous and size == 2:
        rank, margin = _two_column_rank(gram, cutoff_factor)
        method = "exact_two_column_rank"
        keep = list(range(size - rank, size))
        diagnostic["exact_strict_rank_margin"] = margin
    elif ambiguous:
        rank = None
        method = "unresolved_normalized_rank"
        keep = []

    evidence.update(
        rank=rank,
        rank_method=method,
        rank_cutoff=float(ctx.sqrt(max(cutoff, 0))),
        normalized_singular_values=[
            float(ctx.sqrt(max(eigenvalues[i], 0)))
            for i in range(size - 1, size - 1 - min(kept.shape), -1)
        ],
    )
    diagnostic.update(rank=rank, rank_method=method)
    evidence["rank_recheck"] = diagnostic.copy()
    if candidate is None or not keep:
        return None, None, None, diagnostic

    cross = ctx.matrix([exact[i][-1] / norms[i] for i in range(size)])
    coefficients = [
        ctx.fdot(vectors[:, i], cross) / ctx.sqrt(eigenvalues[i])
        for i in reversed(keep)
    ]
    saved_coefficients = [float(value) for value in coefficients]
    exact_ratio, independent, _ = _exact_residual(gram)
    if rank == len(independent):
        diagnostic.update(
            resolution="exact_retained_column_span",
            eta_squared_fraction=str(exact_ratio),
            eta_squared_error_bound="0",
        )
        return sqrt(float(exact_ratio)), exact_ratio >= _ETA2_LIMIT, saved_coefficients, diagnostic

    estimate = 1 - ctx.fsum(value**2 for value in coefficients) / exact[-1][-1]
    gap = eigenvalues[keep[0]] - eigenvalues[keep[0] - 1]
    # Conservative gap and conditioning allowance for the retained projector.
    # A comparison inside the error interval supplies no acceptance decision.
    error = 32 * gram_error * gram_norm / (gap * eigenvalues[keep[0]])
    diagnostic.update(
        eta_squared=ctx.nstr(estimate, 40),
        eta_squared_error_bound=ctx.nstr(error, 10),
        retained_gap=ctx.nstr(gap, 20),
    )
    limit = as_mp(_ETA2_LIMIT)
    eta = float(ctx.sqrt(max(estimate, 0)))
    if abs(estimate - limit) <= error:
        diagnostic["resolution"] = "insufficient_error_separation"
        return eta, None, saved_coefficients, diagnostic
    diagnostic["resolution"] = "separated_from_limit"
    return eta, bool(estimate > limit), saved_coefficients, diagnostic


def _basis_array(columns):
    columns = np.asarray(columns, dtype=np.float64)
    if columns.ndim != 2 or not np.isfinite(columns).all():
        raise ValueError("Expected a finite two-dimensional load basis")
    return columns


def load_rank_diagnostics(columns):
    """Report the authoritative normalized rank for full or free load columns."""
    columns = _basis_array(columns)
    _, valid, evidence = _space(columns)
    if evidence["rank_sensitive"]:
        _refine_space(columns, valid, evidence)
    return evidence


def analyze_projection(full, free, candidate, *, independent_source=None, known_old_combo=False,
                       max_columns=None):
    """Analyze one full nodal load against full and free rows of a fixed basis."""
    full = _basis_array(full)
    free = np.asarray(free)
    candidate = np.asarray(candidate, dtype=np.float64)
    if max_columns is not None and (type(max_columns) is not int or max_columns < 1):
        raise ValueError("max_columns must be a positive integer")
    if max_columns is not None and full.shape[1] > max_columns:
        raise ValueError("Basis exceeds max_columns")
    if independent_source is not None and type(independent_source) is not bool:
        raise ValueError("independent_source must be boolean when declared")
    if type(known_old_combo) is not bool:
        raise ValueError("known_old_combo must be boolean")
    if free.dtype != np.bool_ or free.shape != (full.shape[0],) or candidate.shape != free.shape:
        raise ValueError("Full loads, free-row mask and candidate have inconsistent dimensions")
    if not np.isfinite(candidate).all():
        raise ValueError("Candidate loads must be finite")

    full_diagnostics = load_rank_diagnostics(full)
    a, b = full[free], candidate[free]
    q, valid, free_diagnostics = _space(a)
    bnorm = float(linalg.norm(b))
    if not np.isfinite(bnorm):
        raise ValueError("Candidate force norm must be finite")
    evaluate = bnorm > _FORCE_FLOOR_N and not known_old_combo
    q_coefficients = q.T @ b if evaluate and q.shape[1] else None
    eta = float(linalg.norm(b - q @ q_coefficients) / bnorm) if q_coefficients is not None else None
    q_near = eta is not None and abs(eta - float(_ETA_LIMIT)) < _BOUNDARY_WINDOW
    rank_sensitive = free_diagnostics["rank_sensitive"]
    normalized_recheck = None
    if rank_sensitive or q_near:
        final_eta, eta_pass, final_coefficients, normalized_recheck = _refine_space(
            a, valid, free_diagnostics, b if evaluate else None
        )
    else:
        final_eta = eta
        eta_pass = eta is not None and eta >= float(_ETA_LIMIT)
        final_coefficients = q_coefficients.tolist() if q_coefficients is not None else None

    result = {
        "full": full_diagnostics,
        "free": free_diagnostics,
        "template_count": full.shape[1],
        "max_columns": max_columns,
        "free_rows": int(free.sum()),
        "candidate_norm_free_N": bnorm,
        "eta_limit": float(_ETA_LIMIT),
        "force_floor_N": _FORCE_FLOOR_N,
        "independent_source": independent_source,
        "known_old_combo": known_old_combo,
        "eta": final_eta,
        "eta_raw": None,
        "residual_criterion": None,
        "initial_eta": eta,
        "initial_normalized_projection_coefficients_N": (
            q_coefficients.tolist() if q_coefficients is not None else None
        ),
        "normalized_projection_coefficients_N": final_coefficients,
    }
    if normalized_recheck is not None:
        result["normalized_recheck"] = normalized_recheck
    if full_diagnostics["rank"] is None or free_diagnostics["rank"] is None:
        return dict(result, decision="isolate_unresolved_rank")
    if bnorm <= _FORCE_FLOOR_N:
        return dict(result, decision="candidate_at_or_below_free_force_floor")
    if full.shape[1] == 0:
        return dict(result, decision="empty_basis")
    if free_diagnostics["rank"] == 0:
        return dict(result, decision="zero_effective_rank")
    if known_old_combo:
        return dict(result, decision="known_old_combo")

    eta_raw, raw = _raw_qr(a, b, bnorm)
    raw_pass = eta_raw is not None and eta_raw >= float(_ETA_LIMIT)
    raw_near = eta_raw is not None and abs(eta_raw - float(_ETA_LIMIT)) < max(
        _BOUNDARY_WINDOW, raw["explicit_vs_qr_projection_difference"]
    )
    invariant_suspect = (
        final_eta is not None and eta_raw is not None and eta_raw > final_eta + _BOUNDARY_WINDOW
    )
    if raw["rank_sensitive"] or rank_sensitive or q_near or raw_near or eta_pass != raw_pass or invariant_suspect:
        ratio, columns, coeffs = _exact_residual(_gram(a, b))
        eta_raw = sqrt(float(ratio))
        raw_pass = ratio >= _ETA2_LIMIT
        raw.update(
            method="exact_binary_gram",
            rank=len(columns),
            independent_columns=columns,
            coefficients_fraction=[str(value) for value in coeffs],
            eta_squared_fraction=str(ratio),
            eta_squared_error_bound="0",
        )
    if final_eta is not None and eta_raw > final_eta + _BOUNDARY_WINDOW and normalized_recheck is None:
        final_eta, eta_pass, final_coefficients, normalized_recheck = _refine_space(
            a, valid, free_diagnostics, b
        )
        result.update(
            normalized_recheck=normalized_recheck,
            normalized_projection_coefficients_N=final_coefficients,
        )
    result.update(eta=final_eta, eta_raw=eta_raw, raw=raw)
    if free_diagnostics["rank"] is None:
        return dict(result, decision="isolate_unresolved_rank")
    if eta_pass is None or final_eta is None or eta_raw > final_eta + _BOUNDARY_WINDOW:
        return dict(result, decision="isolate_unresolved_boundary")
    mathematical_novelty = bool(eta_pass and raw_pass)
    result["residual_criterion"] = "outside_basis" if mathematical_novelty else "inside_basis"
    if independent_source is not True:
        return dict(result, decision="source_not_independent")
    return dict(result, decision="novel" if mathematical_novelty else "in_existing_load_space")


def _result(case_id, expected, actual, diagnostics):
    assert actual == expected, f"{case_id}: expected {expected}, got {actual}"
    return {
        "case_id": case_id,
        "expected": expected,
        "actual": actual,
        "status": "pass",
        "eta": diagnostics.get("eta"),
        "eta_raw": diagnostics.get("eta_raw"),
        "full_rank": diagnostics.get("full", {}).get("rank"),
        "free_rank": diagnostics.get("free", {}).get("rank"),
        "detail": diagnostics,
    }


def _unit_case(case_id, t, scale=1.0):
    t = Fraction(t)
    other_squared = 1 - t**2
    candidate = [scale * sqrt(float(other_squared)), scale * float(t)]
    record = analyze_projection(
        [[1.0], [0.0]], [True, True], candidate, independent_source=True
    )
    eta_expected = float(t)
    assert abs(record["eta"] - eta_expected) <= 2e-15
    assert abs(record["eta_raw"] - eta_expected) <= 2e-15
    expected = "novel" if t >= _ETA_LIMIT else "in_existing_load_space"
    actual = record["decision"]
    record["expected_eta_exact"] = str(t)
    record["unit_fixture_scale"] = scale
    record["fixture_input"] = "F=e1; all rows free; b=scale*(sqrt(1-t^2),t)"
    record["symbolic_unit_coordinate_x_squared"] = str(other_squared)
    record["max_absolute_eta_error"] = max(
        abs(record["eta"] - eta_expected), abs(record["eta_raw"] - eta_expected)
    )
    if t == _ETA_LIMIT:
        # This symbolic input and its stored FP64 approximation have distinct bounds.
        symbolic_ratio = t**2 / (other_squared + t**2)
        symbolic_decision = "novel" if symbolic_ratio >= _ETA2_LIMIT else "in_existing_load_space"
        assert symbolic_ratio == _ETA2_LIMIT and symbolic_decision == "novel"
        x_fp, t_fp = map(Fraction, candidate)
        binary_ratio = t_fp**2 / (x_fp**2 + t_fp**2)
        assert binary_ratio < _ETA2_LIMIT
        assert record["raw"]["eta_squared_fraction"] == str(binary_ratio)
        assert record["normalized_recheck"]["eta_squared_fraction"] == str(binary_ratio)
        expected = "in_existing_load_space"
        record["analytic_reference"] = {
            "input": "(sqrt(0.91), 3/10)",
            "decision": symbolic_decision,
            "eta_squared_fraction": str(symbolic_ratio),
        }
        record["binary_input_hex"] = [value.hex() for value in candidate]
        record["binary_eta_squared_margin"] = str(binary_ratio - _ETA2_LIMIT)
    return _result(case_id, expected, actual, record)


def _projection_case(case_id, expected, full, free, candidate, **options):
    options.setdefault("independent_source", True)
    record = analyze_projection(full, free, candidate, **options)
    matrix = np.asarray(full)
    if matrix.size <= 32:
        record["fixture_input"] = {
            "full_basis": matrix.tolist(),
            "full_basis_shape": list(matrix.shape),
            "free_mask": list(map(bool, free)),
            "candidate": np.asarray(candidate).tolist(),
        }
    return _result(case_id, expected, record["decision"], record)


def _support_case():
    full = [[1], [0], [0]]
    candidate = [1, 0, 1]
    free_one = analyze_projection(full, [True, True, False], candidate, independent_source=True)
    free_two = analyze_projection(full, [True, False, True], candidate, independent_source=True)
    assert free_one["eta"] == free_one["eta_raw"] == 0
    assert isclose(free_two["eta"], 1 / sqrt(2), abs_tol=1e-15)
    free_two["first_support"] = free_one
    free_two["fixture_input"] = {
        "F": full,
        "candidate": candidate,
        "free_masks": [[True, True, False], [True, False, True]],
    }
    actual = f'{free_one["decision"]}->{free_two["decision"]}'
    return _result("P2-A-L-07", "in_existing_load_space->novel", actual, free_two)


def _ill_conditioned_case():
    basis = np.zeros((4000, 2))
    basis[0] = [1, 1]
    basis[1, 1] = 1e-12
    candidate = np.zeros(4000)
    candidate[1] = 1
    row = _projection_case(
        "P2-A-L-09", "in_existing_load_space", basis, np.ones(4000, dtype=bool), candidate
    )
    assert row["free_rank"] == 1 and row["eta"] >= 1 - 1e-12 and row["eta_raw"] == 0
    assert row["detail"]["raw"]["rank"] == 2
    row["detail"]["fixture_input"] = "F=[e1,e1+1e-12*e2]; 4000 free rows; b=e2"
    return row


def _null_case(case_id, perturbation, expected):
    full = np.array([[1, 1, 2], [0, 1, 1]])
    before = full @ np.array([3, 2, 1])
    after = full @ (np.array([3, 2, 1]) + perturbation)
    force = after - before
    # Fixed displacement is zero and the one free unit bar has stiffness 1 N/m.
    response = {"u_m": int(force[0]), "N_N": int(force[0]), "R_N": int(-force[1])}
    actual = f'{response["u_m"]}/{response["N_N"]}/{response["R_N"]}'
    result = analyze_projection(full, [True, False], before, independent_source=True)
    result.update(
        fixture_input={
            "F": full.tolist(),
            "coefficient_start": [3, 2, 1],
            "coefficient_increment": perturbation,
            "free_mask": [True, False],
            "bar_stiffness_N_m": 1,
        },
        delta_load_N=force.tolist(),
        delta_response=response,
    )
    return _result(case_id, expected, actual, result)


def _binary_boundary_case():
    row = _projection_case("P2-A-L-16", "novel", np.eye(4, 3), [True] * 4, [9, 3, 1, 3])
    assert row["detail"]["raw"]["eta_squared_fraction"] == "9/100"
    assert row["detail"]["normalized_recheck"]["eta_squared_fraction"] == "9/100"
    return row


def _basis_is_fixed_case():
    row = _projection_case("P2-A-L-17", "novel", [[1], [0]], [True, True], [0, 1])
    assert row["full_rank"] == row["free_rank"] == row["detail"]["template_count"] == 1
    assert row["eta"] == row["eta_raw"] == 1
    return row


def _undeclared_source_case():
    full, free, candidate = [[1], [0]], [True, True], [0, 1]
    record = analyze_projection(full, free, candidate)
    assert record["residual_criterion"] == "outside_basis"
    assert record["eta"] == record["eta_raw"] == 1
    record["fixture_input"] = "F=e1; b=e2; independent_source omitted"
    return _result("P2-A-L-18", "source_not_independent", record["decision"], record)


def _parameter_rejection_case(case_id, expected, full, free, candidate, options, description):
    try:
        analyze_projection(full, free, candidate, **options)
    except ValueError as error:
        actual = str(error)
    else:
        actual = "accepted"
    return _result(case_id, expected, actual, {"fixture_input": description})


def _rank_case(case_id, depth, expected_rank):
    full = [[5e9, 5e9], [depth, -depth], [0, 0]]
    row = _projection_case(case_id, "novel", full, [True, False, True], [0, 0, 1])
    diagnostics = row["detail"]["full"]
    assert row["full_rank"] == expected_rank and row["free_rank"] == 1
    assert diagnostics == load_rank_diagnostics(full)
    if depth == 1.5:
        assert diagnostics["rank_method"] == "exact_two_column_rank"
        assert diagnostics["rank_recheck"]["exact_strict_rank_margin"] == "0"
    return row


def _tiny_raw_column_case():
    row = _projection_case(
        "P2-A-L-23", "in_existing_load_space", [[1, 0], [0, 1e-7]], [True, True], [0, 1]
    )
    detail = row["detail"]
    assert row["free_rank"] == 1 and detail["raw"]["rank"] == 2
    assert row["eta"] == 1 and row["eta_raw"] == 0
    assert detail["free"]["removed_columns"] == [{"column": 1, "reason": "at_or_below_force_floor"}]
    return row


def _truncated_boundary_case(case_id, tail, expected, resolution):
    full = [[5e9, 5e9, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [1.49, -1.49, 0, 0], [0, 0, 0, 0]]
    row = _projection_case(case_id, expected, full, [True] * 5, [9, 3, 1, 0, tail])
    detail = row["detail"]
    assert row["free_rank"] == 3 and detail["raw"]["rank"] == 4
    assert detail["normalized_recheck"]["resolution"] == resolution
    return row


def _ten_column_case():
    full, candidate = np.eye(11, 10), np.eye(11)[-1]
    row = _projection_case("P2-A-L-26", "novel", full, [True] * 11, candidate)
    assert row["full_rank"] == row["free_rank"] == row["detail"]["template_count"] == 10
    row["detail"]["fixture_input"] = "F=I_(11,10); b=e11; all rows free"
    return row


def _free_rank_case():
    full = [[5e9, 5e9], [1.5, -1.5], [0, 0], [0, 0]]
    free = [True, True, True, False]
    row = _projection_case("P2-A-L-28", "novel", full, free, [0, 0, 1, 0])
    detail = row["detail"]
    assert row["free_rank"] == 1 and detail["free"]["rank_method"] == "exact_two_column_rank"
    assert detail["free"] == load_rank_diagnostics(np.asarray(full)[free])
    assert len(detail["normalized_projection_coefficients_N"]) == row["free_rank"]
    assert detail["eta"] == detail["eta_raw"] == 1
    return row


def fixture_cases():
    """Stable fixture inventory. Each call yields one checked measurement row."""
    cases = {
        f"P2-A-L-{index:02d}": partial(_unit_case, f"P2-A-L-{index:02d}", t)
        for index, t in enumerate(("0", ".299", ".300", ".301", "1"), 1)
    }
    cases.update({
        "P2-A-L-06": partial(_unit_case, "P2-A-L-06", ".301", 25),
        "P2-A-L-07": _support_case,
        "P2-A-L-08": partial(
            _projection_case, "P2-A-L-08", "candidate_at_or_below_free_force_floor",
            [[1], [0]], [True, False], [0, 8],
        ),
        "P2-A-L-09": _ill_conditioned_case,
        "P2-A-L-10": partial(
            _projection_case, "P2-A-L-10", "empty_basis",
            np.empty((2, 0)), [True, True], [0, 1],
        ),
        "P2-A-L-11": partial(
            _projection_case, "P2-A-L-11", "zero_effective_rank",
            [[1e-6], [0]], [True, True], [0, 1],
        ),
        "P2-A-L-12": partial(
            _projection_case, "P2-A-L-12", "known_old_combo",
            [[1], [0]], [True, True], [2, 0], known_old_combo=True,
        ),
        "P2-A-L-13": partial(
            _projection_case, "P2-A-L-13", "source_not_independent",
            [[1], [0]], [True, True], [0, 1], independent_source=False,
        ),
        "P2-A-L-14": partial(_null_case, "P2-A-L-14", [1, 1, -1], "0/0/0"),
        "P2-A-L-15": partial(_null_case, "P2-A-L-15", [-1, 1, 0], "0/0/-1"),
        "P2-A-L-16": _binary_boundary_case,
        "P2-A-L-17": _basis_is_fixed_case,
        "P2-A-L-18": _undeclared_source_case,
        "P2-A-L-19": partial(
            _parameter_rejection_case, "P2-A-L-19", "independent_source must be boolean when declared",
            [[1], [0]], [True, True], [0, 1], {"independent_source": "False"},
            "F=e1; b=e2; independent_source is the string False",
        ),
        "P2-A-L-20": partial(_rank_case, "P2-A-L-20", 1.49, 1),
        "P2-A-L-21": partial(_rank_case, "P2-A-L-21", 1.50, 1),
        "P2-A-L-22": partial(_rank_case, "P2-A-L-22", 1.51, 2),
        "P2-A-L-23": _tiny_raw_column_case,
        "P2-A-L-24": partial(
            _truncated_boundary_case, "P2-A-L-24", 3.000000000000005,
            "novel", "separated_from_limit",
        ),
        "P2-A-L-25": partial(
            _truncated_boundary_case, "P2-A-L-25", 3.0,
            "isolate_unresolved_boundary", "insufficient_error_separation",
        ),
        "P2-A-L-26": _ten_column_case,
        "P2-A-L-27": partial(
            _parameter_rejection_case, "P2-A-L-27", "Basis exceeds max_columns",
            np.eye(11, 10), [True] * 11, np.eye(11)[-1], {"max_columns": 8},
            "F=I_(11,10); caller explicitly locks eight columns",
        ),
        "P2-A-L-28": _free_rank_case,
    })
    return cases


def projection_evidence():
    return [measure() for measure in fixture_cases().values()]
