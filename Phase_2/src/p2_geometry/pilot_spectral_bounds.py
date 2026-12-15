"""Numerical endpoint certificates for a real symmetric free stiffness matrix.

A small eigenpair residual alone does not identify an extreme root. The two
Rayleigh quotients supply inner bounds. The positive-definiteness checks below
supply outer bounds using a symmetric bandwidth-reducing permutation. This
is a floating-point numerical certificate, not an interval-arithmetic proof.
"""

import math

import numpy as np
from scipy import linalg
from scipy.sparse.csgraph import reverse_cuthill_mckee


# Relative bracket width used in the independent Gate C review §6. It does
# not replace any acceptance threshold or change the eigenproblem.
_BRACKET = 1e-8


def _lower_band(matrix):
    order = reverse_cuthill_mckee(matrix, symmetric_mode=True)
    lower = matrix[order][:, order].tocoo()
    keep = lower.row >= lower.col
    offset = lower.row[keep] - lower.col[keep]
    band = np.zeros((int(offset.max(initial=0)) + 1, matrix.shape[0]), dtype=np.float64, order="F")
    band[offset, lower.col[keep]] = lower.data[keep]
    return band


def _shifted_definiteness(band, shift, sign):
    # sign = +1 checks K - aI and sign = -1 checks bI - K.
    shifted = band.copy(order="F")
    shifted[0] -= shift
    shifted *= sign
    result = {"positive_definite": False, "shift_n_per_m": shift}
    try:
        factor = linalg.cholesky_banded(shifted, lower=True, overwrite_ab=True, check_finite=True)
    except (linalg.LinAlgError, ValueError) as error:
        result["diagnostic"] = str(error)
        return result
    diagonal = factor[0]
    if np.isfinite(factor).all() and np.all(diagonal > 0):
        result.update(positive_definite=True, positive_pivots=int(diagonal.size),
                      smallest_cholesky_diagonal=float(diagonal.min()))
    return result


def screen(low, high):
    """The order and strictness of the two ratios follow work order §4.2."""
    if high <= 0 or low > high or low <= 1e-10 * high:
        return "mechanism_or_nonpositive_stiffness"
    return "spectrum_review_required" if high / low > 1e8 else "pass"


def certify(matrix, pairs):
    """Bracket both spectral ends. Return an explicit unresolved code on ambiguity."""
    (low, x), (high, y) = pairs
    if not 0 < low <= high or not math.isfinite(high):
        raise ValueError("invalid_endpoint_claims")
    band = _lower_band(matrix)
    lower = (1 - _BRACKET) * low
    upper = (1 + _BRACKET) * high
    low_test = _shifted_definiteness(band, lower, +1)
    high_test = _shifted_definiteness(band, upper, -1)
    rq_low = float(x @ (matrix @ x) / (x @ x))
    rq_high = float(y @ (matrix @ y) / (y @ y))
    if not all(math.isfinite(v) for v in (rq_low, rq_high)):
        raise ValueError("nonfinite_rayleigh_quotient")
    # A symmetric band uses the lower triangle. Do not assert an endpoint of
    # a different matrix in the event of asymmetric assembly.
    symmetric = (matrix != matrix.T).nnz == 0
    ok_low = symmetric and low_test["positive_definite"] and lower <= rq_low <= (1 + _BRACKET) * low
    ok_high = symmetric and high_test["positive_definite"] and (1 - _BRACKET) * high <= rq_high <= upper
    evidence = {
        "method": "Rayleigh quotients and two shifted banded Cholesky factorizations",
        "order": "reverse_cuthill_mckee", "half_bandwidth": int(band.shape[0] - 1),
        "dimension": int(band.shape[1]), "exactly_symmetric": bool(symmetric),
        "relative_bracket": _BRACKET,
        "low_shift": low_test, "high_shift": high_test,
        "rayleigh_low_n_per_m": rq_low, "rayleigh_high_n_per_m": rq_high,
        "low_certified": bool(ok_low), "high_certified": bool(ok_high),
    }
    if not ok_low or not ok_high:
        side = "both" if not (ok_low or ok_high) else ("low" if not ok_low else "high")
        evidence["status"] = f"spectrum_{side}_endpoint_unresolved"
        return evidence
    # For diagonal matrices the extrema can be read directly. In particular,
    # exact equality at either decision boundary need not be treated as unknown.
    if band.shape[0] == 1:
        evidence["direct_diagonal_bounds"] = True
        lower = rq_low = float(band[0].min())
        upper = rq_high = float(band[0].max())
    conservative = screen(lower, upper)
    optimistic = screen(rq_low, rq_high)
    claimed = screen(low, high)
    evidence.update(low_interval_n_per_m=[lower, rq_low], high_interval_n_per_m=[rq_high, upper],
                    conservative_status=conservative, optimistic_status=optimistic,
                    status=claimed if conservative == optimistic == claimed else "spectrum_threshold_unresolved")
    return evidence
