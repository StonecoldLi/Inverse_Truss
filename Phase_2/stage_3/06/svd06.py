"""06.1A. FP64 projection diagnostics only. No datasets, training or FE solves.

Call fit on one channel or on the three normalized blocks stacked vertically.
The caller supplies (R + Fc) / max(norm(R), floor_R) in the support rows and
must exclude near-zero reference channels before using the over2 indicator.
"""
import numpy as np
from scipy.linalg import qr, svd

EXPONENTS = (10, 12, 14)
TOL = 1.e-9      # absolute tolerance in the normalized squared objective
LINE = .02**2


def _project(a, y, divisor, driver, q=None, cuts=EXPONENTS):
    """Use one thin SVD for all cuts, evaluating residuals in the full row space."""
    left, singular, _ = svd(a, full_matrices=False, check_finite=False,
                            lapack_driver=driver)
    target = y if q is None else q.T @ y
    coeff = left.T @ target
    rank, loss, cache = {}, {}, {}
    for exp in cuts:
        k = int(np.count_nonzero(singular > singular[0] * 10.**(-exp)))
        rank[exp] = k
        if k not in cache:
            proj = left[:, :k] @ coeff[:k]
            if q is not None:
                # For tall matrices the orthogonal complement of Q also contributes.
                proj = q @ proj
            residual = y - proj
            cache[k] = float(residual @ residual / divisor)
        loss[exp] = cache[k]
    if not np.isfinite(list(loss.values())).all():
        raise FloatingPointError('nonfinite projection residual')
    return rank, loss


def fit(A, y, prefix, divisor=1):
    """Return flat fields for one normalized FP64 system, with unmodified raw columns.

    sq12 is the main squared loss. For divisor=3 it bounds only the mean
    of three squared errors for a single common coefficient vector.
    """
    a, b = np.asarray(A, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if a.ndim != 2 or min(a.shape) == 0 or b.shape != (len(a),) or divisor not in (1, 3):
        raise ValueError((prefix, a.shape, b.shape, divisor))
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError((prefix, 'nonfinite input'))

    rank, sq = _project(a, b, divisor, 'gesdd')
    # A[:, permutation] = Q R. Apply the same relative SVD cuts to R,
    # whose singular values agree with the unpermuted A in exact arithmetic.
    q, r, _ = qr(a, mode='economic', pivoting=True, check_finite=False)
    alt_rank, alt_sq = _project(r, b, divisor, 'gesvd', q)

    # Column rescaling is a sensitivity check only. Structural zero columns
    # remain zero. Orthogonality gives ||R[:, j]|| = ||A[:, permutation[j]]||.
    scale = np.linalg.norm(r, axis=0)
    scale[scale == 0.] = 1.
    bal_rank, bal_sq = _project(r / scale, b, divisor, 'gesvd', q, cuts=(12,))

    result = {'cols': a.shape[1]}
    for exp in EXPONENTS:
        result.update({f'rank{exp}': rank[exp], f'sq{exp}': sq[exp],
                       f'alt_rank{exp}': alt_rank[exp], f'alt_sq{exp}': alt_sq[exp]})
    changed = len(set(rank.values())) != 1
    spread = max(sq.values()) - min(sq.values())
    check_diff = max(abs(sq[k] - alt_sq[k]) for k in EXPONENTS)
    bal_diff = abs(sq[12] - bal_sq[12])
    reliable = (not changed and rank == alt_rank and rank[12] == bal_rank[12]
                and max(spread, check_diff, bal_diff) <= TOL)
    checks = [*sq.values(), *alt_sq.values(), bal_sq[12]]
    critical = min(checks) <= LINE + TOL and max(checks) >= LINE - TOL
    result.update(rank_changed=int(changed), spread=spread, check_diff=check_diff,
                  bal_rank12=bal_rank[12], bal_sq12=bal_sq[12], bal_diff=bal_diff,
                  critical=int(critical), reliable=int(reliable),
                  over2=int(reliable and min(checks) > LINE + TOL))
    return {prefix + '_' + k: v for k, v in result.items()}


def self_test():
    """Synthetic tests with known minima, exact ties, dependent and weak columns."""
    a = np.array([[1., 2., 0.], [0., 0., 0.], [1., 2., 0.], [0., 0., 0.]])
    d = fit(a, [1., 2., 1., 3.], 'N')
    assert d['N_rank12'] == 1 and d['N_reliable'] and d['N_over2']
    np.testing.assert_allclose([d['N_sq12'], d['N_alt_sq12'], d['N_bal_sq12']], 13.)
    # A wide reaction matrix admitting the exact shifted target.
    d = fit(a.T, [1., 2., 0.], 'R')
    assert d['R_rank12'] == 1 and d['R_reliable'] and d['R_sq12'] < 1.e-25
    # Independent one-row fits are exact. With a shared coefficient the
    # best constant is 1/3, hence the mean square of residuals is 8/9.
    d = fit(np.ones((3, 1)), [1., 1., -1.], 'J', 3)
    np.testing.assert_allclose([d['J_sq12'], d['J_alt_sq12']], 8./9.)
    assert d['J_reliable'] and d['J_over2']
    d = fit(np.diag([1., 3.e-11, 4.e-13]), [1., 1., 1.], 'u')
    assert [d[f'u_rank{k}'] for k in EXPONENTS] == [1, 2, 3]
    np.testing.assert_allclose([d[f'u_sq{k}'] for k in EXPONENTS], [2., 1., 0.])
    assert d['u_rank_changed'] and not d['u_reliable'] and not d['u_over2']
    d = fit(np.zeros((3, 2)), [.02, 0., 0.], 'R')
    assert d['R_rank12'] == 0 and d['R_critical'] and not d['R_over2']
    # Rescaling can reveal a numerically hidden dimension even when raw ranks agree.
    d = fit(np.diag([1., 1.e-16]), [1., 1.], 'u')
    assert d['u_rank12'] == 1 and d['u_bal_rank12'] == 2 and not d['u_reliable']
    assert not d['u_rank_changed'] and not d['u_over2']
    print('06.1A projection checks passed (synthetic matrices only)')


if __name__ == '__main__':
    self_test()
