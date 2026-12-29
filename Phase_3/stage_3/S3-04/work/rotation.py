"""S3-04. Assemble K from coordinates in three frames. No file or label access."""
import numpy as np
from scipy.sparse import csr_matrix, diags, eye
from scipy.sparse.linalg import splu
from scipy.special import ndtri

SEED = 326120409
DSTAR = ndtri(.95) + ndtri(.8)
SIG = np.sqrt(2.) * 1.25e-6
TOL = 1e-7


def _peak(y):
    return float(np.max(np.abs(y), initial=0.))


def _scaled(a, ref):
    scale = _peak(ref)
    return _peak(a - ref) / (scale if scale else 1.)


def _frame(dof, R, n):
    """Embed one coefficient per physical DOF into 3n Cartesian coordinates."""
    rows = 3 * (dof[:, None] // 3) + np.arange(3)
    cols = np.repeat(np.arange(len(dof)), 3)
    data = R[:, dof % 3].T.ravel()
    A = csr_matrix((data, (rows.ravel(), cols)), shape=(3*n, len(dof)))
    A.eliminate_zeros()
    return A


def _edges(a, bars):
    d = np.minimum(a - a.min(), a.max() - a)
    return np.min(d[bars], axis=1)


def _scores(norms, rho, k, N):
    c = .1 / (1. - .1 * rho)
    D = norms * (c * np.linalg.norm(N[:, :2], axis=1) / SIG)
    U = c * k * norms[0] ** 2
    S = c * norms[0] * np.linalg.norm(N, axis=1)
    return D, U, S


def _compare(out, ref, got):
    D0, U0, S0 = ref
    D, U, S = got
    for j, label in enumerate(('full', 'z55', 'xyz35')):
        out['D_rel_' + label] = _scaled(D[j], D0[j])
        out['D_flip_' + label] = int(np.sum((D[j] < DSTAR) != (D0[j] < DSTAR)))
    for label, y0, y in [('unw', U0, U), ('five', S0, S)]:
        out[label + '_rel'] = _scaled(y, y0)
        for p in (50, 70, 75, 80, 90):
            s0, s = y0 >= np.percentile(y0, p), y >= np.percentile(y, p)
            out[f'{label}_flip_q{p}'] = int(np.sum(s0 != s))
            out[f'{label}_low_flip_q{p}'] = int(np.sum(
                (s0 & (D0[0] < DSTAR)) != (s & (D[0] < DSTAR))))


def audit(g, x, V, F, z55, xyz35):
    """V in m/N, F in N, measurement indices in the original free array.

    Each member RHS is solved once per frame. The reference is the nominal
    archive with no refitting. Trial-frame bars use their geometric lengths.
    """
    pos, bars = x['xyz_m'], x['connectivity']
    free, fixed = x['free'].astype(int), x['fixed'].astype(int)
    n, m = len(pos), len(bars)
    assert np.array_equal(np.sort(np.r_[free, fixed]), np.arange(3*n))
    assert V.shape == (len(free), m) and F.shape == (len(free), 5)
    assert np.all(np.isfinite(F[:, :2]))
    k0 = (x['E_Pa'] * x['area_m2'] / x['length_m']).reshape(m)
    # If a synthetic column is unavailable, retain the two-load audit. The
    # aggregate with five columns is then explicitly marked unavailable below.
    have = np.isfinite(F).all(axis=0)
    F = F[:, have].copy()
    F0 = x['force'].reshape(2, 3*n).T[free]
    N0 = k0[:, None] * (V.T @ F)
    N0[:, :2] = x['N']
    norms0 = np.array([np.linalg.norm(T, axis=0) for T in (V, V[z55], V[xyz35])])
    reference = _scores(norms0, x['rho'].reshape(m), k0, N0)
    end0 = _edges(pos[:, 0], bars)
    axis0 = (pos[bars[:, 1]] - pos[bars[:, 0]]) / x['length_m'].reshape(-1, 1)
    top = np.unique(bars[x['member_role'] == 'upper_chord'])
    T = np.zeros((3*n, 3))
    T[3*top + 1, 0] = 1.
    for col, axis in ((1, 1), (2, 0)):
        a = pos[:, axis]
        T[3*top[a[top] >= .5*(a.max()+a.min())] + 2, col] = -1.
    T = T[free][:, have[2:]]
    if T.size:
        T *= np.linalg.norm(F0[:, 1]) / np.linalg.norm(T, axis=0)
    base = np.column_stack((F0, T))
    # Rotation of 0.73 radians around (1,2,3), with no Cartesian axis fixed.
    W = np.array([[0., -3., 2.], [3., 0., -1.], [-2., 1., 0.]]) / np.sqrt(14.)
    R1 = np.eye(3) + np.sin(.73)*W + (1.-np.cos(.73)) * (W @ W)
    rng = np.random.default_rng(np.random.SeedSequence([SEED, int(g)]))
    rows = []
    for mode in ('original', 'rotation', 'permutation'):
        R = R1 if mode == 'rotation' else np.eye(3)
        p, q = np.arange(n), np.arange(m)     # old index -> new index
        sign = np.ones(m)
        if mode == 'permutation':
            p, q = rng.permutation(n), rng.permutation(m)
            sign[::2] = -1.                   # also reverse local endpoints
        r = np.empty((n, 3))
        r[p] = pos @ R.T
        b = np.empty_like(bars)
        b[q] = p[bars]
        b[q[sign < 0]] = b[q[sign < 0], ::-1]
        old_to_new = 3*p[free//3] + free%3
        supports = 3*p[fixed//3] + fixed%3
        P = _frame(np.sort(old_to_new), R, n)
        C = _frame(np.sort(supports), R, n)
        # H rows are physical sensor directions in the old readout order.
        H = _frame(old_to_new, R, n).T.tocsr()
        force = np.zeros((3*n, F.shape[1]))
        force[free] = base
        world = np.empty_like(force)
        world.reshape(n, 3, -1)[p] = R @ force.reshape(n, 3, -1)
        rhs_f = P.T @ world
        delta = r[b[:, 1]] - r[b[:, 0]]
        length = np.linalg.norm(delta, axis=1)
        u = delta / length[:, None]
        indices = (3*b[:, :, None] + np.arange(3)).ravel()
        B = csr_matrix((np.c_[-u, u].ravel(), indices, np.arange(0, 6*m+1, 6)),
                       shape=(m, 3*n)) @ P
        k = np.empty(m)
        k[q] = (x['E_Pa'] * x['area_m2']).reshape(m) / length[q]
        K = (B.T @ diags(k) @ B).tocsc()
        lu = splu(K)
        U = lu.solve(rhs_f)
        N = (k[:, None] * (B @ U))[q]
        residual = _scaled(K @ U, rhs_f)
        v_abs = fixed_abs = load_abs = 0.
        norms, rho = np.empty_like(norms0), np.empty(m)
        for i in range(0, m, 128):
            sl = slice(i, min(i + 128, m))
            rhs = B[q[sl]].T.toarray()
            Y = lu.solve(rhs)
            rho[sl] = k[q[sl]] * np.einsum('ij,ij->j', Y, rhs)
            Yworld = P @ Y
            measured = H @ Yworld
            for j, A in enumerate((measured, measured[z55], measured[xyz35])):
                norms[j, sl] = np.linalg.norm(A, axis=0)
            fixed_abs = max(fixed_abs, _peak(C.T @ Yworld))
            v_abs = max(v_abs, _peak(measured - V[:, sl]))
            load_abs = max(load_abs, _peak(k[q[sl], None]*(Y.T @ rhs_f) - N[sl]))
        end = _edges(r @ R[:, 0], b)[q]
        # The transported forces retain membership when nodes lie on a
        # half-plane boundary. Count numerical drift of a naive fresh >= test.
        drift = far = 0
        for j in (0, 1):
            a, ar = pos[:, j], r[p] @ R[:, j]
            offset = a[top] - .5*(a.min()+a.max())
            flipped = (offset >= 0) != (ar[top] >= .5*(ar.min()+ar.max()))
            drift += int(flipped.sum())
            far += int(np.sum(flipped & (np.abs(offset) > 64*np.finfo(float).eps*max(1., _peak(pos)))))
        out = dict(g=int(g), mode=mode, n_nodes=n, members=m, n_free=len(free),
                   seed=SEED if mode == 'permutation' else '', reversed=int((sign < 0).sum()),
                   frame_abs=_peak((P.T @ P - eye(len(free))).data),
                   support_abs=_peak((C.T @ P).data), axis_abs=_peak(sign[:, None]*u[q] @ R - axis0),
                   end_m_abs=_peak(end - end0), end_flip=int(np.sum((end<=1e-6) != (end0<=1e-6))),
                   half_naive_flip=drift, half_off_boundary_flip=far, five_available=bool(have.all()),
                   force_rel=_scaled(H @ world, F), length_rel=_scaled(length[q], x['length_m'].reshape(m)),
                   equilibrium_rel=residual, v_abs_m_N=v_abs, v_rel=v_abs / max(_peak(V), 1e-300),
                   fixed_v_rel=fixed_abs / max(_peak(V), 1e-300), rho_abs=_peak(rho-x['rho'].reshape(m)),
                   axial_fit_abs_N=_peak(N[:, :2] - N0[:, :2]),
                   axial_fit_rel=_scaled(N[:, :2], N0[:, :2]), axial_all_rel=_scaled(N, N0),
                   reciprocity_rel=load_abs / max(_peak(N), 1e-300))
        _compare(out, reference, _scores(norms, rho, k[q], N))
        if not have.all():
            for key in out:
                if key.startswith('five_') and key != 'five_available':
                    out[key] = None
        err = [v for name, v in out.items() if v is not None and
               (name.endswith(('_abs', '_rel')) or name.startswith('D_rel_'))]
        flips = [v for name, v in out.items() if v is not None and 'flip' in name
                 and name != 'half_naive_flip']
        out['ok'] = bool(all(v <= TOL for v in err) and not any(flips))
        rows.append(out)
    return rows
