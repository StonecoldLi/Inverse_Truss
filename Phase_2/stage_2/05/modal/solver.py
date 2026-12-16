"""FP64 3D pin-jointed bars, zero rigid supports. No loads, labels or disk reads."""

from dataclasses import dataclass, replace
from hashlib import sha256
from functools import cached_property
import numpy as np
from scipy import linalg, sparse as sp
from scipy.sparse import linalg as sl

NOMINAL_KEYS = ("xyz_m", "connectivity", "node_ids", "member_ids", "fixed",
                "free", "area_m2", "E_Pa", "density_kg_m3", "length_m",
                "ball_mass_kg", "other_mass_kg")
GAP = 1e-3


def require(test, message):
    if not test:
        raise ValueError(message)


def _model_key(x):
    """Bind the nominal arrays, including the physical IDs and the equation order."""
    h = sha256()
    for key in NOMINAL_KEYS:
        a = np.asarray(x[key])
        if key in ("node_ids", "member_ids"):
            a = a.astype(str)
        h.update(str((key, a.shape, a.dtype.str)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def principal_angle(U, V, M):
    """Largest principal angle in the reference mass metric."""
    def frame(A):
        R = np.linalg.cholesky(A.T @ (M @ A))
        return np.linalg.solve(R, A.T).T
    X, Y = frame(U), frame(V)
    s = np.linalg.svd(X.T @ (M @ Y), compute_uv=False)
    return float(np.arccos(np.clip(s.min(), 0., 1.)))


def _array(x, key, shape, integer=False):
    a = np.asarray(x[key])
    require(a.shape == shape and a.dtype.kind in ("iu" if integer else "iuf")
            and np.isfinite(a).all(), "invalid nominal " + key)
    return a.astype(np.int64 if integer else np.float64, copy=True)


def _assemble(x, member_id, mechanism, d):
    require(mechanism in ("M", "A", "G"), "expected M, A or G (healthy d=0)")
    require(type(d) is not bool and isinstance(d, (int, float, np.integer, np.floating))
            and 0 <= d < 1, "invalid loss")
    n, e = len(x["node_ids"]), len(x["member_ids"])
    for key, size in (("node_ids", n), ("member_ids", e)):
        ids = np.asarray(x[key]).astype(str)
        require(ids.shape == (size,) and size > 0 and len(set(ids)) == size
                and "" not in ids, "invalid " + key)
    indices = np.flatnonzero(ids == str(member_id))
    require(indices.size == 1, "unknown member ID")
    target = indices[0]
    xyz = _array(x, "xyz_m", (n, 3))
    bars = _array(x, "connectivity", (e, 2), True)
    require(bars.min() >= 0 and bars.max() < n and
            len(np.unique(np.sort(bars, axis=1), axis=0)) == e, "connectivity")
    fixed, free = (_array(x, k, (len(x[k]),), True) for k in ("fixed", "free"))
    require(np.array_equal(np.sort(np.r_[fixed, free]), np.arange(3*n))
            and len(free) >= 8 and len(fixed) >= 6, "support partition")
    area, young, rho, ref = (_array(x, k, (e,)) for k in
                             ("area_m2", "E_Pa", "density_kg_m3", "length_m"))
    ball, other = (_array(x, k, (n,)) for k in ("ball_mass_kg", "other_mass_kg"))
    i, j = bars.T
    delta = xyz[j] - xyz[i]
    length = np.linalg.norm(delta, axis=1)
    require(min(area.min(), rho.min(), young.min(), length.min()) > 0
            and min(ball.min(), other.min()) >= 0
            and np.allclose(length, ref, atol=0, rtol=1e-12), "geometry or property")
    direction = delta / length[:, None]
    dofs = (3*bars[:, :, None] + np.arange(3)).reshape(e, 6)
    B = sp.csr_matrix((np.c_[-direction, direction].ravel(), dofs.ravel(),
                       np.arange(e+1)*6), shape=(e, 3*n))[:, free]
    k, m = young*area/length, rho*area*length
    dk = -k[target]
    dm = -m[target] if mechanism in ("A", "G") else 0.
    k[target] *= 1-d
    if mechanism in ("A", "G"):
        m[target] *= 1-d
    K = (B.T @ sp.diags(k) @ B).tocsc()
    b = B.getrow(target)
    dK = (dk * (b.T @ b)).tocsc()

    def consistent(u, v, weights, nodal):
        node = sp.coo_matrix((np.r_[2*weights, weights, weights, 2*weights]/6,
                              (np.r_[u, u, v, v], np.r_[u, v, u, v])), shape=(n, n))
        return sp.kron(node.tocsr()+sp.diags(nodal), sp.eye(3), format="csr")

    M = consistent(i, j, m, ball+other)
    dM = consistent(i[[target]], j[[target]], np.array([dm]), np.zeros(n))
    mass = float(m.sum() + ball.sum() + other.sum())
    rigid = np.tile(np.eye(3), (n, 1))
    translated = rigid.T @ (M @ rigid)
    require(np.max(abs(translated-mass*np.eye(3))) <= 1e-12*mass
            and np.allclose(rigid.T @ (dM @ rigid), dm*np.eye(3), atol=1e-12, rtol=1e-12),
            "rigid translation mass")
    return (K, M[free][:, free].tocsc(), dK, dM[free][:, free].tocsc(), free,
            mass, float(dm), translated.diagonal(), B, k)


def _check_stiffness(K):
    n = K.shape[0]
    norm = sl.norm(K)
    require(norm > 0 and sl.norm(K-K.T) <= 1e-12*norm, "stiffness symmetry")
    if n <= 512:
        a = K.toarray()
        linalg.cholesky(a)
        lo, hi = linalg.eigvalsh(a)[[0, -1]]
    else:
        def extreme(which):
            w, v = sl.eigsh(K, k=1, which=which, tol=1e-10, maxiter=5000,
                            v0=np.random.default_rng(9).standard_normal(n))
            require(np.linalg.norm(K @ v-w*v) <= 1e-9*norm, "extreme root")
            return w[0]
        lo, hi = extreme("SA"), extreme("LA")
    require(lo > 1e-10*hi and hi/lo <= 1e8, "nonpositive or ill-conditioned Kff")
    return float(hi/lo)


def clusters(f, dimension):
    """Half-open primary blocks. None asks the eigensolver for more roots."""
    f = np.asarray(f)
    require(f.ndim == 1 and 8 <= len(f) <= dimension and np.isfinite(f).all()
            and f.min() > 0 and np.all(np.diff(f) >= 0), "invalid modal roots")
    begin, groups = 0, []
    cuts = list(np.flatnonzero(np.diff(f)/f[:-1] >= GAP)+1)
    if len(f) == dimension:
        cuts.append(dimension)
    for end in cuts:
        groups.append((begin, int(end)))
        if end >= 8:
            return tuple(groups)
        begin = int(end)
    return None


def _eigen(K, M, B=None, k=None):
    n = K.shape[0]
    require(sl.norm(M-M.T) <= 1e-12*sl.norm(M) and np.all(M.diagonal() > 0),
            "invalid mass")
    count = 12
    while True:
        if n <= 512 or count >= n:
            w, U = linalg.eigh(K.toarray(), M.toarray())
        else:
            w, U = sl.eigsh(K, M=M, k=count, sigma=0., which="LM", tol=0.,
                             v0=np.random.default_rng(9).standard_normal(n))
        require(w.min() > 0, "nonpositive mode")
        U /= np.sqrt((U*(M @ U)).sum(axis=0))
        # Estimate Rayleigh numerators in element coordinates to avoid cancellation.
        if B is not None:
            numer = np.ascontiguousarray((k[:, None]*(B @ U)**2).T)
            denom = np.ascontiguousarray((U*(M @ U)).T)
            w = numer.sum(axis=1)/denom.sum(axis=1)
        order = np.argsort(w)
        w, U = w[order], U[:, order]
        f = np.sqrt(w)/(2*np.pi)
        groups = clusters(f, n)
        if groups is not None:
            break
        count *= 2
    stop = min(n, groups[-1][1]+1)
    U = U[:, :stop].copy()
    U *= np.sign(U[np.argmax(np.abs(U), axis=0), np.arange(stop)])
    return w[:stop], f[:stop], U, groups


def quality(K, M, w, U):
    ku, mu = K @ U, M @ U
    numer = np.linalg.norm(ku-mu*w, axis=0)
    denom = np.linalg.norm(ku, axis=0) + np.abs(w)*np.linalg.norm(mu, axis=0)
    residual = np.max(numer / np.maximum(denom, 1e-30))
    orth = np.max(np.abs(U.T @ mu - np.eye(len(w))))
    require(residual <= 1e-6 and orth <= 1e-8 and w.min() > 0, "modal residual or mass")
    return float(residual), float(orth)


@dataclass(frozen=True)
class Tangent:
    dlam: float
    df_Hz: float
    dU: np.ndarray  # Parallel frame for a block, only simple columns are shape derivatives.
    residual: float
    norm_error: float


def block_tangent(K, M, dK, dM, U):
    """Differentiate an isolated invariant subspace in the moving mass metric."""
    n, size = U.shape
    # Diagonalize within the supplied frame, including after arbitrary rotations.
    small = U.T @ (K @ U)
    lam, Q = np.linalg.eigh((small+small.T)/2)
    V = U @ Q
    mv, dmv = M @ V, dM @ V
    forcing = dK @ V - dmv*lam
    dlam = np.sum(V*forcing, axis=0)
    gauge = -.5*(V.T @ dmv)
    scale, weight = np.max(K.diagonal()), np.linalg.norm(mv)
    border = sp.csc_matrix(mv/weight)
    dV = np.empty_like(V)
    for a, root in enumerate(lam):
        system = sp.bmat([[(K-root*M)/scale, border], [border.T, None]], format="csc")
        rhs = np.r_[-forcing[:, a]/scale, gauge[:, a]/weight]
        dV[:, a] = sl.splu(system).solve(rhs)[:n]
    kd, md = K @ dV, (M @ dV)*lam
    # The remaining term lives in span(M V). Its diagonal is lambda' for a simple root.
    reduced = V.T @ forcing + (lam[:, None]-lam[None, :])*gauge
    residual = kd-md+forcing-mv @ reduced
    den = sum(np.linalg.norm(q) for q in (kd, md, forcing))
    err = np.linalg.norm(residual)/max(den, 1e-30)
    orth = np.max(np.abs(mv.T @ dV+dV.T @ mv+V.T @ dmv))
    require(err <= 1e-7 and orth <= 1e-8, "modal tangent residual or mass gauge")
    return Tangent(float(dlam.mean()), float(np.mean(dlam/(4*np.pi*np.sqrt(lam)))),
                   dV @ Q.T, float(err), float(orth))


@dataclass(frozen=True)
class Modes:
    member_id: str
    mechanism: str
    d: float
    free: np.ndarray
    Kff: sp.csc_matrix
    Mff: sp.csc_matrix
    dKff: sp.csc_matrix
    dMff: sp.csc_matrix
    total_kg: float
    dmass_kg: float
    translated_kg: np.ndarray
    lam: np.ndarray
    f_Hz: np.ndarray
    phi: np.ndarray
    groups: tuple
    condition: float
    residual: float
    orth_error: float
    nominal_key: str

    def aligned_to(self, reference):
        """Return a new candidate oriented to a fixed local reference, before masking.

        The full signed modal frame drives both values and derivatives. Cluster
        frames stay unpaired: only their invariant projection is observable.
        """
        require(isinstance(reference, Modes) and self.nominal_key == reference.nominal_key
                and self.member_id == reference.member_id and self.mechanism == reference.mechanism
                and np.array_equal(self.free, reference.free), "different modal model or parameter")
        n = len(self.free)
        for r in (reference, self):
            require(r.groups == reference.groups == clusters(r.f_Hz, n)
                    and len(r.lam) == len(r.f_Hz) == min(n, r.groups[-1][1]+1)
                    and r.phi.shape == (n, len(r.f_Hz)) and np.isfinite(r.phi).all(),
                    "different or truncated modal blocks")
        M = reference.Mff
        phi = self.phi.copy()
        for a, b in self.groups:
            U, V = reference.phi[:, a:b], phi[:, a:b]
            if b-a == 1:
                u, v = U[:, 0], V[:, 0]
                mv = M @ v
                cross = u @ mv
                denom = (u @ (M @ u)) * (v @ mv)
                require(denom > 0 and cross**2 / denom >= .99, "modal MAC below 0.99")
                if cross < 0:
                    phi[:, a] *= -1
            else:
                require(principal_angle(U, V, M) <= 1e-3, "incompatible modal subspace")
        # replace creates a fresh tangent cache, even if self.tangent was used earlier.
        return replace(self, phi=phi)

    @cached_property
    def tangent(self):
        return tuple(block_tangent(self.Kff, self.Mff, self.dKff, self.dMff, self.phi[:, a:b])
                     for a, b in self.groups)

    def _rows(self, dofs):
        if dofs is None:
            return np.arange(len(self.free))
        ids = np.asarray(dofs)
        require(ids.ndim == 1 and ids.dtype.kind in "iu" and 0 < len(set(ids)) == len(ids)
                and np.isin(ids, self.free).all(), "expected unique free global DOFs")
        lookup = {key: i for i, key in enumerate(self.free)}
        return np.array([lookup[key] for key in ids])

    def _outputs(self, dofs, derivative):
        rows = self._rows(dofs)
        data = []
        for i, (a, b) in enumerate(self.groups):
            U = self.phi[:, a:b]
            if derivative:
                t = self.tangent[i]
                data.extend((t.dlam, t.df_Hz))
                response = t.dU[rows]
            else:
                data.extend((self.lam[a:b].mean(), self.f_Hz[a:b].mean()))
                response = U[rows]
            if b-a > 1:
                # P = U U^T M, restricted only after the full-frame multiplication.
                response = response @ (self.Mff @ U)[rows].T
                if derivative:
                    response += U[rows] @ (self.Mff @ t.dU + self.dMff @ U)[rows].T
            data.extend(response.ravel())
        return np.asarray(data)

    def observe(self, dofs=None):
        """Per block: mean lambda, mean Hz, signed shape or P. Use aligned_to for differences."""
        return self._outputs(dofs, False)

    def jvp(self, v=1., dofs=None):
        require(np.asarray(v).shape == () and np.isfinite(v), "one finite direction")
        return self._outputs(dofs, True)*float(v)

    def vjp(self, z, dofs=None):
        """Single-parameter transpose from the cached analytic column."""
        column = self._outputs(dofs, True)
        z = np.asarray(z, dtype=float)
        require(z.shape == column.shape and np.isfinite(z).all(), "observation weights")
        return float(z @ column)


def solve_modal(x, member_id, mechanism, d):
    """Healthy nominal SI dictionary + one candidate. d=0 keeps its mechanism for derivatives."""
    K, M, dK, dM, free, mass, dm, translated, B, k = _assemble(x, member_id, mechanism, d)
    condition = _check_stiffness(K)
    w, f, U, groups = _eigen(K, M, B, k)
    residual, orth = quality(K, M, w, U)
    return Modes(str(member_id), mechanism, float(d), free, K, M, dK, dM, mass, dm,
                 translated, w, f, U, groups, condition, residual, orth, _model_key(x))
