"""Stage 05. CPU FP64 candidate maps of (k=EA/L, F_full) and their own derivatives.

The caller supplies nominal geometry, candidate stiffness and a complete SI load.
In particular for mechanism G the caller composes dF/dd on both the JVP and VJP
paths. No state archive, scoring data, or model selection takes place here.
"""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import torch


_TRAIN = Path(__file__).resolve().parents[1] / "03"
_NETWORKS = ("0a", "0b", "1a", "1b")
_ITERATIONS = ("Classic20", "Arm2_20")
_DT = torch.float64


def _check(valid, message):
    if not valid:
        raise ValueError(message)


def _constant(a, dtype=_DT):
    return torch.tensor(np.asarray(a), dtype=dtype, device="cpu")


def _vector(a, n, key):
    a = np.asarray(a)
    _check(a.shape == (n,) and a.dtype.kind in "iuf" and np.isfinite(a).all(), key)
    return _constant(a)


def _export(tensors):
    answer = tuple(t.detach().numpy().copy() for t in tensors)
    if not all(np.isfinite(v).all() for v in answer):
        raise FloatingPointError("nonfinite candidate result")
    return answer


@lru_cache(maxsize=12)
def _weights(network, seed):
    """One frozen P/130 development-best checkpoint per arm and seed."""
    _check(network in _NETWORKS and seed in (11, 29, 47), "arm or seed")
    run = f"{network}P_130_{seed}"
    base = _TRAIN / "runs" / run
    info = json.loads((base / "done.json").read_bytes())
    data = (base / "weights.npz").read_bytes()
    best = info["beststep"]
    _check(info["id"] == run and 0 < best <= info["step"] and best % 100 == 0
           and sha256((_TRAIN / "plan.json").read_bytes()).hexdigest() == info["plan"]
           and sha256(data).hexdigest() == info["weights_sha"], "checkpoint integrity")
    with np.load(BytesIO(data), allow_pickle=False) as f:
        n = 5 if network == "0a" else 3
        _check(set(f.files) == {f"w{i}" for i in range(n)}, "weight keys")
        weights = tuple(_constant(f[f"w{i}"][best // 100 - 1]) for i in range(n))
    return weights, run, best, info["weights_sha"]


class _Geometry:
    """Fixed three-translation truss. Scatter to node ends keeps original row order."""

    def __init__(self, x):
        p, bars = np.asarray(x["xyz_m"]), np.asarray(x["connectivity"])
        f, c = np.asarray(x["free"]), np.asarray(x["fixed"])
        n, m = len(p), len(bars)
        _check(p.shape == (n, 3) and np.isfinite(p).all(), "xyz_m")
        _check(bars.shape == (m, 2) and bars.dtype.kind in "iu"
               and 0 <= bars.min() and bars.max() < n, "connectivity")
        _check(f.ndim == c.ndim == 1 and f.dtype.kind in "iu" and c.dtype.kind in "iu"
               and np.array_equal(np.sort(np.r_[f, c]), np.arange(3 * n)), "support partition")
        i, j = bars.T
        dr = p[j] - p[i]
        length = np.linalg.norm(dr, axis=1)
        _check(np.all(length > 0) and np.shape(x["length_m"]) == (m,)
               and np.allclose(length, x["length_m"], atol=1e-12, rtol=0), "length_m")
        self.n, self.m = n, m
        self.i, self.j, self.f, self.c = (_constant(v, torch.long) for v in (i, j, f, c))
        self.e = _constant(dr / length[:, None])

    def full(self, uf):
        return uf.new_zeros(3 * self.n).index_copy(0, self.f, uf).reshape(-1, 3)

    def ends(self, vi, vj):
        return (vi.new_zeros((self.n, vi.shape[1]))
                .index_add(0, self.i, vi).index_add(0, self.j, vj))

    def forces(self, k, u):
        v = self.full(u)
        axial = k * ((v[self.j] - v[self.i]) * self.e).sum(dim=1)
        end = axial[:, None] * self.e
        return axial, self.ends(-end, end).flatten()

    def initial(self, x, k, F, W):
        """03 graph/code/predict. Recompute all k-dependent features in Torch."""
        n, m = self.n, self.m
        i, j = self.i, self.j
        p, bars = np.asarray(x["xyz_m"]), np.asarray(x["connectivity"])
        role, l = np.asarray(x["member_role"]), np.asarray(x["length_m"])
        E, A = np.asarray(x["E_Pa"]), np.asarray(x["area_m2"])
        _check(E.shape == A.shape == role.shape == (m,) and np.all(E > 0) and np.all(A > 0)
               and np.array_equal(E, x["H__E"]) and np.array_equal(A, x["H__A"]),
               "nominal E, A or roles")
        span = np.ptp(p, axis=0)
        L = max(span[:2])
        top = np.zeros(n, bool)
        top[bars[role == "upper_chord"]] = True
        support = np.zeros(3 * n)
        support[x["fixed"]] = 1
        support = support.reshape(n, 3)
        sx, _, sz = support.sum(0)
        degree = np.bincount(bars.ravel(), minlength=n)
        _check(sz and min(span[:2]) > 0 and degree.min() > 0 and top.any() and not top.all(),
               "unsupported truss geometry")
        kind = np.array([sz == 4, sx == 1, sz > 4 and sx > 1], float)
        a, b = ((2 * p[:, :2] - p[:, :2].max(0) - p[:, :2].min(0)) / span[:2]).T
        h = 2. * top - 1.
        depth = p[top, 2].mean() - p[~top, 2].mean()
        P, EA = 2000 * n, (E * A).mean()
        d = 1 - k / _constant(E * A / l)
        ia, ib = bars.T
        da, db = (a[ia] + a[ib]) / 2, (b[ia] + b[ib]) / 2
        # Structural gate. Last four moments must stay attached to k.
        fixed = _constant(np.r_[1., kind, span[1]/span[0]-1, L/45-1, depth/L*15-1,
            np.ptp(p[top, 2])/L*6, EA/6e8-1, l.mean()/3-1, degree.mean()/8-1,
            sz/np.sqrt(n), sx/np.sqrt(n), support[:, 2] @ (a*a-b*b)/sz, np.sqrt(n)/20-1])
        moments = _constant(np.column_stack((da, db, da*db, self.e[:, 2].numpy()**2)))
        gate = torch.cat((fixed, (.02 * d) @ moments))
        att = np.exp(2.5 * np.stack((a+b, a-b, -a+b, -a-b), axis=1))
        att /= att.sum(axis=1, keepdims=True)
        query = _constant(att)
        coeff = 1 - d[:, None]
        msg = self.ends(query[j] * coeff, query[i] * coeff)
        features = _constant(np.column_stack((np.ones(n), a, b, h, a*b, a*a+b*b-.75, att)))
        pool = torch.cat((features, msg / _constant(degree[:, None])), dim=1) / P
        z = (pool.T @ self.full(F[self.f])).flatten()
        latent = (z @ W[0]) * (1 + torch.tanh(gate @ W[1]))
        d2 = np.minimum.reduce([(a-q)**2 + (b-r)**2 for q in (-1, 1) for r in (-1, 1)])
        corner = np.exp(-4 * d2)
        phi = _constant(np.column_stack((np.ones(n), a, b, a*b, a*a, b*b, a*a*b, a*b*b, a*a*b*b,
                       h, h*a, h*b, h*a*b, h*a*a, h*b*b, corner, corner*a, corner*b)))
        scale = P * L / EA * (.12 * kind[0] + .016 * (1 - kind[0]))
        strength = 1 + .025 * self.ends(d[:, None], d[:, None])
        # Equivalent to the block diagonal three-component dictionary in 03.
        u = ((phi * strength * scale) @ (latent @ W[2]).view(-1, 3)).flatten()[self.f]
        if len(W) == 3:
            return u, None, None

        e = self.e.numpy()
        web = ~np.isin(role, ["upper_chord", "lower_chord"])
        orient = abs(e[:, 0]) > abs(e[:, 1])
        edge = _constant(np.column_stack((np.ones(m), da, db, da*db, da**2, db**2, da**2*db**2,
            .5*(corner[ia]+corner[ib]), (degree[ia]+degree[ib])/16,
            np.maximum(support[ia, 2], support[ib, 2]))))
        axis = _constant(np.column_stack(
            [(role == q) & (orient == o) for q in ("upper_chord", "lower_chord") for o in (0, 1)]
            + [web, web * np.sign(e[:, 0]*e[:, 2]), web * np.sign(e[:, 1]*e[:, 2]),
               web * np.sign(e[:, 0]*e[:, 1])]))
        N = (axis @ (latent @ W[3]).view(8, 10) * edge).sum(1) * coeff[:, 0] * P * .1
        xy = np.isclose(abs(a), 1) & np.isclose(abs(b), 1)
        reaction = _constant(np.column_stack((np.ones(n), a, b, a*b, a*a, b*b, a*b*b, a*a*b,
                                             xy, xy*a, xy*b, xy*a*b)))
        T = (reaction @ (latent @ W[4]).view(-1, 3)) * _constant(P / np.maximum(1, support.sum(0)))
        return u, N, T.flatten()[self.c] - F[self.c]

    def iterate(self, k, F, u):
        """Same 20 Jacobi PCG updates as 03. Apply K by bar forces, without dense K."""
        def apply(v):
            return self.forces(k, v)[1][self.f]

        b = F[self.f]
        if not b.any():
            return torch.zeros_like(u), 0
        t = k[:, None] * self.e.square()
        D = self.ends(t, t).flatten()[self.f]
        _check((D > 0).all(), "Jacobi diagonal")
        D = D.reciprocal()
        stop = 1e-12 * max(float(b.detach().norm()), 1e-12)
        r = b - apply(u)
        if r.detach().norm() <= stop:
            return u, 0
        p = D * r
        rz = r @ p
        for it in range(1, 21):
            Ap = apply(p)
            curv = p @ Ap
            if not (torch.isfinite(curv) and curv > 0 and torch.isfinite(rz) and rz > 0):
                raise ArithmeticError(f"PCG curvature at iteration {it}")
            alpha = rz / curv
            u = u + alpha * p
            r = r - alpha * Ap
            with torch.no_grad():
                if (b - apply(u)).norm() <= stop or it == 20:
                    return u, it
            z = D * r
            new = r @ z
            p = z + (new / rz) * p
            rz = new


class _Candidate:
    def __init__(self, x, k, F, method, seed):
        _check(method in _NETWORKS + _ITERATIONS, "method")
        g = _Geometry(x)
        k = _vector(k, g.m, "k").requires_grad_()
        F = _vector(F, 3 * g.n, "F").requires_grad_()
        _check((k > 0).all(), "nonpositive stiffness")
        self.method, self.iterations, self.status = method, 0, "neural"
        self.run, self.beststep, self.weights_sha = None, None, None
        if method == "Classic20":
            u, N, R = F.new_zeros(len(g.f)), None, None
        else:
            network = "0b" if method == "Arm2_20" else method
            W, self.run, self.beststep, self.weights_sha = _weights(network, seed)
            u, N, R = g.initial(x, k, F, W)
        if method in _ITERATIONS:
            u, self.iterations = g.iterate(k, F, u)
            self.status = "fixed" if self.iterations == 20 else "early"
        recovered, internal = g.forces(k, u)
        if N is None:
            N, R = recovered, internal[g.c] - F[g.c]
        with torch.no_grad():
            self.residual = float((internal[g.f] - F[g.f]).norm() / F[g.f].norm().clamp_min(1e-12))
        if not np.isfinite(self.residual):
            raise FloatingPointError("nonfinite equilibrium residual")
        self._inputs, self._outputs = (k, F), (u, N, R)
        self.y = _export(self._outputs)

    def _reverse(self, z, *, traced):
        if self.status == "early":
            raise ArithmeticError("early exit has no verified fixed-20 derivative")
        score = sum(torch.dot(q, w) for q, w in zip(self._outputs, z))
        return torch.autograd.grad(score, self._inputs, create_graph=traced, retain_graph=True)

    @torch.enable_grad()
    def vjp(self, z):
        """For z=(zu,zN,zR), return (d<z,y>/dk, d<z,y>/dF_full)."""
        _check(len(z) == 3, "cotangent channels")
        w = tuple(_vector(a, len(q), "cotangent") for a, q in zip(z, self._outputs))
        return _export(self._reverse(w, traced=False))

    @torch.enable_grad()
    def jvp(self, dk, dF):
        """Differentiate <J^T z,v> with respect to z on the stored forward graph."""
        v = tuple(_vector(a, len(q), "direction") for a, q in zip((dk, dF), self._inputs))
        z = tuple(torch.zeros_like(q, requires_grad=True) for q in self._outputs)
        jt = self._reverse(z, traced=True)
        product = sum(torch.dot(j, a) for j, a in zip(jt, v))
        return _export(torch.autograd.grad(product, z))


@torch.enable_grad()
def build(x, k, F, method, seed=11):
    """One candidate. y=(u_free,N,R_fixed), jvp(dk,dF), vjp((zu,zN,zR))."""
    return _Candidate(x, k, F, method, seed)
