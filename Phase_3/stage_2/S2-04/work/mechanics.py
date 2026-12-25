"""S2-04 evaluation only. Reassemble two-load FE systems and create anonymous frames.

Inputs use SI units. Outputs are pick-major, then (C06, W+X), in mm.
Only one anonymous noisy difference at a time is intended for the estimator.
"""
from collections import Counter
import hashlib

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import splu


class Direct:
    """Independent forward solves. The nominal T and rho only check the answers."""

    def __init__(self, x):
        self.x = x
        xyz, ends, free = x["xyz_m"], x["connectivity"], x["free"]
        m, p = len(ends), len(x["pick"])
        assert free.ndim == 1 and np.all(np.diff(free) > 0)
        assert 0 <= free[0] <= free[-1] < xyz.size
        assert x["force"].shape == (2, len(xyz), 3)
        assert m == len(x["member_ids"]) and x["T"].shape == (m, p, 2)
        assert x["base"].shape == (p, 2) and x["sigma"].shape == (2,)
        assert p == (np.count_nonzero(free % 3 == 2) + 9) // 10
        pick_dof = 3*x["pick"] + 2
        self.iz = np.searchsorted(free, pick_dof)
        assert np.array_equal(free[self.iz], pick_dof) and len(set(pick_dof)) == p
        dv = xyz[ends[:, 1]] - xyz[ends[:, 0]]
        length = np.linalg.norm(dv, axis=1)
        assert np.all(length > 0.)
        assert np.allclose(length, x["length_m"], rtol=1.e-10, atol=1.e-12)
        b = dv / length[:, None]
        self.B = csr_matrix((np.c_[-b, b].ravel(), (3*ends[:, :, None]+np.arange(3)).ravel(),
                             np.arange(0, 6*m+1, 6)), shape=(m, xyz.size))[:, free]
        self.k0 = x["area_m2"] * x["E_Pa"] / length
        self.force = x["force"].reshape(2, -1).T[free]
        self.norm = np.linalg.norm(self.force, axis=0)
        assert np.all(self.norm > 0.) and np.all(self.k0 > 0.)
        self.checks = dict(direct_solves=0, single_checks=0, pair_solves=0,
                           balance_max=0., base_err_mm=0., max_err_mm=0.)
        u0 = self._solve(())
        self.N = self.k0[:, None] * (self.B @ u0)
        self.base = u0[self.iz]
        gap = float(np.max(abs(1000.*self.base - x["base"])))
        self.checks["base_err_mm"] = gap
        assert gap < 1.e-6
        rms = np.sqrt(np.mean((1000.*u0[free % 3 == 2])**2, axis=0))
        assert np.allclose(np.maximum(.01, .005*rms), x["sigma"], rtol=1.e-10, atol=1.e-11)

    def _solve(self, items):
        # Apply every stiffness change before forming a single coupled matrix.
        k = self.k0.copy()
        seen = set()
        for i, d in items:
            assert isinstance(i, (int, np.integer)) and 0 <= i < len(k) and i not in seen
            assert 0. <= d <= .8
            seen.add(i)
            k[i] *= 1. - d
        K = (self.B.T @ diags(k) @ self.B).tocsc()
        u = splu(K).solve(self.force)
        rel = float(np.max(np.linalg.norm(K @ u - self.force, axis=0) / self.norm))
        assert np.isfinite(u).all() and rel < 1.e-8
        self.checks["direct_solves"] += 1
        self.checks["pair_solves"] += int(len(seen) == 2)
        self.checks["balance_max"] = max(rel, self.checks["balance_max"])
        return u

    def signal(self, items):
        """items contains (zero-based rod index, loss fraction) pairs."""
        items = tuple(items)
        delta = 1000. * (self._solve(items)[self.iz] - self.base)
        if not items:
            assert not np.any(delta)
        elif len(items) == 1:
            i, d = items[0]
            expected = self.x["T"][i] * (d / (1. - d*self.x["rho"][i]))
            gap = float(np.max(abs(delta - expected)))
            assert gap < 1.e-6
            self.checks["single_checks"] += 1
            self.checks["max_err_mm"] = max(gap, self.checks["max_err_mm"])
        return delta


def _rng(*entropy):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))


def _cases(g, x, truth):
    rows = sorted(truth, key=lambda r: int(r["row"]))
    assert len(rows) == len({int(r["row"]) for r in rows}) == 40
    assert all(int(r["g"]) == g and int(r["row"]) >= 0 for r in rows)
    assert Counter(r["scope"] for r in rows) == dict(healthy=12, primary=12, strong=12, pair=4)
    index = {str(name): i for i, name in enumerate(x["member_ids"])}
    assert len(index) == len(x["member_ids"])
    levels = {d: set() for d in (.10, .25, .50, .80)}
    cases = []
    for r in rows:
        scope = r["scope"]
        items = ()
        if scope in ("primary", "strong"):
            i, d = index[r["member"]], float(r["d"])
            assert d in ((.10, .25) if scope == "primary" else (.50, .80))
            assert r["role"] == str(x["member_role"][i])
            levels[d].add(i)
            items = ((i, d),)
        elif scope == "pair":
            items = tuple((index[r["member"+s]], float(r["d"+s])) for s in ("", "2"))
            assert items[0][0] != items[1][0] and all(0. < d <= .80 for _, d in items)
        cases.append((int(r["row"]), scope, items))
    sites = levels[.10]
    assert len(sites) == 6 and all(ix == sites for ix in levels.values())
    assert Counter(str(x["member_role"][i]) for i in sites) == dict(upper_chord=2, lower_chord=2, web=2)
    return cases


def generate(g, direct, truth):
    """Return (noisy differences, evaluator-only labels) in the same shuffled order."""
    g = int(g)
    assert 25 <= g <= 54
    x = direct.x
    cases = _cases(g, x, truth)
    p = len(x["pick"])
    obs = np.empty((40, p, 2), dtype=np.float64)
    labels = []
    order = _rng(2026122702, g).permutation(40)
    for j, t in enumerate(order):
        row, scope, items = cases[t]
        e = _rng(2026122701, g, row).standard_normal((2, p, 2))
        # Frame 0 is the healthy reference, frame 1 the current observation.
        obs[j] = direct.signal(items) + (e[1] - e[0])*x["sigma"]
        digest = hashlib.sha256(np.ascontiguousarray(e, dtype="<f8").tobytes()).hexdigest()
        label = dict(j=j, row=row, scope=scope, member="", d="", member2="", d2="",
                     role="", min_kN="", noise_sha=digest)
        for suffix, (i, d) in zip(("", "2"), items):
            label["member"+suffix] = str(x["member_ids"][i])
            label["d"+suffix] = d
        if len(items) == 1:
            i = items[0][0]
            label["role"] = str(x["member_role"][i])
            label["min_kN"] = float(np.min(abs(direct.N[i])) / 1000.)
        labels.append(label)
    assert np.isfinite(obs).all() and len({r["noise_sha"] for r in labels}) == 40
    return obs, labels
