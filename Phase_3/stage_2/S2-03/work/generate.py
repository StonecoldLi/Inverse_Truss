"""S2-03 evaluation side only. Direct two-load solutions and channel-paired noise.

All matrices returned here follow free slot, then (C06, W+X). The caller retains
labels and noise in its evaluator and transmits only an anonymous sliced delta.
"""
from collections import Counter
import hashlib
import time

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import splu


def _rng(*entropy):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))


def _digest(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<f8").tobytes()).hexdigest()


def _cases(g, x, truth):
    rows = sorted(truth, key=lambda r: int(r["row"]))
    assert len(rows) == len({int(r["row"]) for r in rows}) == 40
    assert all(int(r["g"]) == g and int(r["row"]) >= 0 for r in rows)
    assert Counter(r["scope"] for r in rows) == dict(healthy=12, primary=12, strong=12, pair=4)
    index = {str(name): i for i, name in enumerate(x["member_ids"])}
    assert len(index) == len(x["member_ids"])
    levels = {d: set() for d in (.10, .25, .50, .80)}
    cases = []
    for row in rows:
        scope = row["scope"]
        items = ()
        if scope in ("primary", "strong"):
            i, d = index[row["member"]], float(row["d"])
            assert d in ((.10, .25) if scope == "primary" else (.50, .80))
            assert row["role"] == str(x["member_role"][i])
            levels[d].add(i)
            items = ((i, d),)
        elif scope == "pair":
            items = tuple((index[row["member"+suffix]], float(row["d"+suffix]))
                          for suffix in ("", "2"))
            assert items[0][0] != items[1][0] and all(0. < d <= .80 for _, d in items)
        cases.append((int(row["row"]), scope, items))
    sites = levels[.10]
    assert len(sites) == 6 and all(ix == sites for ix in levels.values())
    assert Counter(str(x["member_role"][i]) for i in sites) == dict(upper_chord=2, lower_chord=2, web=2)
    return cases


def build(g, x, truth, G, N, mu):
    """Return signal_mm, standardized e1-e0, evaluation labels and scalar checks."""
    t0 = time.perf_counter()
    g = int(g)
    assert 25 <= g <= 54
    cases = _cases(g, x, truth)
    xyz, ends, free = x["xyz_m"], x["connectivity"], x["free"]
    m, q = len(ends), len(free)
    assert G.shape == (m, q) and N.shape == (m, 2) and mu.shape == (q, 2)
    assert free.ndim == 1 and np.all(np.diff(free) > 0) and 0 <= free[0] <= free[-1] < xyz.size
    assert x["force"].shape == (2, len(xyz), 3)
    dv = xyz[ends[:, 1]] - xyz[ends[:, 0]]
    L = np.linalg.norm(dv, axis=1)
    assert np.all(L > 0.) and np.allclose(L, x["length_m"], rtol=1.e-10, atol=1.e-12)
    b = dv / L[:, None]
    B = csr_matrix((np.c_[-b, b].ravel(), (3*ends[:, :, None]+np.arange(3)).ravel(),
                    np.arange(0, 6*m+1, 6)), shape=(m, xyz.size))[:, free]
    k0 = x["area_m2"] * x["E_Pa"] / L
    force = x["force"].reshape(2, -1).T[free]
    norm = np.linalg.norm(force, axis=0)
    assert np.all(norm > 0.) and np.all(k0 > 0.)

    def solve(items):
        # Reassemble the damaged matrix even for two rods. Do not superpose responses.
        k = k0.copy()
        for i, d in items:
            k[i] *= 1. - d
        K = (B.T @ diags(k) @ B).tocsc()
        u = splu(K).solve(force)
        residual = float(np.max(np.linalg.norm(K @ u - force, axis=0) / norm))
        assert np.isfinite(u).all() and residual < 1.e-8
        return u, residual

    u0, balance = solve(())
    base = 1000. * u0
    measured_N = k0[:, None] * (B @ u0)
    base_err = float(np.max(abs(base - mu)))
    force_err = float(np.max(abs(measured_N - N)))
    assert base_err < 1.e-6 and np.allclose(measured_N, N, rtol=1.e-8, atol=1.e-5)
    iz = np.searchsorted(free, 3*x["pick"]+2)
    assert np.array_equal(free[iz], 3*x["pick"]+2)
    assert np.max(abs(base[iz] - x["base"])) < 1.e-6
    signal = np.empty((40, q, 2), dtype=np.float64)
    eta = np.empty_like(signal)
    errors = np.zeros(3)
    masks = [free % 3 == k for k in range(3)]
    assert all(np.any(a) for a in masks)
    labels = []
    moments = np.zeros(4)
    for t, (row, scope, items) in enumerate(cases):
        u1, res = solve(items)
        balance = max(balance, res)
        signal[t] = 1000. * u1 - base
        if not items:
            assert not np.any(signal[t])
        elif len(items) == 1:
            i, d = items[0]
            c = d / (1. - d*x["rho"][i])
            expected = G[i, :, None] * N[i] * c
            gap = np.abs(signal[t] - expected)
            errors = np.maximum(errors, [float(gap[a].max()) for a in masks])
            assert np.max(abs(signal[t, iz] - c*x["T"][i])) < 1.e-6

        e = _rng(2026122502, g, row).standard_normal((2, q, 2))
        eta[t] = e[1] - e[0]
        moments += [np.mean(e[0]**2), np.mean(e[1]**2), np.mean(e[0]*e[1]), np.mean(eta[t]**2)]
        label = dict(g=g, j=t, row=row, scope=scope, member="", d="", member2="", d2="",
                     role="", min_kN="", noise_sha=_digest(e), eta_sha=_digest(eta[t]))
        for suffix, (i, d) in zip(("", "2"), items):
            label["member"+suffix] = str(x["member_ids"][i])
            label["d"+suffix] = d
        if len(items) == 1:
            i = items[0][0]
            label["role"] = str(x["member_role"][i])
            label["min_kN"] = float(np.min(abs(measured_N[i])) / 1000.)
        labels.append(label)

    assert np.isfinite(signal).all() and np.isfinite(eta).all() and np.max(errors) < 1.e-6
    assert all(len({r[k] for r in labels}) == 40 for k in ("noise_sha", "eta_sha"))
    order = _rng(2026122503, g).permutation(40)
    labels = [dict(labels[t], j=j) for j, t in enumerate(order)]
    signal, eta = np.ascontiguousarray(signal[order]), np.ascontiguousarray(eta[order])
    assert all(_digest(eta[j]) == r["eta_sha"] for j, r in enumerate(labels))
    e0, e1, cross, diff = map(float, moments/40.)
    stats = dict(states=40, direct_solves=41, single_checks=24, unique_pairs=40,
                 balance_max=balance, base_err_mm=base_err, force_err_N=force_err,
                 x_err_mm=float(errors[0]), y_err_mm=float(errors[1]), z_err_mm=float(errors[2]),
                 max_err_mm=float(errors.max()), noise_components=int(eta.size), e0_ms=e0, e1_ms=e1,
                 cross_e0_e1=cross, diff_ms=diff, generation_s=time.perf_counter()-t0)
    return signal, eta, labels, stats
