"""Evaluation-only direct two-load forward solves and paired observation generation.

No data access here. Keep labels, generator streams, and diagnostics outside inference.
"""
from collections import Counter
import hashlib
import time
import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import splu

LEVELS = (.10, .15, .20, .25, .35, .50, .80)
ROLES = ("upper_chord", "lower_chord", "web")


def _rng(*entropy):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(entropy)))


def _hash(v):
    return hashlib.sha256(np.ascontiguousarray(v, dtype="<f8").tobytes()).hexdigest()


def _cases(g, x, truth):
    seq = sorted(truth, key=lambda r: int(r["row"]))
    assert len(seq) == len({r["row"] for r in seq}) == 40
    assert all(int(r["g"]) == g for r in seq)
    assert Counter(r["scope"] for r in seq) == dict(primary=12, strong=12, healthy=12, pair=4)
    ids = {str(name): i for i, name in enumerate(x["member_ids"])}
    by_level = []
    for level in (.10, .25, .50, .80):
        subset = [r for r in seq if r["scope"] in ("primary", "strong") and float(r["d"]) == level]
        assert Counter(r["role"] for r in subset) == {k: 2 for k in ROLES}
        assert all(r["role"] == x["member_role"][ids[r["member"]]] for r in subset)
        by_level.append({ids[r["member"]] for r in subset})
    assert len(by_level[0]) == 6 and all(s == by_level[0] for s in by_level)
    # Internal order by nominal slot, then amplitude. Only the evaluation side sees it.
    states = []
    for k, i in enumerate(sorted(by_level[0])):
        for d in LEVELS:
            states.append((f"g{g}-s{k}-{int(round(100*d))}", k, ((i, d),)))
    for k, r in enumerate(v for v in seq if v["scope"] == "healthy"):
        states.append((f"g{g}-h{r['row']}", 6+k, ()))
    for k, r in enumerate(v for v in seq if v["scope"] == "pair"):
        pair = tuple((ids[r[a]], float(r[b])) for a, b in (("member", "d"), ("member2", "d2")))
        assert pair[0][0] != pair[1][0] and all(0. < d <= .8 for _, d in pair)
        states.append((f"g{g}-p{r['row']}", 18+k, pair))
    assert len(states) == len({v[0] for v in states}) == 58
    return states


def _forward(x, mix, stations, states):
    p = len(x["pick"])
    xyz, ends, free = x["xyz_m"], x["connectivity"], x["free"]
    m = len(ends)
    vec = xyz[ends[:, 1]] - xyz[ends[:, 0]]
    length = np.linalg.norm(vec, axis=1)
    vec /= length[:, None]
    B = csr_matrix((np.c_[-vec, vec].ravel(), (3*ends[:, :, None]+np.arange(3)).ravel(),
                    np.arange(0, 6*m+1, 6)), shape=(m, xyz.size))[:, free]
    k0 = x["area_m2"]*x["E_Pa"]/length
    force = x["force"].reshape(2, -1).T[free]
    force_norm = np.linalg.norm(force, axis=0)
    assert (force_norm > 0.).all()
    node_map = {str(node): j for j, node in enumerate(x["node_ids"])}
    z = np.searchsorted(free, 3*x["pick"]+2)
    assert np.array_equal(free[z], 3*x["pick"]+2)
    Z, E = [], []
    sd = np.empty((p, 2))
    assert len(stations) == p and tuple(map(str, x["member_ids"])) == tuple(mix["ids"])
    for j, r in enumerate(stations):
        assert r["condition"] == "mixGain" and int(r["rank"]) == j+1
        if r["kind"] == "Z":
            dof = 3*node_map[str(r["id"])]+2
            pos = np.searchsorted(free, dof)
            assert free[pos] == dof
            Z.append((j, pos))
            sd[j] = x["sigma"]
        else:
            i = int(r["slot"])
            assert r["kind"] == "axial" and str(x["member_ids"][i]) == r["id"]
            assert tuple(map(str, x["node_ids"][ends[i]])) == (r["end1"], r["end2"])
            E.append((j, i))
            sd[j] = 5.
    assert np.allclose(mix["cov"], np.diag(2*sd.ravel()**2), atol=1e-15, rtol=1e-12)
    zi, zj = np.asarray(Z, dtype=int).reshape(-1, 2).T
    ei, ej = np.asarray(E, dtype=int).reshape(-1, 2).T

    def solve(terms):
        k = k0.copy()
        for i, d in terms:
            k[i] *= 1.-d
        K = (B.T @ diags(k) @ B).tocsc()
        u = splu(K).solve(force)
        residual = float(np.max(np.linalg.norm(K@u-force, axis=0)/force_norm))
        stretch = B@u
        observed = np.empty((p, 2))
        observed[zi] = u[zj]*1000.
        observed[ei] = stretch[ej]*1e6/length[ej, None]
        return (u[z]*1000.).ravel(), observed.ravel(), stretch, residual

    mu, mix0, stretch0, balance = solve(())
    N = k0[:, None]*stretch0
    base_err = float(np.max(np.abs(mu-x["base"].ravel())))
    dz = np.empty((58, 2*p))
    dm = np.empty_like(dz)
    errs = [0., 0., 0.]
    for t, (_, _, terms) in enumerate(states):
        uz, um, _, res = solve(terms)
        balance = max(balance, res)
        dz[t], dm[t] = uz-mu, um-mix0
        if len(terms) == 1:
            i, d = terms[0]
            c = d/(1.-x["rho"][i]*d)
            zerr = abs(dz[t]-c*x["T"][i].ravel())
            merr = abs(dm[t]-c*mix["T"][i].ravel()).reshape(p, 2)
            for j, a in enumerate((zerr, merr[zi], merr[ei])):
                if a.size:
                    errs[j] = max(errs[j], float(np.max(a)))
        if not terms:
            assert not dz[t].any() and not dm[t].any()
    assert base_err < 1e-8 and balance < 1e-8
    assert max(errs[:2]) < 1e-6 and errs[2] < 1e-4
    return dz, dm, N, sd.ravel(), dict(states=58, direct_solves=59, single_checks=42,
        mix_z=len(Z), mix_axial=len(E), balance_max=balance, base_err_mm=base_err,
        z_err_mm=errs[0], mix_z_err_mm=errs[1], mix_axial_err_ue=errs[2])


def build(g, x, mix, stations, truth_rows):
    """Return anonymous frame matrices, separate evaluation labels, and pre-inference checks."""
    start = time.perf_counter()
    g = int(g)
    assert 25 <= g <= 54
    states = _cases(g, x, truth_rows)
    dz, dm, forces, msd, audit = _forward(x, mix, stations, states)
    solve_s = time.perf_counter()-start
    p = len(x["pick"])
    q = 2*p
    mu = x["base"].ravel()
    sigma = np.tile(x["sigma"], p)
    bias = sigma*np.tile([2., -2.], p)
    data = {k: np.empty((174, q), dtype=np.float64)
            for k in ("mix_delta", "z0", "z1", "z0_bias", "z1_bias")}
    labels = []
    for rep in range(1, 4):
        mix_draw = [_rng(2026122402, g, rep, 0, key).standard_normal((2, q)) for key in range(22)]
        for t, (case, key, terms) in enumerate(states):
            j = len(labels)
            n0 = _rng(2026122402, g, rep, 1, t).standard_normal(q)
            n1 = _rng(2026122402, g, rep, 2, t).standard_normal(q)
            m0, m1 = mix_draw[key]
            data["mix_delta"][j] = dm[t]+msd*(m1-m0)
            data["z0"][j] = mu + sigma*n0
            data["z1"][j] = mu + dz[t]+sigma*n1
            data["z0_bias"][j] = data["z0"][j]+bias
            data["z1_bias"][j] = data["z1"][j]+bias
            lab = dict(g=g, j=j, rep=rep, case=case, scope=("healthy", "single", "pair")[len(terms)],
                       member="", d="", member2="", d2="", role="", min_kN="",
                       mix_noise_id=_hash(mix_draw[key]), z0_id=_hash(n0), z1_id=_hash(n1))
            for suffix, (idx, val) in zip(("", "2"), terms):
                lab["member"+suffix] = str(x["member_ids"][idx])
                lab["d"+suffix] = val
            if len(terms) == 1:
                i = terms[0][0]
                lab["role"] = str(x["member_role"][i])
                lab["min_kN"] = float(np.min(abs(forces[i]))/1000.)
            labels.append(lab)

    mix_ids = Counter(r["mix_noise_id"] for r in labels)
    assert Counter(mix_ids.values()) == {1:48, 7:18}
    assert all(len({r["mix_noise_id"] for r in labels if r["rep"]==rep and r["member"]==name
                    and r["scope"]=="single"}) == 1 for rep in (1,2,3)
               for name in {v["member"] for v in labels if v["scope"]=="single"})
    assert set(Counter(v["case"] for v in labels).values()) == {3}
    mix_err = data["mix_delta"]-np.tile(dm,(3,1))
    mix_pair_err = float(np.max(np.abs(mix_err.reshape(3,58,q)[:,:42].reshape(3,6,7,q)
                              -mix_err.reshape(3,58,q)[:,:42:7,None,:])))
    assert mix_pair_err < 1e-7
    u = (data["z0"]-mu)/sigma
    v = (data["z1"]-mu-np.tile(dz,(3,1)))/sigma
    def projection(a):
        return np.tile(a.reshape(-1,p,2).mean(axis=1), (1,p))
    u_bias, v_bias = data["z0_bias"]-mu, data["z1_bias"]-mu
    cancellation = float(np.max(abs((v_bias-u_bias)-(data["z1"]-data["z0"]))))
    joint_err = float(np.max(abs(v_bias-projection(u_bias)-(data["z1"]-mu-projection(data["z0"]-mu)))))
    z_unique = [len({_hash(row) for row in data[k]}) for k in ("z0","z0_bias")]
    z_noise_unique = len({r[k] for k in ("z0_id","z1_id") for r in labels})
    # Means of squares in units of sigma^2. Elementwise noise must not be
    # pooled as independent engineering samples in subsequent inference.
    v0, v1, vd, vj = [float(np.mean(a*a)) for a in (u,v,v-u,v-projection(u))]
    cov01 = float(np.mean(u*v))
    cov_ok = (max(abs(v0-1.), abs(v1-1.), abs(vd/2.-1.), abs(vj/(1.+1./p)-1.)) < .20
              and abs(cov01) < .10)
    seq = _rng(2026122403, g, 0).permutation(174)
    data = {k: np.ascontiguousarray(a[seq]) for k,a in data.items()}
    labels = [dict(labels[i],j=j) for j,i in enumerate(seq)]
    # Strict structural negative control. Distinct labels and shuffled rows
    # all expose precisely the same schema and finite mask, never an index.
    shuffle = _rng(2026122403, g, 1).permutation(174)
    signatures = [(a.shape,a.dtype.str,_hash(np.isfinite(a))) for a in data["z0"]]
    constant = len(set(signatures)) == 1 and all(np.isfinite(y).all() for y in data.values())
    moved = int(sum(labels[i]["scope"] != labels[j]["scope"] for i,j in enumerate(shuffle)))
    unchanged = all(signatures[i] == signatures[j] for i,j in enumerate(shuffle))
    # Record health-only and all-case mean separation on independent healthy
    # frames before and after permuting the class labels. Do not tune on this.
    healthy = np.array([r["scope"] == "healthy" for r in labels])
    def contrast(mask):
        return float(np.linalg.norm(u[seq][mask].mean(axis=0)-u[seq][~mask].mean(axis=0))/np.sqrt(q))
    gate = bool(constant and unchanged and moved and z_unique == [174,174] and z_noise_unique==348
                and cov_ok and max(cancellation,joint_err) < 1e-8)
    audit.update(g=g, p=p, n=174, reps=3, mix_pairs=len(mix_ids), mix_pair_err=mix_pair_err,
        z0_unique=z_unique[0], z0_bias_unique=z_unique[1], independent_z_noise=z_noise_unique,
        sigma_units_n=174*q, e0_ms=v0, e1_ms=v1, diff_ms=vd, joint_ms=vj,
        joint_expected_ms=1.+1./p, cross_e0_e1=cov01, covariance_check=bool(cov_ok),
        bias_cancel_mm=cancellation, joint_bias_cancel_mm=joint_err,
        constant_metadata=bool(constant), permutation_schema_unchanged=bool(unchanged),
        shuffled_label_changes=moved, z0_scope_contrast=contrast(healthy),
        z0_permuted_contrast=contrast(healthy[shuffle]), gate=gate,
        direct_s=solve_s, seconds=time.perf_counter()-start)
    return data, labels, audit
