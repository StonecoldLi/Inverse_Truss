"""Reproducible development-only derivative, rotation and archived MAPDL checks."""
import os
for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_name] = "1"

import csv
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter, process_time
import numpy as np
from numpy.linalg import norm
import psutil
import scipy
from scipy import sparse as sp
from scipy.sparse.linalg import norm as snorm
from solver import (NOMINAL_KEYS, solve_modal, clusters, quality, require, principal_angle)

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "02"
DEV = SOURCE / "learning" / "dev"
CASES = {"dev_C2_S1_01": "233", "dev_C1_S3_01": "1035", "dev_C1_S5_01": "2934"}
STEPS = (.001, .0005)
POINTS = (0., .1)
GRID = (0., .0005, .001, .002, .099, .0995, .1, .1005, .101)
ANCHOR = .5137249406299493


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for buf in iter(lambda: fh.read(2**20), b""):
            digest.update(buf)
    return digest.hexdigest()


def nominal(tag):
    require(tag in CASES, "outside development fixtures")
    p = DEV/tag/"main_x.npz"
    digest = sha(p)
    require(digest == json.loads((DEV/"catalog.json").read_bytes())[tag]["inputs_sha"],
            "nominal source")
    with np.load(p, allow_pickle=False) as archive:
        x = {key: archive[key] for key in NOMINAL_KEYS}
    return x, digest


def table(name, rows):
    with (HERE/(name+".csv")).open("w", encoding="utf8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rel(a, b, size=norm):
    return float(size(a-b)/max(size(b), 1e-30))


def passed(errors):
    coarse, fine = errors
    return bool(fine <= 1e-5 and fine <= max(.8*coarse, 1e-7))


def metrics(name, exact, approximations, size=norm):
    coarse, fine = errors = [rel(v, exact, size) for v in approximations]
    return {name+"_coarse": coarse, name+"_fine": fine, name+"_pass": passed(errors)}


def independent_element(x, member, mechanism):
    """Independent 6x6 endpoint blocks, reduced only after local construction."""
    index, = np.flatnonzero(x["member_ids"] == member)
    i, j = x["connectivity"][index]
    length = x["length_m"][index]
    axis = (x["xyz_m"][i]-x["xyz_m"][j])/length
    ea = x["area_m2"][index]*x["E_Pa"][index]
    dm = 0. if mechanism == "M" else -x["density_kg_m3"][index]*x["area_m2"][index]*length
    dk = -ea/length*np.kron([[1, -1], [-1, 1]], np.outer(axis, axis))
    dmass = dm/6*np.kron([[2, 1], [1, 2]], np.eye(3))
    ix = np.r_[3*i:3*i+3, 3*j:3*j+3]
    free = x["free"]

    def reduced(block):
        indices = (np.repeat(ix, 6), np.tile(ix, 6))
        n = 3*len(x["node_ids"])
        mat = sp.csc_matrix((block.ravel(), indices), shape=(n, n))
        return mat[free][:, free]
    return reduced(dk), reduced(dmass), dm


def compare_modes(r, f, phi):
    require(len(f) == len(r.f_Hz) and phi.shape == r.phi.shape and
            clusters(f, len(r.free)) == r.groups, "different/truncated clusters")
    error = float(np.max(np.abs(f-r.f_Hz)/f))
    mac, angle = 1., 0.
    for a, b in r.groups:
        U, V = r.phi[:, a:b], phi[:, a:b]
        if b-a == 1:
            u, v = U[:, 0], V[:, 0]
            numer = (u @ (r.Mff @ v))**2
            mac = min(mac, numer/((u @ (r.Mff @ u))*(v @ (r.Mff @ v))))
        else:
            angle = max(angle, principal_angle(U, V, r.Mff))
    require(error <= 1e-5 and mac >= .99 and angle <= 1e-3, "frequency or shape")
    return dict(max_freq_rel=error, min_mac=float(mac), max_angle=angle)


def stencils(states, d):
    for h in STEPS:
        if d == 0:
            yield ((4/(2*h), states[h]), (-1/(2*h), states[2*h]))
        else:
            yield ((1/(2*h), states[round(d+h, 5)]), (-1/(2*h), states[round(d-h, 5)]))


def difference(rules, shift):
    return [sum(c*shift(s) for c, s in rule) for rule in rules]


def check_tangent(key, r, states, element):
    dk, dm, dkg = element
    rules = list(stencils(states, r.d))
    for rule in rules:
        for _, s in rule:
            require(s.groups == r.groups, "cluster membership changed")
    tic = perf_counter()
    derivatives = r.tangent
    elapsed = perf_counter()-tic
    matrices = dict(**key, tangent_s=elapsed, dmass_kg=r.dmass_kg,
                    dK_rel=rel(r.dKff, dk, snorm), dM_rel=rel(r.dMff, dm, snorm),
                    dm_rel=rel(r.dmass_kg, dkg))
    for field, prop, exact, size in (("mass", "total_kg", r.dmass_kg, norm),
                                     ("Mff", "Mff", r.dMff, snorm),
                                     ("Kff", "Kff", r.dKff, snorm)):
        fd = difference(rules, lambda s: getattr(s, prop)-getattr(r, prop))
        matrices.update(metrics(field, exact, fd, size))
    matrices["passed"] = (max(matrices[k] for k in ("dK_rel", "dM_rel", "dm_rel")) <= 1e-12
                          and all(matrices[k+"_pass"] for k in ("Kff", "Mff", "mass")))
    rows = []
    for (a, b), t in zip(r.groups, derivatives):
        # This table is for simple physical roots only. No ordinal pairing inside a cluster.
        require(b-a == 1, "fixture has acquired a cluster, recheck its support")
        u = r.phi[:, a]
        def aligned(s):
            v = s.phi[:, a]
            mv = r.Mff @ v
            require((u @ mv)**2/(v @ mv) >= .99, "lost simple mode")
            return v*np.sign(u @ mv)

        def projected(s):
            # Phase-1 projected increment identity, with *independently* built element
            # matrices and an independently re-solved perturbed eigenvector.
            v = aligned(s)
            return ((s.d-r.d)*(u @ (dk @ v-r.lam[a]*(dm @ v))) /
                    (u @ (s.Mff @ v)))

        raw_lam = difference(rules, lambda s: s.lam[a]-r.lam[a])
        raw_f = difference(rules, lambda s: s.f_Hz[a]-r.f_Hz[a])
        plam = difference(rules, projected)
        pf = difference(rules, lambda s: projected(s)/(4*np.pi**2*(r.f_Hz[a]+s.f_Hz[a])))
        shape = difference(rules, lambda s: aligned(s)-u)
        row = dict(**key, mode=a+1, lam=r.lam[a], Hz=r.f_Hz[a],
                   dlam=t.dlam, dHz=t.df_Hz, dshape_norm=norm(t.dU),
                   tangent_residual=t.residual, norm_derivative=t.norm_error,
                   raw_dlam=raw_lam[-1], projected_dlam=plam[-1],
                   raw_dHz=raw_f[-1], projected_dHz=pf[-1])
        row.update(metrics("raw_lam", t.dlam, raw_lam))
        row.update(metrics("raw_Hz", t.df_Hz, raw_f))
        row.update(metrics("projected_lam", t.dlam, plam))
        row.update(metrics("projected_Hz", t.df_Hz, pf))
        row.update(metrics("shape", t.dU[:, 0], shape))
        row["passed"] = all(row[k+"_pass"] for k in
                            ("raw_lam", "raw_Hz", "projected_lam", "projected_Hz", "shape"))
        rows.append(row)
    return matrices, rows


def check_alignment(key, r, states):
    """Public observe/JVP stencils, independent of check_tangent's manual alignment."""
    rules = list(stencils(states, r.d))
    modes = len(r.groups)
    def unpack(s):
        return s.observe().reshape(modes, -1)
    base = unpack(r)
    column = r.jvp().reshape(modes, -1)
    samples = {s.d: s for rule in rules for _, s in rule}
    raw = {d: unpack(s) for d, s in samples.items()}
    fixed = {d: unpack(s.aligned_to(r)) for d, s in samples.items()}
    require(all(np.array_equal(raw[d][:,:2], fixed[d][:,:2]) for d in samples), "spectral change")
    direct = difference(rules, lambda s: raw[s.d]-base)
    aligned = difference(rules, lambda s: fixed[s.d]-base)
    rows = []
    near = samples[round(r.d+min(STEPS), 5)]
    for i in range(modes):
        u, v = base[i,2:], unpack(near)[i,2:]
        mv = r.Mff @ v
        mac = (u @ mv)**2 / ((u @ (r.Mff @ u)) * (v @ mv))
        slope = column[i,2:]
        a, b = [rel(x[i,2:], slope) for x in direct]
        row = dict(**key, mode=i+1, center_peak=r.free[np.argmax(abs(u))],
                   nearby_peak=r.free[np.argmax(abs(v))], nearby_d=near.d,
                   mac=float(mac), flipped=bool(u @ mv < 0), denominator=norm(slope),
                   raw_h001=a, raw_h0005=b)
        row.update(metrics("aligned", slope, [x[i,2:] for x in aligned]))
        row["passed"] = bool(row["aligned_pass"] and mac >= .99)
        rows.append(row)
    return rows


def signed_adjoint(states):
    # Probe the actual flipped candidate, not just the reference where sign=+1.
    ref, s = states[0.], states[.0005]
    mask = [263, 272]
    original = s.jvp(1., mask).reshape(8, 4).copy()
    aligned = s.aligned_to(ref)
    col = aligned.jvp(1., mask).reshape(8, 4)
    require(np.array_equal(original, s.jvp(1., mask).reshape(8, 4)), "source modified")
    rows = []
    for i in (3, 7):
        z = np.zeros_like(col)
        z[i,2] = 1.
        raw = s.vjp(z.ravel(), mask)
        gradient = aligned.vjp(z.ravel(), mask)
        expected = -original[i,2]
        # Independent centered stencil about d=.0005 using the fixed d=0 frame.
        def component(p):
            v = p.phi[:,i]
            return v[p._rows(mask)[0]] * np.sign(ref.phi[:,i] @ (ref.Mff @ v))
        fd = (component(states[.001])-component(ref))/.001
        error = rel(fd, expected)
        sign_error = max(rel(col[i,2:], -original[i,2:]), rel(gradient, expected),
                         rel(col[i,:2], original[i,:2]))
        gap = abs(aligned.jvp(.37, mask) @ z.ravel() - .37*gradient)
        rows.append(dict(tag="dev_C2_S1_01", member=s.member_id, mechanism=s.mechanism, d=s.d,
                         mode=i+1, dof=mask[0], raw_vjp=raw, aligned_vjp=gradient,
                         aligned_jvp=col[i,2], fd=fd, fd_error=error, sign_error=sign_error,
                         dual=gap, passed=bool(abs(raw)>1e-8 and raw*gradient<0 and
                                               max(sign_error, gap)<=1e-8 and error<=1e-5)))
    return rows


def check_duality(key, r, rng):
    out = []
    for case, v in enumerate((.37, -.82)):
        pick = rng.choice(len(r.free), 16, replace=False)
        mask = r.free[pick]
        # The expected column is built by direct row selection, independently of the API.
        expected = np.concatenate([np.r_[t.dlam, t.df_Hz, t.dU[pick, 0]] for t in r.tangent])
        z = rng.standard_normal(len(expected))
        z[::18] /= r.lam[:8]
        z[1::18] /= r.f_Hz[:8]
        jz = r.vjp(z, mask)
        jv = r.jvp(v, mask)
        lhs, rhs = jv @ z, v*jz
        dual = abs(lhs-rhs)/max(abs(lhs), abs(rhs), 1)
        order = rng.permutation(len(pick))
        perm = np.r_[0, 1, order+2]
        z_perm = z.reshape(8, 18)[:, perm].ravel()
        err = max(rel(jv, v*expected), abs(jz-z @ expected),
                  abs(jz-r.vjp(z_perm, mask[order])),
                  rel(r.observe(mask[order]), r.observe(mask).reshape(8, 18)[:, perm].ravel()))
        out.append(dict(**key, case=case, v=v, lhs=lhs, rhs=rhs, dual=dual, mask_error=err,
                        passed=bool(max(dual, err) <= 1e-8)))
    return out


def archived_mapdl(x):
    items, base, hashes = [], {}, {}
    for job, mode in zip(("job01", "job11", "job12", "job13"), "HMAG"):
        folder = SOURCE/"apdl"/job
        for name in ("result.json", "modal.npz"):
            hashes[job+"/"+name] = sha(folder/name)
        receipt = json.loads((folder/"result.json").read_bytes())
        d = 0. if mode == "H" else ANCHOR
        require(receipt["tag"] == "dev_C1_S5_01" and receipt["mode"] == mode
                and receipt["member_id"] == (None if mode == "H" else "2934")
                and receipt["d"] == d and receipt["modal"], "MAPDL key")
        r = solve_modal(x, "2934", "M" if mode == "H" else mode, d)
        row = dict(job=job, mode=mode, member="2934" if d else "", d=d)
        with np.load(folder/"modal.npz", allow_pickle=False) as archive:
            require(np.array_equal(r.free, archive["free"]), "MAPDL equation order")
            K, M = (sp.csc_matrix(archive[k]) for k in ("Kff", "Mff"))
            for key, actual, pred in (("K", K, r.Kff), ("M", M, r.Mff)):
                if mode == "H":
                    base[key] = actual, pred
                row[key+"_rel"] = rel(pred, actual, snorm)
                ac0, pr0 = base[key]
                row["delta_"+key] = float(snorm((pred-pr0)-(actual-ac0))/snorm(ac0))
            f, U = archive["f_Hz"], archive["phi"]
            row["residual"], row["orth_error"] = quality(K, M, (2*np.pi*f)**2, U)
            row.update(compare_modes(r, f, U))
            row["n_roots"], row["primary"] = len(f), r.groups[-1][1]
            row["passed"] = max(row[k] for k in ("K_rel", "M_rel", "delta_K", "delta_M")) <= 1e-8
        items.append(row)
    return items, hashes


def main():
    from fixtures import controls, cluster_checks
    tic, cpu = perf_counter(), process_time()
    rng = np.random.default_rng(2505)
    tables = {name: [] for name in ("states", "matrices", "tangents", "duality", "mechanism", "alignment")}
    sources = {}
    for tag, member in CASES.items():
        x, sources[tag] = nominal(tag)
        centers = {}
        for mech in "MAG":
            element = independent_element(x, member, mech)
            states = {}
            for d in GRID:
                t = perf_counter()
                r = states[d] = solve_modal(x, member, mech, d)
                dt = perf_counter()-t
                n = r.groups[-1][1]
                row = dict(tag=tag, member=member, mechanism=mech, d=d, n_free=len(r.free),
                           total_kg=r.total_kg, mx=r.translated_kg[0], my=r.translated_kg[1],
                           mz=r.translated_kg[2], condition=r.condition, residual=r.residual,
                           orth_error=r.orth_error, primary=n, witness_gap=r.f_Hz[n]/r.f_Hz[n-1]-1,
                           forward_s=dt, **{f"f{i+1}_Hz": f for i, f in enumerate(r.f_Hz)},
                           passed=r.residual <= 1e-6 and r.orth_error <= 1e-8)
                tables["states"].append(row)
            for d in POINTS:
                key = dict(tag=tag, member=member, mechanism=mech, d=d)
                r = centers[mech, d] = states[d]
                matrices, tangents = check_tangent(key, r, states, element)
                tables["matrices"].append(matrices)
                tables["tangents"].extend(tangents)
                tables["alignment"].extend(check_alignment(key, r, states))
                tables["duality"].extend(check_duality(key, r, rng))
            if tag == "dev_C2_S1_01" and mech == "G":
                tables["signed_adjoint"] = signed_adjoint(states)
            print(tag, member, mech, "checked", flush=True)
        for d in POINTS:
            m, a, g = (centers[mech, d] for mech in "MAG")
            row = dict(tag=tag, member=member, d=d, **compare_modes(a, g.f_Hz, g.phi),
                       ag_K=rel(a.Kff, g.Kff, snorm), ag_M=rel(a.Mff, g.Mff, snorm),
                       ag_jvp=rel(a.jvp(), g.jvp()), ma_K=rel(m.Kff, a.Kff, snorm),
                       ma_mass_kg=m.total_kg-a.total_kg,
                       ma_max_abs_Hz=max(abs(m.f_Hz[:8]-a.f_Hz[:8])))
            if d == 0:
                compare_modes(m, a.f_Hz, a.phi)
            row["passed"] = bool(max(row[k] for k in ("ag_K", "ag_M", "ag_jvp", "ma_K")) < 1e-10
                                 and abs(row["ma_mass_kg"]+d*a.dmass_kg) <= 1e-8)
            tables["mechanism"].append(row)
        if tag == "dev_C2_S1_01":
            tables["controls"] = controls(x, centers)
    tables["clusters"], extra = cluster_checks()
    tables["controls"].extend(extra)
    tables["mapdl"], hashes = archived_mapdl(x)
    for name, rows in tables.items():
        table(name, rows)
    counts = {k: dict(total=len(rows), failures=sum(not r["passed"] for r in rows))
              for k, rows in tables.items()}
    for k in ("raw_lam", "raw_Hz", "projected_lam", "projected_Hz", "shape"):
        rows = tables["tangents"]
        counts[k] = dict(total=len(rows), failures=sum(not row[k+"_pass"] for row in rows),
                         max_fine=max(row[k+"_fine"] for row in rows))
    memory = psutil.Process().memory_info()
    report = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                  threads=1, seed=2505, points=POINTS, steps=STEPS, cases=CASES,
                  dev_inputs=sources, archived_mapdl=hashes, counts=counts,
                  seconds=perf_counter()-tic, cpu_s=process_time()-cpu,
                  peak_working_MiB=getattr(memory, "peak_wset", memory.rss)/2**20,
                  files={p.name: sha(p) for p in sorted(HERE.iterdir()) if p.suffix in (".csv", ".py")})
    (HERE/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(json.dumps(counts, indent=2))
    require(all(not counts[k]["failures"] for k in tables), "failed modal controls/checks")


if __name__ == "__main__":
    main()
