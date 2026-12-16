"""In-memory controls and synthetic repeated/near-repeated matrix pencils."""
from dataclasses import replace
import numpy as np
from numpy.linalg import norm
from scipy import sparse as sp
from solver import (Modes, _eigen, _check_stiffness, quality, clusters,
                    solve_modal, require)
from validate import (GRID, POINTS, compare_modes, difference, metrics, rel, stencils,
                      principal_angle)


def control(name, actual, expected, value="", limit=""):
    return dict(control=name, actual=actual, expected=expected, value=value, limit=limit,
                passed=bool(actual == expected))


def rejected(name, func):
    try:
        func()
    except ValueError as exc:
        return control(name, "reject", "reject", str(exc))
    return control(name, "accept", "reject")


def metric(name, value, limit, expected="reject"):
    return control(name, "accept" if value <= limit else "reject", expected, value, limit)


def controls(x, centers):
    r = centers["A", .1]
    out = [
        rejected("wrong_length_units", lambda: solve_modal(dict(x, xyz_m=x["xyz_m"]*1e3),
                                                           "233", "A", .1)),
        rejected("overlapping_support", lambda: solve_modal(dict(x, fixed=r.free[:10]),
                                                            "233", "A", .1)),
        rejected("bad_member", lambda: solve_modal(x, "missing", "A", .1)),
        rejected("loss_one", lambda: solve_modal(x, "233", "A", 1.)),
        rejected("negative_loss", lambda: solve_modal(x, "233", "A", -.001)),
        rejected("unknown_mechanism", lambda: solve_modal(x, "233", "x", 0.)),
        rejected("fixed_sensor", lambda: r.observe(x["fixed"][:1])),
        rejected("duplicate_sensor", lambda: r.observe(np.repeat(r.free[0], 2))),
        rejected("weight_shape", lambda: r.vjp([1., 2.], r.free[:3])),
        rejected("negative_root", lambda: clusters(np.r_[-1., r.f_Hz[1:]], len(r.free))),
        rejected("near_singular", lambda: _check_stiffness(sp.diags([1e-11, 1.]))),
        rejected("shift_Hz_5pct", lambda: compare_modes(r, r.f_Hz*1.05, r.phi)),
        rejected("missing_witness", lambda: compare_modes(r, r.f_Hz[:8], r.phi[:, :8])),
        rejected("not_mass_normalized", lambda: quality(r.Kff, r.Mff, r.lam, 2*r.phi)),
    ]
    without = solve_modal(dict(x, ball_mass_kg=np.zeros_like(x["ball_mass_kg"]),
                               other_mass_kg=np.zeros_like(x["other_mass_kg"])), "233", "A", .1)
    out.append(rejected("omit_nodal_mass", lambda: compare_modes(r, without.f_Hz, without.phi)))
    poisoned = dict(x, true_d=np.nan, damaged_F=object(), truth=object(), actual_M=object(),
                    H__mass=object(), B_target=object(), scale=object())
    changed = solve_modal(poisoned, "233", "A", .1)
    out.append(metric("forbidden_fields_unused", max(rel(changed.jvp(), r.jvp()),
                      rel(changed.observe(), r.observe())), 1e-12, "accept"))
    # A reduced target with both endpoints free admits both rigid and opposite translations.
    index, = np.flatnonzero(x["member_ids"] == "233")
    i, j = x["connectivity"][index]
    dofs = np.r_[3*i:3*i+3, 3*j:3*j+3]
    rows = r._rows(dofs)
    C = -r.dMff[rows][:, rows].toarray()
    weight = -r.dmass_kg
    v = np.array([1., 0., 0., -1., 0., 0.])
    concentrated = np.diag(C.sum(axis=1))
    out.append(metric("consistent_rod", rel(v @ C @ v, weight/3), 1e-12, "accept"))
    out.append(metric("lumped_same_total", rel(abs(v) @ concentrated @ abs(v), weight),
                      1e-12, "accept"))
    out.append(metric("lumped_opposite", rel(v @ concentrated @ v, weight/3), 1e-12))
    # Replace only the derivative operator. Compare against the actual two-sided solves.
    missing_mass = replace(r, dMff=r.dMff*0.)
    plus, minus = (solve_modal(x, "233", "A", .1+h) for h in (.0005, -.0005))
    fd_lam = (plus.lam[:8]-minus.lam[:8])/.001
    out.append(metric("omit_mass_term", rel(np.array([t.dlam for t in missing_mass.tangent]),
                                            fd_lam), 1e-5))
    m = centers["M", .1]
    wrong_m = replace(m, dMff=r.dMff)
    mass_slope = (m.Mff-centers["M", 0.].Mff)/.1
    out.append(metric("area_mass_in_M", sp.linalg.norm(wrong_m.dMff-mass_slope), 1e-8))
    omit_gauge = []
    for a, t in enumerate(r.tangent):
        u = r.phi[:, a]
        v = t.dU[:, 0] + .5*u*(u @ (r.dMff @ u))
        omit_gauge.append(abs(2*(u @ (r.Mff @ v))+u @ (r.dMff @ u)))
    out.append(metric("omit_mass_normalization", max(omit_gauge), 1e-8))
    z = np.random.default_rng(2505).standard_normal(r.observe(r.free[:9]).size)
    out.append(metric("wrong_mask_transpose", abs(r.jvp(1., r.free[:9]) @ z -
                      r.vjp(z, r.free[:9][::-1])), 1e-8))
    permute = np.arange(len(r.free))[::-1]
    bar = np.arange(len(x["member_ids"]))[::-1]
    keys = ("member_ids", "connectivity", "area_m2", "length_m", "density_kg_m3", "E_Pa")
    packet = dict(x, free=r.free[permute])
    packet.update({k: x[k][bar] for k in keys})
    permuted = solve_modal(packet, "233", "A", .1)
    # Compare in the original physical DOF order and local sign convention.
    restored = permuted.phi[permute]
    signs = np.sign(np.sum(r.phi*(r.Mff @ restored), axis=0))
    du = np.column_stack([t.dU for t in r.tangent])
    dup = np.column_stack([t.dU for t in permuted.tangent])
    err = max(rel(restored*signs, r.phi), rel(dup[permute]*signs[:8], du),
              rel(permuted.f_Hz, r.f_Hz))
    out.append(metric("reorder_members_free_rows", err, 1e-10, "accept"))
    wrong = r.phi.copy()
    wrong[:, [3, 7]] = wrong[:, [7, 3]]
    out.extend([
        rejected("alignment_wrong_nominal", lambda: without.aligned_to(r)),
        rejected("alignment_wrong_member", lambda: replace(r, member_id="2").aligned_to(r)),
        rejected("alignment_wrong_mechanism", lambda: centers["M", .1].aligned_to(r)),
        rejected("alignment_wrong_dof_order", lambda: replace(r, free=r.free[::-1]).aligned_to(r)),
        rejected("alignment_missing_witness", lambda: replace(
            r, f_Hz=r.f_Hz[:8], lam=r.lam[:8], phi=r.phi[:, :8]).aligned_to(r)),
        rejected("alignment_wrong_shape", lambda: replace(r, phi=wrong).aligned_to(r)),
    ])
    return out


def pencil(d, gap, center):
    # Deterministic SPD pencil. Doublets at 2/3 and 8/9 require extending past 8.
    rng = np.random.default_rng(2505)
    n = 12
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    f = np.array([1., 2., 2.*(1+gap), 3., 4., 5., 6., 7., 7.*(1+gap), 9., 10., 11.])
    M = np.diag(np.linspace(1., 2., n))
    U = np.sqrt(M) @ Q
    K = (U*(2*np.pi*f)**2) @ U.T
    b = rng.standard_normal(n)
    dK = -45*np.outer(b, b)/(b @ b)
    dM = np.zeros_like(M)
    dM[:6, :6] = -.02*np.kron([[2., 1.], [1., 2.]], np.eye(3))
    # Separate fixtures put the specified doublets at each stencil centre.
    K, M, dK, dM = map(sp.csc_matrix, (K+(d-center)*dK, M+(d-center)*dM, dK, dM))
    lam, hz, phi, groups = _eigen(K, M)
    return Modes("fixture", "A", d, np.arange(n), K, M, dK, dM, 0., 0., np.zeros(3),
                 lam, hz, phi, groups, _check_stiffness(K), *quality(K, M, lam, phi),
                 f"fixture-{gap}-{center}")


def cluster_checks():
    out, controls = [], []
    angle = .93
    Q = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    for gap in (0., .00025):
        for d in POINTS:
            states = {s: pencil(s, gap, d) for s in GRID if abs(s-d) < .003}
            require(all(r.groups == states[d].groups for r in states.values()),
                    "pencil crossed the cluster boundary")
            r = states[d]
            rules = list(stencils(states, d))
            require(r.groups[-1] == (7, 9) and r.groups[1] == (1, 3) and len(r.f_Hz) == 10,
                    "unexpected doublets")
            for idx, (a, b) in enumerate(r.groups):
                if b-a == 1:
                    continue
                U, t = r.phi[:, a:b], r.tangent[idx]
                changed = r.phi.copy()
                changed[:, a:b] = U @ Q
                rotated = replace(r, phi=changed).aligned_to(r)
                comparison = compare_modes(r, r.f_Hz, changed)
                obs = np.array([10, 3, 5, 8, 1])
                rot = max(rel(rotated.observe(obs), r.observe(obs)),
                          rel(rotated.jvp(dofs=obs), r.jvp(dofs=obs)))
                def projector(s):
                    aligned = s.aligned_to(r)
                    V = aligned.phi[:, a:b]
                    return V @ (aligned.Mff @ V).T
                P = projector(r)
                dP = (t.dU @ (r.Mff @ U).T + U @ (r.Mff @ t.dU+r.dMff @ U).T)
                # The public output must include the correct two mask axes for a block.
                start = sum(2+len(obs)**(1 if j-i == 1 else 2) for i, j in r.groups[:idx])+2
                cut = slice(start, start+len(obs)**2)
                mask_err = max(rel(r.observe(obs)[cut], P[np.ix_(obs, obs)].ravel()),
                               rel(r.jvp(dofs=obs)[cut], dP[np.ix_(obs, obs)].ravel()))
                z = np.zeros_like(r.observe(obs))
                z[cut] = np.random.default_rng(2505).standard_normal(len(obs)**2)
                dual = abs(r.jvp(-.72, obs) @ z + .72*r.vjp(z, obs))
                for obj, data in ((r, dP), (rotated, dP)):
                    pos = sum(2+12**(1 if j-i == 1 else 2) for i, j in obj.groups[:idx])+2
                    rot = max(rot, rel(obj.jvp()[pos:pos+144], data.ravel()))
                fd_p = difference(rules, lambda s: projector(s)-P)
                fd_l = difference(rules, lambda s: (s.lam[a:b]-r.lam[a:b]).mean())
                fd_f = difference(rules, lambda s: (s.f_Hz[a:b]-r.f_Hz[a:b]).mean())
                subspace = max(principal_angle(U, s.phi[:, a:b], r.Mff)
                               for rule in rules for _, s in rule)
                row = dict(gap=gap, d=d, first=a+1, last=b, n_primary=9, witness=10,
                           max_perturbed_angle=subspace, rotation_angle=comparison["max_angle"],
                           rotation_error=rot, mask_error=mask_err, dual=dual, residual=t.residual,
                           norm_derivative=t.norm_error, projector_norm=norm(dP))
                row.update(metrics("projector", dP, fd_p))
                row.update(metrics("mean_lam", t.dlam, fd_l))
                row.update(metrics("mean_Hz", t.df_Hz, fd_f))
                row["passed"] = bool(max(rot, mask_err, dual) <= 1e-8 and subspace <= 1e-3 and
                                     all(row[k+"_pass"] for k in ("projector", "mean_lam", "mean_Hz")))
                out.append(row)
                if d == 0. and a == 7 and gap:
                    controls.append(metric("omit_projector_dM", rel(dP-U @ (r.dMff @ U).T,
                                                                      fd_p[-1]), 1e-5))
                    controls.append(rejected("truncate_8_9", lambda: compare_modes(
                        r, r.f_Hz[:8], r.phi[:, :8])))
                    split = r.f_Hz.copy()
                    split[8] *= 1.002
                    controls.append(rejected("changed_gap_same_count", lambda: compare_modes(
                        r, split, r.phi)))
                    wrong = r.phi.copy()
                    wrong[:, [8, 9]] = wrong[:, [9, 8]]
                    controls.append(rejected("wrong_subspace", lambda: compare_modes(
                        r, r.f_Hz, wrong)))
                    controls.append(rejected("alignment_changed_gap", lambda:
                                             replace(r, f_Hz=split).aligned_to(r)))
                    controls.append(rejected("alignment_wrong_subspace", lambda:
                                             replace(r, phi=wrong).aligned_to(r)))
                    controls.append(metric("ordinal_pairing_after_rotation",
                                           np.max(1-np.diag(Q)**2), .01))
    return out, controls
