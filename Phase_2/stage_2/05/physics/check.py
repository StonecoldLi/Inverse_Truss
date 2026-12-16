"""Structural non-identifiability controls. Only the FP64 FE branch and nominal inputs."""
from pathlib import Path
from time import perf_counter as now
import sys

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from records05 import CONFIG, need, np, sha, write
from gate import LOADS, Mask, Model, forward, layout, nominal_model, observe
from numpy.linalg import norm

D = 0.10
FLOORS = CONFIG["relative_floor"]


def compare(row, prefix, reference, candidate):
    """No cross-channel norms. Components in m or N throughout."""
    for q, x, y, floor in zip("uNR", reference, candidate, FLOORS, strict=True):
        row[f"{prefix}_{q}_ref"] = norm(x)
        row[f"{prefix}_{q}_abs"] = norm(y-x)
        row[f"{prefix}_{q}_rel"] = norm(y-x) / max(norm(x), floor)


def max_residual(*solutions):
    return max(stage["residual"] for s in solutions for stage in s.trace)


def mirror():
    """Two statically determinate bars, both base nodes pinned. Apex Y is restrained."""
    start = now()
    nodes = np.array([[-1., 0., 0.], [1., 0., 0.], [0., 0., 1.]])
    fields = dict(xyz_m=nodes, connectivity=np.array([[0, 2], [1, 2]]),
                  node_ids=np.array(["1", "2", "3"]), member_ids=np.array(["1", "2"]),
                  member_role=np.array(["web", "web"]), fixed=np.array([0, 1, 2, 3, 4, 5, 7]),
                  free=np.array([6, 8]), area_m2=np.full(2, 1e-3), E_Pa=np.full(2, 2e11),
                  density_kg_m3=np.full(2, 7850.), length_m=np.full(2, np.sqrt(2)),
                  ball_mass_kg=np.zeros(3), other_mass_kg=np.zeros(3),
                  gravity_m_s2=np.array([0., 0., -9.81]))
    # Load slots required by the schema stay empty. Only the declared point load is used.
    fields.update({name: np.zeros_like(nodes) for name in LOADS})
    a = Model("unit_V", fields)
    P, k = 1e5, 2e8/np.sqrt(2)
    load = ("point", "3", "Z", -P)
    base = forward(a, "M", {}, load)
    left, right = (forward(a, "M", {i: D}, load) for i in ("1", "2"))
    z = Mask(a, [("u", "3", "Z", "mm")], baseline_visible=True)
    xz = Mask(a, [("u", "3", i, "mm") for i in "XZ"], baseline_visible=True)
    full = Mask(a, layout(a, "full"))
    rows = []
    for i, sign, s in (("1", 1, left), ("2", -1, right)):
        expect = -P/(2*k) * np.array([sign*D/(1-D), 1/(1-D)+1])
        slope = -P/(2*k*(1-D)**2) * np.array([sign, 1.])
        N = np.full(2, -P / np.sqrt(2))
        R = P/2 * np.array([1., 0., 1., -1., 0., 1., 0.])
        du, dN, dR = s.jvp({i: 1.})
        row = dict(member=i, ux_mm=observe(s, xz)[0], uz_mm=observe(s, z)[0],
                   delta_uz_mm=observe(s, z, baseline=base)[0], dux_mm=du[0]*1000, duz_mm=du[1]*1000,
                   u_error_m=norm(s.y[0]-expect), N_error_N=norm(s.y[1]-N), R_error_N=norm(s.y[2]-R),
                   du_error_m=norm(du-slope), dN_error_N=norm(dN), dR_error_N=norm(dR))
        need(max(row["u_error_m"], row["du_error_m"]) <= 1e-14 and
             max(row["N_error_N"], row["R_error_N"], row["dN_error_N"], row["dR_error_N"]) <= 1e-8,
             "V truss analytical check")
        rows.append(row)
    J = np.stack([base.jvp({i: 1.}, xz) for i in ("1", "2")], axis=1)
    z_only = np.array([base.jvp({i: 1.}, z)[0] for i in ("1", "2")])
    full_delta = observe(left, full)-observe(right, full)
    rank_xz = int(np.linalg.matrix_rank(J))
    rank_z = int(np.linalg.matrix_rank(z_only[None, :]))
    need(np.array_equal(J[1], z_only) and rank_xz == 2 and rank_z == 1
         and abs(z_only[0]-z_only[1]) < 1e-12 and abs(z_only[0]) > 1e-2, "mask sensitivity")
    need(abs(rows[0]["uz_mm"]-rows[1]["uz_mm"]) <= 1e-12
         and abs(rows[0]["duz_mm"]-rows[1]["duz_mm"]) <= 1e-12
         and abs(full_delta[0]) > 1e-2 and abs(full_delta[1:]).max() < 1e-10, "mirror")
    return dict(tag=a.tag, point=load, d=D, rods=rows, mask_z=z.rows, mask_xz=xz.rows,
                mask_full=full.rows, diff_full_mm_kN=full_delta, J0_mm=J, rank_z=rank_z, rank_xz=rank_xz,
                residual=max_residual(base, left, right), seconds=now()-start)


def zero_force(a, member):
    """A deliberately designed null load. Only healthy FE responses set the coefficients."""
    start = now()
    j = a.members[member]
    nD, nW = [forward(a, "H", {}, load).y[1][j] for load in ("D", "W+X")]
    scale = np.hypot(nD, nW)
    need(min(abs(nD), abs(nW)) > 1., "nontrivial cancellation")
    spec = {"D": -nW/scale, "W+X": nD/scale}
    b = forward(a, "M", {}, spec)
    s = forward(a, "M", {member: D}, spec)
    V = {member: 1.}
    j0, j1 = b.jvp(V), s.jvp(V)
    c = forward(a, "M", {}, "C06")
    d = forward(a, "M", {member: D}, "C06")
    r = dict(tag=a.tag, member=member, d=D, N_D_N=nD, N_WX_N=nW, wD=spec["D"], wWX=spec["W+X"],
             free_force_N=norm(b.F[a.f]), N0_N=b.y[1][j], N10_N=s.y[1][j], N0_C06_N=c.y[1][j])
    compare(r, "null", b.y, s.y)
    compare(r, "C06", c.y, d.y)
    for q, y, p0, p1, floor in zip("uNR", b.y, j0, j1, FLOORS, strict=True):
        r[f"J0_{q}"] = norm(p0)
        r[f"J10_{q}"] = norm(p1)
        need(max(r[f"null_{q}_rel"], max(norm(p0), norm(p1))/max(norm(y), floor)) < 1e-10,
             "expected null direction")
    need(r["free_force_N"] > 1e3 and max(abs(r["N0_N"]), abs(r["N10_N"])) < 1e-6
         and r["C06_N_abs"] > 10., "zero force negative and positive controls")
    r.update(residual=max_residual(b, s, c, d), seconds=now()-start)
    return r


def dense_reference(a, j, mode, load, d):
    """Small fixture only. Independently assemble 6x6 bar matrices, D coefficient one."""
    x = a.x
    left, right = x["connectivity"].T
    dx = x["xyz_m"][right] - x["xyz_m"][left]
    length = norm(dx, axis=1)
    axes = dx / length[:, None]
    area, modulus = x["area_m2"].copy(), x["E_Pa"].copy()
    f = load.copy()
    if mode == "M":
        modulus[j] *= 1-d
    if mode in ("A", "G"):
        area[j] *= 1-d
    if mode == "G":
        loss = (x["area_m2"][j]-area[j])*length[j]*x["density_kg_m3"][j]
        f[x["connectivity"][j]] -= .5*loss*x["gravity_m_s2"]
    k = area*modulus/length
    K = np.zeros((f.size, f.size))
    for p, q, axis, coef in zip(left, right, axes, k, strict=True):
        idx = np.r_[3*p:3*p+3, 3*q:3*q+3]
        direction = np.r_[-axis, axis]
        K[np.ix_(idx, idx)] += coef*np.outer(direction, direction)
    f = f.ravel()
    u = np.zeros_like(f)
    u[a.f] = np.linalg.solve(K[np.ix_(a.f, a.f)], f[a.f])
    U = u.reshape(-1, 3)
    N = k*np.sum((U[right]-U[left])*axes, axis=1)
    return u[a.f], N, (K@u-f)[a.c]


def zero_force_gravity():
    """The two restrained endpoints of a zero-force bar can carry a direct -delta F signal."""
    start = now()
    a = nominal_model("dev_C2_S1_01")
    x, member = a.x, "2"
    j = a.members[member]
    ends = x["connectivity"][j]
    z_dofs = 3*ends+2
    need(list(x["node_ids"][ends].astype(str)) == ["1", "8"] and np.isin(z_dofs, a.c).all(),
         "changed member/support map")
    dead, live = x["H__basis__D_F"], x["H__basis__Lr_F"]
    nD, nL = [dense_reference(a, j, "H", f, 0.)[1][j] for f in (dead, live)]
    # Reconstruct the cancellation independently but replay exactly the published coefficient.
    w = -1.4342831591030911
    need(min(abs(nD), abs(nL)) > 1 and abs(-nD/nL-w) < 1e-12, "D and Lr cancellation")
    spec, load = {"D": 1., "Lr": w}, dead+w*live
    base = forward(a, "H", {}, spec)
    raw = dense_reference(a, j, "H", load, 0.)
    tip = Mask(a, [("R", node, "Z", "N") for node in ("1", "8")], baseline_visible=True)
    other = Mask(a, [("R", str(x["node_ids"][i//3]), "XYZ"[i%3], "N")
                     for i in a.c if i not in z_dofs], baseline_visible=True)
    rows = []
    for mode in "MAG":
        t = now()
        sol = forward(a, mode, {member: D}, spec)
        ref = dense_reference(a, j, mode, load, D)
        row = dict(tag=a.tag, member=member, mode=mode, d=D, N_D_N=nD, N_Lr_N=nL,
                   wD=1., wLr=w, N0_N=base.y[1][j], N10_N=sol.y[1][j],
                   dense_N0_N=raw[1][j], dense_N10_N=ref[1][j])
        compare(row, "delta", base.y, sol.y)
        compare(row, "dense_delta", raw, ref)
        compare(row, "H_check", raw, base.y)
        compare(row, "check", ref, sol.y)
        need(max(abs(y[1][j]) for y in (base.y, sol.y, raw, ref)) < 1e-8, "bar force")
        for q, floor in zip("uNR", CONFIG["signal_floor"], strict=True):
            tau = max(.001*norm(raw["uNR".index(q)]), floor)
            row["tau_"+q] = tau
            row["strong_"+q] = bool(row["dense_delta_"+q+"_abs"] > tau)
            need(row["strong_"+q] == (mode == "G" and q == "R")
                 and max(row[k+q+"_rel"] for k in ("H_check_", "check_")) <= 1e-12,
                 "dense comparison and offline signal")
        # No displacement-mediated signal. The analytic reaction slope is minus the
        # change of applied gravity per unit severity on the two supported Z DOFs.
        expected = np.zeros(3*a.n)
        if mode == "G":
            expected[z_dofs] = .5*a.mass0[j]*x["gravity_m_s2"][2]
        dF = sol.F-base.F
        delta_R = sol.y[2]-base.y[2]
        tips = observe(sol, tip, baseline=base)
        rest = observe(sol, other, baseline=base)
        direction, weights = {member: 1.}, np.array([1., .5])
        du, dN, dR = sol.jvp(direction)
        masked = sol.jvp(direction, tip)
        adj = sol.vjp(weights, tip)[j]
        row.update(R1_Z_N=tips[0], R8_Z_N=tips[1], R_other_components=len(rest),
                   R_other_abs_N=norm(rest), delta_F_free_N=norm(dF[a.f]),
                   direct_R_abs_N=norm(dF[a.c]), internal_R_abs_N=norm(delta_R+dF[a.c]),
                   J_u_m=norm(du), J_N_N=norm(dN), J_R_N=norm(dR),
                   J_R1_Z_N=masked[0], J_R8_Z_N=masked[1], VJP_N=adj,
                   expected_J_R_Z_N=expected[z_dofs[0]], residual=max_residual(base, sol))
        need(max(row["delta_u_abs"], norm(du)) <= 1e-12 and
             max(row["delta_N_abs"], norm(dN), norm(rest), norm(dF+D*expected),
                 norm(delta_R+dF[a.c]), norm(tips-D*expected[z_dofs]),
                 norm(dR-expected[a.c]), norm(masked-expected[z_dofs]),
                 abs(adj-weights@expected[z_dofs]), norm(sol.jvp(direction, other))) <= 1e-8,
             "direct reaction, mask or derivative")
        row.update(passed=True, seconds=now()-t)
        rows.append(row)
    return rows, now()-start


def axial_equivalence(a, member, load):
    """Static M/A comparison at identical EA and fixed F. Verify mass change independently."""
    start = now()
    V = {member: 1.}
    m, area = [forward(a, mechanism, {member: D}, load) for mechanism in "MA"]
    row = dict(tag=a.tag, member=member, load=load, d=D)
    # Probe each branch against nominal E and A independently of the common K assembly.
    E, A, L = (a.x[name] for name in ("E_Pa", "area_m2", "length_m"))
    factor = 1-D*a.vector(V)
    need(np.allclose(m.k, (factor*E)*A/L, rtol=1e-14, atol=0)
         and np.allclose(area.k, E*(factor*A)/L, rtol=1e-14, atol=0)
         and np.array_equal(m.mass, a.mass0) and np.array_equal(area.mass, factor*a.mass0)
         and np.array_equal(m.F, a.load(load)[0]), "nominal M/A branches")
    compare(row, "y", m.y, area.y)
    compare(row, "J", m.jvp(V), area.jvp(V))
    km, mm, fm = m.matrix_jvp(V)
    ka, ma, fa = area.matrix_jvp(V)
    row.update(k_diff=norm(m.k-area.k), F_diff=norm(m.F-area.F),
               dK_diff=norm((km-ka).data), dF_diff=norm(fm-fa),
               mass_lost_kg=(m.mass-area.mass).sum(), M_diff_kg=norm((m.M-area.M).data),
               dM_M_kg=norm(mm.data), dM_A_kg=norm(ma.data))
    mass = a.mass0[a.members[member]]
    # Each translation contributes a local [[2,1],[1,2]] * mass/6 block.
    expected = mass*np.sqrt(30)/6
    need(max(v for k, v in row.items() if k.endswith(("_rel", "_diff"))) <= 1e-12, "M/A static")
    need(row["dM_M_kg"] == 0. and
         np.allclose([row["mass_lost_kg"], row["M_diff_kg"], row["dM_A_kg"]],
                     [D*mass, D*expected, expected], rtol=1e-12, atol=1e-12), "M/A mass")
    row.update(residual=max_residual(m, area), seconds=now()-start)
    return row


def main():
    start = now()
    result = mirror()
    nulls, pairs = [], []
    for tag, member in CONFIG["development"].items():
        a = nominal_model(tag)
        nulls.append(zero_force(a, member))
        pairs.extend(axial_equivalence(a, member, load) for load in ("C06", "W+X"))
    gravity, gravity_s = zero_force_gravity()
    need(len(nulls) == 3 and len(pairs) == 6, "development coverage")
    write(OUT/"mirror.json", result)
    write(OUT/"zero_force.csv", nulls)
    write(OUT/"zero_force_G.csv", gravity)
    write(OUT/"same_EA.csv", pairs)
    write(OUT/"run.json", dict(method="FE CPU FP64", wall_s=now()-start, d=D, fixture=1,
                               zero_force=len(nulls), same_EA=len(pairs), status="passed",
                               zero_force_G=len(gravity), zero_force_G_s=gravity_s,
                               nominal_manifest=sha(OUT.parent/"nominal/manifest.json"),
                               design=sha(OUT.parent/"design.json"), script=sha(Path(__file__))))
    print("mirror, zero-force, M/A, direct gravity reaction:", 1, len(nulls), len(pairs), len(gravity), "passed")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        write(OUT/"run.json", dict(status="failed", error=repr(exc)))
        raise
