"""Six direct C06 spot checks. No new sampling, combinations campaign or APDL."""
import io
import numpy as np

from pilot00 import CFG, D, DIST, need
from score00 import relative
from Phase_2.src.p2_mechanics import sparse_fe as fe


def same(x, y, field):
    need(np.array_equal(x, y), "physical_mismatch:" + field)


def check_state(p, seat, member, mode):
    tag = "s" + seat[-2:] + ("_H" if mode == "H" else f"_{mode}_{member}_2500")
    if mode in ("A", "G"):
        p.audit(tag, anchor=True)
    else:
        p._authorize(tag, "C06")
    a = p.arc
    s = D / "states" / tag
    model = p._model(seat)
    g, n = model["geometry"], model["nominal"]
    unit = dict(source_force="N", source_length="m", source_mass="kg", source_stress="Pa",
                force_to_N=1., length_to_m=1., mass_to_kg=1., stress_to_Pa=1., target_system="SI")
    need(g["l0"]["units"] == unit and n["gravity_m_s2"] == [0., 0., -9.81], "units:" + tag)
    # Independent scalar assembly and endpoint recovery, with the original solution as reference.
    m = fe.build(g, model["seat"], mode, None if mode == "H" else member,
                 0. if mode == "H" else .25, independent=True)
    need(n["node_ids"] == m["node_ids"] and n["member_ids"] == m["member_ids"], "id_order:" + tag)
    j = m["member_ids"].index(member)
    ends = [n["node_ids"][i] for i in m["edges"][j]]
    supports = {(r["node_id"], r["axis"]) for r in n["supports"]}
    coords = [(node, ax) for node in n["node_ids"] for ax in "XYZ"]
    need(len(supports) == len(n["supports"]) and all(r["value_m"] == 0 for r in n["supports"])
         and supports == {coords[i] for i in m["fixed"]}, "support:" + tag)
    ms = a.obj(s / "model_state.json.gz")
    need(ms["state"] == a.obj(s / "state.json") and ms["configuration"] == n["mech_config_id"],
         "effective_state:" + tag)
    for k, field in (("E0", "E_Pa"), ("A0", "area_m2"), ("rho", "density_kg_m3"),
                     ("nominal_mass", "member_mass_kg"), ("ball_mass", "ball_mass_kg"),
                     ("other_mass", "other_mass_kg")):
        same(m[k], n[field], field)
    for k, field in (("E", "E_Pa"), ("A", "area_m2"), ("mass", "mass_kg"),
                     ("Aweight", "area_self_weight_m2")):
        same(m[k], ms[field], field)
    load = a.obj(DIST / "states" / tag / "l3.json.gz")
    dead = load["bases"][0]
    weight, = [c for c in dead["components"] if c["self_weight"]]
    need(dead["id"] == "D" and dead["solver_automatic_gravity"] is False
         and set(weight["part_forces_N"]) == {"bare_member_weight", "ball_weight", "other_nodal_weight"},
         "weight_parts:" + tag)
    for k, v in weight["part_forces_N"].items():
        same(np.ravel(v), m["parts"]["D"][k], k)
    w = np.array(weight["force_N"])
    same(w, sum(np.asarray(v) for v in weight["part_forces_N"].values()), "self_weight")
    f = m["forces"]
    F = f["D"] + .75*f["Lr"] + .45*f["W+X"]
    with np.load(io.BytesIO(a.get(s / "responses.npz")), allow_pickle=False) as z:
        true = {q: z["C06_" + q] for q in ("u", "N", "R")}
        actual = z["C06_F"]
    force_rel = np.linalg.norm(F - actual) / np.linalg.norm(actual)
    need(force_rel <= CFG["direct_rel_limit"], "C06_force:" + tag)
    balance = fe.check(m, actual, true)
    need(balance["passed"] and balance["maximum"] <= CFG["equilibrium_limit"], "equilibrium:" + tag)
    result = fe.solve(m, {"C06": F})["C06"]
    select = dict(u=m["free"], N=np.arange(len(m["L"])), R=m["fixed"])
    y = {q: true[q][idx] for q, idx in select.items()}
    if mode in ("H", "M"):
        x, label = p.inputs(tag), p.targets(tag)
        same(x["connectivity"], m["edges"], "ends")
        same(np.flatnonzero(x["supports"]), m["fixed"], "supports")
        same(x["E_Pa"]*(1-x["continuous_damage"]), m["E"], "damage_member")
        for q in y:
            same(y[q], label[q], q)
    deviations = []
    for q, idx in select.items():
        delta = relative(result[q][idx], y[q], q)
        need(delta["rel"] <= CFG["direct_rel_limit"], "direct:" + tag + ":" + q)
        pos = idx[delta["worst_index"]]
        worst = n["member_ids"][pos] if q == "N" else ".".join(coords[pos])
        deviations.append(dict(tag=tag, case="C06", channel=q, unit="m" if q == "u" else "N",
                               count=len(idx), **delta, worst_id=worst))
    mass = m["mass"].sum() + m["ball_mass"].sum() + m["other_mass"].sum()
    row = dict(tag=tag, mode=mode, member_id=member, ends="-".join(ends), bars=len(m["L"]),
               nodes=len(m["xyz"]), free=len(m["free"]), fixed=len(m["fixed"]),
               support_dofs=" ".join(".".join(coords[i]) for i in m["fixed"]),
               E_Pa=m["E"][j], area_m2=m["A"][j], weight_area_m2=m["Aweight"][j],
               EA_N=m["E"][j]*m["A"][j], member_mass_kg=m["mass"][j], total_mass_kg=mass,
               self_weight_z_N=w[:, 2].sum(), C06_Fz_N=actual[2::3].sum(), force_rel=force_rel,
               balance_max=balance["maximum"], passed=True)
    return row, deviations, actual, w, y, m["edges"][j]


def physics(p):
    details, errors = [], []
    for seat, (member, modes) in CFG["checks"].items():
        cache = {}
        for mode in modes:
            row, deviation, F, w, y, ends = check_state(p, seat, member, mode)
            cache[mode] = row, F, w, y
            h, F0, w0, _ = cache["H"]
            dm = -.25*h["member_mass_kg"] if mode in ("A", "G") else 0.
            need(abs(row["total_mass_kg"] - h["total_mass_kg"] - dm) < 1e-10, "mass_change")
            delta = np.zeros_like(w)
            if mode == "G":
                delta[ends, 2] = -9.81*dm/2
            for change in (w - w0, (F - F0).reshape(-1, 3)):
                need(np.linalg.norm(change - delta) <= 1e-10*max(np.linalg.norm(delta), 1.), "weight_change")
            row.update(delta_mass_kg=dm, delta_Fz_N=(F - F0)[2::3].sum(), MA_rel_max="")
            if mode == "A":
                m, Fm, _, ym = cache["M"]
                same(F, Fm, "MA_force")
                need(np.isclose(row["EA_N"], m["EA_N"], atol=0., rtol=1e-12), "MA_EA")
                row["MA_rel_max"] = max(relative(y[q], ym[q], q)["rel"] for q in y)
                need(row["MA_rel_max"] <= CFG["direct_rel_limit"], "MA_static")
            details.append(row)
            errors.extend(deviation)
    return details, errors
