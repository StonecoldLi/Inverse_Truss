"""D-only offline replay of the real scan and a third closed-form load audit. No solver."""

from collections import Counter
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json
import numpy as np

from . import campaign, plan, records
from .plan import ctl, dump, plain, require
from ..p2_schema.gate_guard import GateError
from ..p2_mechanics import loads


class _CoreComplete(Exception):
    """End the controlled run after all 108 pairs, before FE gradients."""


class _FixtureMeter:
    def begin(self, name, **kwargs):
        if name == "derivatives_0":
            raise _CoreComplete

    def end(self):
        pass

    def tick(self, *args):
        pass


class _AlwaysAccept(dict):
    """Override only the selector's read, keeping the logged strength fields intact."""
    def __getitem__(self, name):
        return True if name == "dual" else super().__getitem__(name)


def _exercise(kind, mutant=False):
    # Deliberately unsorted: lexical order visits 10 before 2. Member 11 is a sentinel.
    ids = ["10", "3", "11", "2", "1"]
    core = ["1", "2", "10" if kind == "hit" else "11"]
    values = {"1": (2e-6, 9.), "2": (1e-6, 10.), "3": (0., 0.),
              "10": (4e-6, 11.), "11": (5e-6, 12.)}
    order = ["1", "2", "3", "10"]
    if kind == "none":
        order.append("11")
        values = {bar: (0., 0.) for bar in ids}
    elif kind in ("single", "equal"):
        values["1"] = (2e-6, 0.) if kind == "single" else (1e-6, 10.)
        values["2"] = (0., 12.)
    roles = "T"*12+"V"*6+"B"*6+"R"*12
    rows = [dict(geometry_id=f"geom{i}", config=f"config{i}", role=role, seat_id=f"seat_{i:02d}",
                 closure_group_id=f"group{i}", parent_design_id=f"design{i}", use=role, core=list(core))
            for i, role in enumerate(roles)]
    data = dict(rows=rows, seats=rows)
    jobs, scans, writes = [], [], {}
    created = Counter()

    class Harness(campaign.Campaign):
        # run_all, choose, pair, register, plan.planned and records.strength are exercised in situ.
        def calculate(self, i, mode="H", bar=None, d=0., *, scan=False):
            tag = campaign.state_name(i, mode, bar, d)
            if tag in self.cache:
                # Call the actual production cache-hit path.
                return super().calculate(i, mode, bar, d, scan=scan)
            if scan:
                require((i, mode, d) == (0, "M", .25) and jobs == [1], "scan_position")
                scans.append(bar)
            created[tag] += 1
            row = rows[i]
            st = plan.state(row["config"], mode, bar, d)
            u, n = values.get(bar, (0., 0.))
            m = dict(member_ids=ids, member=bar, mode=mode, d=d, target=ids.index(bar) if bar else None,
                     node_ids=["1"], free=[0], roles=[plan.ROLES[core.index(b)] if b in core else "web" for b in ids])
            sol = {"C06": {"u": np.array([u, 0., 0.]), "N": np.array([n, 0., 0., 0., 0.])}}
            keys = [*plan.BASE, "C06", "OOD"] if mode == "H" else ["C06"]
            if i == 0 and bar == "10" and kind != "none":
                keys.append("W+X")
            item = dict(m=m, tag=tag, seat=row, row=row, sol=sol, st=st, wall=.125,
                        loads={k: np.array([0., 0., -1.]) for k in keys},
                        keys=[plan.key(row["geometry_id"], row["config"], st, k) for k in keys])
            if not scan:
                self.register(item)
            return item

        def pair(self, healthy, damaged):
            row = super().pair(healthy, damaged)
            return _AlwaysAccept(row) if mutant and not hasattr(self, "anchor") else row

        def run_job(self, n, item):
            jobs.append(n)
            if n == 1:
                self.scenario["H"] = item

        def deltas(self):
            pass

    c = Harness(Path("in_memory_only"), data, _FixtureMeter(), {"tests_pass": 0})
    def capture(path, obj):
        require(path.name not in writes, "duplicate_lock")
        writes[path.name] = obj

    stop = None
    with patch.object(campaign, "dump", capture):
        try:
            c.run_all()
        except ValueError as exc:
            if str(exc) != "no_dual_strong":
                raise
            stop = str(exc)
        except _CoreComplete:
            stop = "core_complete"
    log = c.t["anchor_scan"]
    require(scans == order and [r["member_id"] for r in log] == order and c.c["scans"] == len(order),
            "scan_order")
    for j, r in enumerate(log, 1):
        u, n = values[order[j-1]]
        require((r["ordinal"], r["elapsed_s"], r["u_healthy_norm"], r["N_healthy_norm"],
                 r["u_delta"], r["N_delta"], r["u_tau"], r["N_tau"], r["u_strong"], r["N_strong"], r["dual"])
                == (j, .125, 0., 0., u, n, 1e-6, 10., u > 1e-6, n > 10., u > 1e-6 and n > 10.),
                "scan_decision")
    evidence = dict(trials=log, simulated_jobs=jobs, mapdl_starts=0, stop=stop, core=c.c["core"])
    if kind == "none":
        require(stop == "no_dual_strong" and jobs == [1] and not hasattr(c, "anchor") and
                "expected_locked.json" not in writes and c.c["core"] == 0 and not c.t["anchor_manifest"],
                "scan_stop")
        return evidence | dict(actual=stop, jobs_after_stop=0)
    expected = 625 if kind == "hit" else 626
    locked = writes["expected_locked.json"]
    require(stop == "core_complete" and c.anchor == locked["anchor"] == "10" and
            jobs == list(range(1,13)) and c.c["main_expected"] == len(locked["main"]) == expected and
            c.c["overlap"] == locked["overlap"] == int(kind == "hit"), "scan_lock")
    pairs = c.t["damaged_pairs_manifest"]
    require(len(pairs) == c.c["core"] == 108 and len({tuple(r["damaged_key"]) for r in pairs}) == 108
            and [(r["seat_id"], r["member_id"]) for r in pairs] ==
            [(r["seat_id"], b) for r in rows for b in core], "scan_core")
    # The gradient portion is planned only. No synthetic derivative is treated as a result.
    registered = {tuple(k) for k in locked["main"] if k[2] in {v[2] for v in c.main}}
    require(len(c.main) == len(set(c.main)) == expected-152 and set(c.main) == registered and
            max(created.values()) == 1 and
            all(campaign.state_name(0, "M", b, .25) in c.cache for b in ("1", "2", "10")) and
            all(c.main.count(tuple(r["damaged_key"])) == 1 for r in pairs), "scan_reuse")
    return evidence | dict(actual="skip" if kind in ("single", "equal") else str(expected),
                           main=len(locked["main"]), registered=len(c.main), overlap=locked["overlap"],
                           selected=c.anchor, weak_core_reused=["1", "2"])


def scan_fixture(kind):
    if kind != "mutant":
        return _exercise(kind)
    try:
        _exercise("miss", mutant=True)
    except GateError as exc:
        if str(exc) == "scan_order":
            return dict(actual=str(exc), mutation="always accept first candidate", mapdl_starts=0)
        raise
    raise GateError("scan_mutation_not_detected")


def load_fixture(kind):
    # 2 x 1 m, two non-coplanar triangles. Node 1 is restrained; the half-snow
    # integral at nodes (00,01,10,11) is exactly (11,7,1,5)/24 square metres.
    ids = list("1234")
    xyz = np.array([[-1.,-.5,.25],[-1.,.5,.5],[1.,-.5,.75],[1.,.5,1.25]])
    edges = np.array([[0,1],[0,2],[1,3],[2,3]])
    grid = [dict(id=v, layer="upper", i=j//2, j=j%2) for j,v in enumerate(ids)]
    members = [dict(id=str(k+1), ends=[ids[i],ids[j]]) for k,(i,j) in enumerate(edges)]
    surface = {"parameters":dict(ax_m=2., ay_m=1., Lx_m=2., Ly_m=1.)}
    record = dict(l1=dict(node_ids=ids, xyz_m=xyz, members=members, surface=surface), node_grid=grid)
    seat = dict(m=1,n=1)
    model = dict(xyz=xyz, node_ids=ids, edges=edges, rho=np.full(4,7850.), fixed=np.arange(3),
                 Aweight=np.full(4,np.pi/4*(.159**2-.147**2)),
                 L=np.linalg.norm(xyz[edges[:,0]]-xyz[edges[:,1]],axis=1), Lchar=2., mode="H", d=0.)
    ref, regions, _ = loads.closed_form_reference(record, seat)
    require(np.allclose(ref["S_half"]["snow"][2::3], [-275.,-175.,-25.,-125.], rtol=0,atol=1e-10),
            "analytic_snow_integral")
    cases = {"coefficient": ("D", "roof_dead_surface_force"), "normal": ("W+X","suction"),
             "support": ("Lr", "roof_live")}
    errors, variants, rejects = [], [], []
    for independent in (False, True):
        parts, _, meta = loads._integration(model,record,seat,independent)
        if kind != "clean":
            b,p = cases[kind]
            v = parts[b][p].reshape(-1,3)
            if kind == "coefficient":
                v *= 301./300.
            elif kind == "support":
                v[0] = 0.
            else:
                meta["normal"] = meta["normal"][::-1].copy()
                v.fill(0.)
                for tri, n, area in zip(meta["triangles_zero_based"],meta["normal"],meta["actual_area_m2"]):
                    v[tri] += n*area*(350./3.)
            variants.append(v.copy())
        rows = loads._audit(model,parts,ref,regions)
        failed = [r for r in rows if not r["passed"]]
        require(len(rows)==15 and [(r["basis"],r["component"]) for r in failed] ==
                ([] if kind=="clean" else [cases[kind]]), "analytic_wrong_failure")
        if failed:
            require(failed[0]["nodal_rel"]>1e-10,"analytic_wrong_stat")
        errors.append({k:max(r[k] for r in rows) for k in ("nodal_rel","resultant_rel","moment_rel")})
        try:
            loads.check_closed_form(model,record,seat,parts,meta)
        except ValueError as exc:
            require(str(exc)==("analytic_surface_mismatch" if kind=="normal" else
                               "analytic_load_component_balance"),"unexpected_load_guard")
            rejects.append(str(exc))
    shared = float(np.linalg.norm(variants[0]-variants[1])) if variants else None
    require((kind=="clean" and not rejects) or (kind!="clean" and len(rejects)==2 and shared==0.),
            "load_common_fault")
    return dict(actual="pass" if kind=="clean" else ".".join(cases[kind]), errors=errors,
                between_faulty_vectors_N=shared, rejected_by=rejects, analytic_half_snow_N=[-275,-175,-25,-125])


def _terms(l3, ids):
    require(l3["node_order"]==ids and [b["id"] for b in l3["bases"]]==list(plan.BASE), "load_order")
    result = {}
    for basis in l3["bases"]:
        b = basis["id"]
        parts = result[b] = {}
        for item in basis["components"]:
            src = item["physical_source"]
            values = np.asarray(item["force_N"],dtype=float)
            if src == "self_weight":
                components = {key:np.asarray(val,dtype=float) for key,val in item["part_forces_N"].items()}
                require(b=="D" and set(components)=={"bare_member_weight","ball_weight","other_nodal_weight"}
                        and not parts and np.allclose(sum(components.values()),values,rtol=1e-10,atol=1e-10),
                        "weight_components")
                parts.update(components)
            else:
                require(src not in parts, "duplicate_load_component")
                parts[src] = values
        require(all(v.shape==(len(ids),3) and np.isfinite(v).all() for v in parts.values())
                and np.allclose(sum(parts.values()),basis["actual_force_N"],rtol=1e-10,atol=1e-10),
                "basis_components")
    return result


def _audit_loads(root, out):
    existing = plan.read_table(root/"load_balance.csv")
    index = {(r["state"],r["basis"],r["component"]):r for r in existing}
    state_tags = {row["state"] for row in plan.read_table(root/"spectrum_checks.csv")}
    require(len(index)==len(existing)==4470 and len(state_tags)==298 and {k[0] for k in index}==state_tags,
            "load_balance_keys")
    metrics = ("nodal_rel","resultant_rel","moment_rel")
    output, processed, max_surface = [], set(), 0.
    for i in range(36):
        sid = f"seat_{i:02d}"
        saved = records.read_record(root/"models"/(sid+".json.gz"))
        g, seat = saved["geometry"], saved["seat"]
        xyz = np.asarray(g["l1"]["xyz_m"])
        ids = g["l1"]["node_ids"]
        model = dict(xyz=xyz, node_ids=ids, Lchar=float(np.ptp(xyz[:,:2],axis=0).max()))
        nominal = loads.closed_form_reference(g,seat)
        with np.load(root/"models"/(sid+"_surfaces.npz"), allow_pickle=False) as surface:
            require(set(surface.files)==set(nominal[2]),"surface_terms")
            for field, expected in nominal[2].items():
                actual = surface[field]
                require(actual.shape==expected.shape and np.isfinite(actual).all(),"surface_shape")
                error = float(np.max(np.abs(actual-expected)))
                require(error <= (0. if field=="triangles_zero_based" else 1e-10), "surface_"+field)
                max_surface = max(max_surface,error)
        for tag in sorted(k for k in state_tags if k.startswith(f"s{i:02d}_")):
            folder = root/"states"/tag
            st = ctl.read_json(folder/"state.json")
            if st["self_weight_mode"]=="coupled_self_weight":
                member, = st["damage"]
                ref, regions, _ = loads.closed_form_reference(g,seat,member["member_id"],member["d"])
            else:
                require(st["self_weight_mode"]=="fixed_load","weight_mode")
                ref, regions, _ = nominal
            l3 = records.read_record(folder/"l3.json.gz")
            require(st["state_id"]==l3["state_id"] and seat["seat_id"]==sid, "load_identity")
            terms = _terms(l3,ids)
            require({(b,p) for b,row in terms.items() for p in row}==set(regions), "load_terms")
            for row in loads._audit(model,terms,ref,regions):
                key = (tag,row["basis"],row["component"])
                old = index[key]
                require(old["passed"]=="True" and row["passed"] and old["region"]==row["region"] and
                        all(0.<=float(old[m])<=1e-10 for m in metrics), "load_balance "+str(key))
                scale = max(row["S_N"],1.)
                torque = max(row["Lchar_m"]*row["S_N"],1.)
                checks = {k:float(np.linalg.norm(np.asarray(json.loads(old[k]))-row[k]))/den
                          for k,den in (("resultant_N",scale),("reference_resultant_N",scale),
                                        ("moment_Nm",torque),("reference_moment_Nm",torque))}
                for k in ("area_m2","S_N","Lchar_m","nodal_denom_N"):
                    checks[k] = abs(float(old[k])-row[k])/max(abs(row[k]),1.)
                require(all(v<=1e-10 for v in checks.values()),"load_ledger_values "+str(key))
                output.append(dict(state=tag,basis=key[1],component=key[2],passed=True,
                    ledger_max_rel=max(checks.values()),max_abs_N=row["max_abs_N"],
                    **{m:row[m] for m in metrics}))
                processed.add(key)
    require(processed==set(index) and len(output)==4470,"analytic_coverage")
    ctl.table(out/"analytic_loads.csv", output)
    return dict(passed=len(output), total=len(index), states=len(state_tags), surfaces=36,
                surface_max_abs=max_surface,
                maxima={m:max(row[m] for row in output) for m in (*metrics,"max_abs_N","ledger_max_rel")})


def audit(root:Path, out:Path):
    from . import controls
    start = perf_counter()
    rows, handlers = controls.cases()
    controls_list = [r for r in rows if r["case_id"].startswith(("D-ANCHOR-", "D-ANALYTIC-"))]
    require(len(controls_list)==10,"anchor_controls_inventory")
    dump(out/"anchor_load_plan.json",controls_list)
    evidence = []
    for case in controls_list:
        code = case["case_id"]
        tick = perf_counter()
        result = handlers[code]()
        path = "anchor_load_controls/"+code+".json"
        dump(out/path, result)
        require(result["actual"]==case["expected"],"control_failed "+code)
        evidence.append(case|dict(actual=result["actual"], passed=True,elapsed_s=perf_counter()-tick,log=path))
    ctl.table(out/"anchor_load_controls.csv",evidence)
    tick = perf_counter()
    result = _audit_loads(root,out)
    return plain(dict(checks=len(evidence),passed=len(evidence), controls_s=tick-start, loads_s=perf_counter()-tick,
                      loads=result, controls={r["case_id"]:r["actual"] for r in evidence},mapdl_starts=0))
