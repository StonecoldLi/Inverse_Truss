"""Gate D content reconciliation. No solver, fitting, or directory-hash shortcuts.

Rebuild table keys independently from the input contract, pinned seats, seed, original
members and anchor. The full audit checks response provenance and numeric content.
"""
from collections import Counter
import csv
import json
import math
from pathlib import Path

import numpy as np

from . import plan, records
from ..p2_mechanics import sparse_fe as fe
from ..p2_mechanics import regression, sensitivity


def _need(ok, reason):
    if not ok:
        raise ValueError(reason)


def _rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        names = reader.fieldnames
        data = list(reader)
    _need(names and len(names) == len(set(names)) and data and
          all(None not in r and None not in r.values() for r in data), path.name + ":malformed")
    return data


def _json(path):
    return plan.ctl.read_json(path)


def _npz(path):
    with np.load(path, allow_pickle=False) as source:
        data = dict(source)
        _need(len(data) == len(source.files) and data and all(x.size and np.isfinite(x).all()
              for x in data.values()), path.name + ":invalid_arrays")
        return data


def _match(table, row, expected, *, exact=False):
    """Check typed scalar serialization and nested JSON values, including bool vs int."""
    if exact:
        _need(set(row) == set(expected), table + ":columns:" + str(set(row) ^ set(expected)))
    for name, value in expected.items():
        key = table + ":" + name
        _need(name in row, key + ":missing")
        actual = row[name]
        if isinstance(value, (list, dict, tuple)):
            actual = json.dumps(json.loads(actual), sort_keys=True, allow_nan=False)
            value = json.dumps(value, sort_keys=True, allow_nan=False)
        elif isinstance(value, (float, np.floating)):
            _need(math.isfinite(value), key + ":nonfinite")
        value = "" if value is None else str(value)
        _need(actual == value, f"{key}:expected={value[:100]} actual={actual[:100]}")


def _bind(name, rows, columns, expected, passes=True):
    columns = columns.split()
    _need(all(set(columns) <= set(row) for row in rows), name + ":key_columns")
    keys = [tuple(row[k] for k in columns) for row in rows]
    counts = Counter(keys)
    repeated = [k for k, n in counts.items() if n != 1]
    expected = [tuple(map(str, key)) for key in expected]
    want = set(expected)
    _need(len(want) == len(expected) > 0, name + ":invalid_plan")
    missing, extra = want - counts.keys(), counts.keys() - want
    _need(not (repeated or missing or extra),
          f"{name}:keys duplicate={repeated[:2]} missing={sorted(missing)[:2]} extra={sorted(extra)[:2]}")
    if passes:
        _need(all("passed" in row for row in rows), name + ":passed_missing")
        _need(all(row["passed"] == "True" for row in rows), name + ":not_passed")
    return dict(zip(keys, rows, strict=True))


def _tag(i, mode="H", member=None, d=.25):
    return f"s{i:02d}_{mode}" + (f"_{member}_{round(1e4*d):04d}" if mode != "H" else "")


def _sid(i):
    return f"seat_{i:02d}"


def _keys(root):
    data = _json(root / "input_plan.json")
    lock = _json(root / "expected_locked.json")
    rows, seats = data["rows"], data["seats"]
    _need(len(rows) == len(seats) == len(set(r["closure_group_id"] for r in rows)) == 36, "D:parents")
    _need(data["jobs"] == _rows(plan.APDL) and seats == _json(plan.ROOT / plan.CONFIG)["seats"],
          "D:seat_job_plan")
    _need(lock == plan.planned(data, lock["anchor"]) and
          _json(root / "expected_before_anchor.json") == plan.planned(data), "D:frozen_plan")
    anchor = lock["anchor"]
    draws = {}
    directions = [(0, anchor, "G")]
    states = {}
    main = {}
    def add(i, mode="H", member=None, d=.25):
        tag = _tag(i, mode, member, d)
        states[tag] = (i, mode, member, d if mode != "H" else 0.)
        loads = [*plan.BASE, "C06", "OOD"] if mode == "H" else ["C06"]
        if i == 0 and member == anchor and mode != "H" and d == .25:
            loads.append("W+X")
        for load in loads:
            main[tag, load] = i
    for i, (r, seat) in enumerate(zip(rows, seats, strict=True)):
        _need(r["seat_id"] == seat["seat_id"] == _sid(i) and r["role"] == seat["role"] and
              r["use"] == seat["use"] and len(r["core"]) == len(set(r["core"])) == 3, "D:seat")
        add(i)
        for role, bar in zip(plan.ROLES, r["core"], strict=True):
            draws[_sid(i), role] = bar
            add(i, "M", bar)
            if r["role"] == "V":
                directions.append((i, bar, "M"))
    for mode in "MAG":
        add(0, mode, anchor)
    for i, bar, mode in directions:
        for d in (.0005, .001, .002, .099, .0995, .10, .1005, .101):
            add(i, mode, bar, d)
    _need(len(main) == 626 - int(anchor in rows[0]["core"]) and
          [list(t) for t in directions] == lock["gradients"], "D:expected_count")
    regression_tags = [_tag(i, mode, rows[i]["core"][0] if mode == "M" else None)
                       for i in (0, 13, 24) for mode in "HM"]
    cross = {}
    modal = {}
    for j, i in enumerate((0, 4, 8, 12, 16, 20, 24, 28, 34, 0, 0, 0), 1):
        job = f"d{j:02d}"
        tag = _tag(i) if j <= 9 else _tag(i, "MAG"[j-10], anchor)
        if j == 1 or j > 9:
            modal[job, tag] = None
        for load in ((*plan.BASE, "C06") if j <= 9 else ("C06", "W+X")):
            for q in ("u", "N", "R"):
                cross[job, load, q] = tag
    cases = ("zero", "doubling", "negation", "superposition", "renumbering", "fixed_increment")
    combos = [(_tag(i), f"C{c:02d}") for i in range(36) for c in range(1, 25)]
    grad = [(j, p, q, h) for j in range(19) for p in (0., .1) for q in ("u", "N") for h in (.001, .0005)]
    scan = sorted((b["id"] for b in records.read_record(root/"models/seat_00.json.gz")["geometry"]["l1"]["members"]), key=int)
    scan = scan[:scan.index(anchor)+1]
    solved = set(main)
    for bar in scan:
        tag = _tag(0, "M", bar)
        states[tag] = (0, "M", bar, .25)
        solved.add((tag, "C06"))
    solver = [(tag, load, source) for tag, load in sorted(solved) for source in ("Python_FP64", "neutral_rebuilt")]
    solver += [(tag, load, "superposition") for tag, load in combos]
    expected = {
        "core_draws": ("seat member_role", draws),
        "damaged_pairs_manifest": ("seat_id member_role", draws),
        "anchor_scan": ("ordinal member_id", list(enumerate(scan, 1))),
        "anchor_manifest": ("job mode", [(f"d{j}", m) for j, m in enumerate("MAG", 10)]),
        "direct_manifest": ("tag case_id", main),
        "apdl_channels": ("job load_id channel", cross),
        "modal_checks": ("job tag", modal),
        "combination_checks": ("state case", combos),
        "gradient_manifest": ("direction point channel h", grad),
        "regression_manifest": ("tag case", [(tag, case) for tag in regression_tags for case in cases]),
        "solver_checks": ("state load_id source", solver),
        "spectrum_checks": ("state", [(tag,) for tag in states]),
        "state_differences": ("source load", [(s,k) for s in ("python","apdl") for k in ("C06","W+X")]),
    }
    tables = {}
    for name, (columns, keys) in expected.items():
        tables[name] = _bind(name, _rows(root / (name + ".csv")), columns, keys,
                             passes=name not in ("core_draws", "direct_manifest"))
    for name, field, want in (("direct_manifest", "main", lock["main"]), ("apdl_channels", "cross", lock["cross"])):
        found = [(tuple(json.loads(r["key"])), r.get("channel")) for r in tables[name].values()]
        channels = [None] if field == "main" else ["u","N","R"]
        _need(Counter(found) == Counter((tuple(k), q) for k in want for q in channels), name + ":physical_keys")
    return data, states, directions, regression_tags, cross, scan, tables, expected


def verify_tables(root):
    """Lightweight structural replay from pilot verify; no output and no solves."""
    *_, tables, expected = _keys(Path(root))
    return {name: len(rows) for name, rows in tables.items()}


def _negative(controls, test, code, action):
    try:
        action()
    except ValueError as exc:
        if not str(exc).startswith(code):
            raise
        controls.append(dict(test=test, expected=code, actual=str(exc), passed=True))
        return
    raise ValueError(test + ":escaped")


def _controls(tables, expected, controls):
    # The three substitutions in Astra A1 use CSV line numbers with the header at line 1.
    for name, source, dest in (("damaged_pairs_manifest",2,3), ("gradient_manifest",37,53),
                              ("modal_checks",4,5), ("anchor_manifest",2,3), ("core_draws",2,3),
                              ("combination_checks",2,3), ("regression_manifest",2,3),
                              ("direct_manifest",2,3), ("apdl_channels",2,3)):
        rows = list(tables[name].values())
        rows[dest-2] = rows[source-2]
        _negative(controls, name + "_duplicate", name + ":keys duplicate=",
                  lambda: _bind(name, rows, *expected[name], passes=name not in ("core_draws", "direct_manifest")))
    name = "gradient_manifest"
    rows = [dict(r) for r in tables[name].values()]
    for r in rows:
        del r["passed"]
    _negative(controls, "missing_decision", name + ":passed_missing", lambda: _bind(name, rows, *expected[name]))
    for test, changed in (("missing_row", rows[:-1]), ("extra_row", rows + [rows[0] | {"direction":"19"}])):
        _negative(controls, test, name + ":keys", lambda: _bind(name, changed, *expected[name]))


def _strength(healthy, damaged, free):
    values = {}
    for q, floor in (("u", 1e-6), ("N", 10.)):
        a,b = (state[q][free] if q == "u" else state[q] for state in (healthy,damaged))
        norm = float(np.linalg.norm(a))
        tau = max(floor, .001 * norm)
        delta = float(np.linalg.norm(b-a))
        values.update({q+"_healthy_norm":norm, q+"_delta":delta, q+"_tau":tau, q+"_strong":delta>tau})
    return values | {"dual":values["u_strong"] and values["N_strong"]}


def _read_state(root, tag):
    archive = _npz(root/"states"/tag/"responses.npz")
    return {k[:-2]:{q:archive[k[:-1]+q] for q in ("F", "u", "N", "R")}
            for k in archive if k.endswith("_F")}


def _pair(row, model, st, tag, bar, values, tables):
    h = _tag(int(row["seat_id"][-2:]))
    direct = tables["direct_manifest"]
    return dict(seat_id=row["seat_id"], role=row["role"], use=row["use"], parent_group=row["closure_group_id"],
                parent_design_id=row["parent_design_id"], geometry=row["geometry_id"], config=row["config"],
                member_id=bar, member_role=model["roles"][model["member_ids"].index(bar)], mode=tag[4],
                mechanism=st["damage"][0]["mechanism"], d=.25, weight=st["self_weight_mode"], combination="C06",
                healthy_key=json.loads(direct[h, "C06"]["key"]), damaged_key=json.loads(direct[tag, "C06"]["key"]),
                healthy_force_sha=direct[h,"C06"]["force_sha256"], damaged_force_sha=direct[tag,"C06"]["force_sha256"],
                **values, passed=True)


def _static(root, data, states, cross, scan, tables, controls, maxima):
    combos = plan.coefficients()
    for i, row in enumerate(data["rows"]):
        source = records.read_record(root/"models"/(_sid(i)+".json.gz"))
        cfg = source["nominal"]
        _need(cfg["geometry_id"] == row["geometry_id"] and
              plan.schema.mech_config_identity(cfg) == cfg["mech_config_id"] == row["config"] and
              source["seat"] == data["seats"][i], "D:nominal:" + _sid(i))
        m = fe.build(source["geometry"], source["seat"])
        for p, role in enumerate(("upper_chord","lower_chord","web"), 5):
            ids = sorted([mid for mid, t in zip(m["member_ids"], m["roles"], strict=True) if t == role], key=int)
            key = [30, p, i, 1]
            rand = np.random.Generator(np.random.PCG64(np.random.SeedSequence(20261213, spawn_key=tuple(key))))
            idx = int(rand.integers(len(ids)))
            _need(ids[idx] == row["core"][p-5], "D:random_draw:" + _sid(i))
            _match("core_draws", tables["core_draws"][_sid(i),role], dict(seat=_sid(i),role=row["role"],
                member_role=role, member_id=ids[idx],ordinal=idx,denominator=len(ids),key=key,
                geometry_id=row["geometry_id"],config=row["config"],parent_group=row["closure_group_id"]), exact=True)
        healthy = _read_state(root, _tag(i))
        base = np.column_stack([healthy[k]["F"] for k in plan.BASE])
        _need(all(np.array_equal(healthy[k]["F"], m["forces"][k]) for k in plan.BASE), "D:basis_F")
        for load, c in combos.items():
            f = base @ c
            result = fe.check(m, f, records.combine(healthy,c))
            _need(result["passed"], "combination_equilibrium")
            maxima["combination"] = max(maxima["combination"], result["maximum"])
            _match("combination_checks", tables["combination_checks"][_tag(i),load],
                   dict(state=_tag(i),case=load,**records.fp(m,f),**plan.plain(result)), exact=True)
            _match("solver_checks",tables["solver_checks"][_tag(i),load,"superposition"],plan.plain(result))
        for tag,(seat, mode, bar, d) in states.items():
            if seat != i:
                continue
            folder = root/"states"/tag
            st = plan.state(row["config"],mode,bar,d)
            _need(st == _json(folder/"state.json"), "state:" + tag)
            cases = _read_state(root,tag) if mode != "H" else dict(healthy)
            if mode == "H":
                raw = _npz(root/"ood_eval"/(tag+".npz"))
                cases["OOD"] = {q:raw["OOD_"+q] for q in ("u","N","R","F")}
            lookup = lambda load, solver="Python_FP64": plan.key(row["geometry_id"],row["config"],st,load,solver)
            log = _json(folder/"checks.json")["static"]
            direct = tables["direct_manifest"]
            path = f"states/{tag}/responses.npz"
            is_scan_only = mode == "M" and i == 0 and d == .25 and bar in scan[:-1] and bar not in row["core"]
            planned = {k for t,k in direct if t==tag} if not is_scan_only else {"C06"}
            _need(planned == set(cases) == set(log), "direct_manifest:cases:" + tag)
            for k,sol in cases.items():
                _match("solver_checks",tables["solver_checks"][tag,k,"Python_FP64"],log[k])
                if not is_scan_only:
                    _match("direct_manifest",direct[tag,k],dict(tag=tag,parent=row["closure_group_id"],seat=_sid(i),
                           role=row["role"],case_id=k,key=lookup(k),
                           response_path=f"ood_eval/{tag}.npz" if k=="OOD" else path,**records.fp(m,sol["F"])),exact=True)
            if mode in "MA":
                _need(np.array_equal(cases["C06"]["F"], healthy["C06"]["F"]), "pair:fixed_force:" + tag)
            if mode != "H" and d == .25:
                values = _strength(healthy["C06"],cases["C06"],m["free"])
                expected = None if is_scan_only else _pair(row,m,st,tag,bar,values,tables)
                if mode == "M" and bar in row["core"]:
                    r = tables["damaged_pairs_manifest"][_sid(i),expected["member_role"]]
                    _match("damaged_pairs_manifest",r,expected,exact=True)
                    if i == 0 and bar == row["core"][0]:
                        _negative(controls,"swap_pair_source","damaged_pairs_manifest:damaged_key",
                                  lambda: _match("damaged_pairs_manifest",r|{"damaged_key":r["healthy_key"]},expected))
                if i == 0 and mode == "M" and bar in scan:
                    n = str(scan.index(bar)+1)
                    scanned = tables["anchor_scan"][n,bar]
                    _match("anchor_scan",scanned,dict(values, damaged_key=lookup("C06"),
                           damaged_force_sha=records.fp(m,cases["C06"]["F"])["force_sha256"],member_id=bar,mode="M"))
                    _need(values["dual"] == (bar == scan[-1]) and 0 <= float(scanned["elapsed_s"]) < math.inf,
                          "anchor_scan:first_dual")
                if i == 0 and bar == scan[-1]:
                    job = "d" + str(10+"MAG".index(mode))
                    expected.update(job=job,wind_key=lookup("W+X"),scan_count=len(scan),
                                    mapdl_keys=[lookup(k,"MAPDL212") for k in ("C06","W+X")])
                    _match("anchor_manifest",tables["anchor_manifest"][job,mode],expected,exact=True)
            for job in {j for (j,k,q), t in cross.items() if t==tag}:
                location = root/"apdl_pairs"/job
                metadata = _json(location/"plan.json")
                _need(metadata["source"]==tag and Counter(map(tuple,metadata["direct_keys"])) ==
                      Counter(lookup(k) for k in planned), "apdl_source:"+job)
                raw = _npz(location/"responses.npz")
                for k,sol in cases.items():
                    if k == "OOD":
                        continue
                    y = {q:raw[k+"_"+q] for q in ("u","N","R")}
                    _need(metadata["forces"][k] == records.fp(m,sol["F"]), "apdl_force:"+job)
                    for chk in records.compare(m,sol,y,"cross",k,1e-6):
                        q = chk["channel"]
                        _need(chk["passed"], "cross:" + job)
                        maxima["cross"] = max(maxima["cross"], chk["rel"])
                        _match("apdl_channels",tables["apdl_channels"][job,k,q],
                               dict(key=lookup(k,"MAPDL212"),**plan.plain(chk)))
                if (job,tag) in tables["modal_checks"]:
                    metrics = _json(location/"modal_checks.json")
                    _need(metrics["job"]==job and metrics["mode"]==mode and metrics["member"]==bar and
                          metrics["passed"] is True, "modal_source:"+job)
                    _match("modal_checks",tables["modal_checks"][job,tag],
                           dict(job=job,tag=tag,passed=True,metrics=metrics),exact=True)
    for key,r in tables["solver_checks"].items():
        errors = [float(r[f]) for f in ("fixed_m","free_balance","reaction","axial","endpoint_axial",
                  "endpoint_reaction","endpoint_balance","force","moment","spurious_free_reaction_N")]
        _need(all(0<=e<=1e-10 for e in errors) and max(errors) == float(r["maximum"]) and
              (0 <= float(r["symmetry_rel"]) <= 1e-8 if int(r["symmetry_count"]) else
               r["symmetry_rel"]=="" and r["symmetry"]=="not_applicable"), "solver_checks:"+str(key))
        maxima["equilibrium"] = max(maxima["equilibrium"],max(errors))


def _gradients(root, data, directions, tables, controls, maxima):
    bindings = []
    for j,(i,bar,mode) in enumerate(directions):
        source = records.read_record(root/"models"/(_sid(i)+".json.gz"))
        tags = {d:_tag(i,mode,bar,d) if d else _tag(i) for d in sensitivity.VALUES}
        series = {d:_read_state(root,t)["C06"] for d,t in tags.items()}
        keys = [json.loads(tables["direct_manifest"][tag,"C06"]["key"]) for tag in tags.values()]
        model = fe.build(source["geometry"], source["seat"])
        free = model["free"]
        target = model["member_ids"].index(bar)
        values = _strength(series[0.],series[.1],free)
        if j == 0:
            _negative(controls,"miswired_center_N","gradient_source_N:",
                      lambda: sensitivity.check_source(series[.1]|{"N":series[0.]["N"]},series[.1],tags[.1]))
        for d, tag in tags.items():
            raw = _npz(root/"states"/tag/"responses.npz")
            archived = {q:raw["C06_"+q] for q in ("u","N","R","F")}
            sensitivity.check_source(series[d],archived,tag)
            # Independently point the supplied array at its channel-indexed L4 source.
            l4 = records.read_record(root/"states"/tag/"l4.json.gz")
            labels = [r for r in l4["labels"] if r["case_id"]=="C06"]
            _need(len(labels)==1, "gradients:label_count")
            label = labels[0]
            fields = ("geometry_id","mech_config_id","state_id","case_type","case_id","solver_id","solve_source")
            key = [label[k] for k in fields]
            _need(key==keys[list(tags).index(d)] and label["actual_F"]==records.fp(model,series[d]["F"]),
                  "gradients:label_key")
            for channel in label["channels"]:
                q = channel["name"]
                _need(np.array_equal(records.subset(model,series[d][q],q),channel["values"]), "gradients:label_"+q)
            bindings.append(dict(direction=j,d=d,tag=tag,key=key,**label["actual_F"],
                                 source_sha256=plan.fingerprint(root/"states"/tag/"responses.npz")["sha256"],passed=True))
        for point in (0., .1):
            m = model if not point else fe.build(source["geometry"],source["seat"],mode,bar,point)
            file = root/"gradients"/f"direction{j:02d}"/("point_10.npz" if point else "point_0.npz")
            z = _npz(file)
            digest = plan.fingerprint(file)["sha256"]
            _need(np.array_equal(z["free"],free) and np.array_equal(z["u_full"][free],z["u"]) and
                  np.all(z["u_full"][m["fixed"]]==0.), "gradients:free_map")
            kp = np.zeros(len(m["L"]))
            kp[target] = -m["E0"][target]*m["A0"][target]/m["L"][target]
            fp = np.zeros(m["xyz"].size)
            if mode == "G":
                fp[3*m["edges"][target]+2] = 9.81*model["mass"][target]/2
            axial = kp*(m["B"]@series[point]["u"])
            ku = m["B"].T@axial
            ext = m["axial_stiffness"]*(m["B"]@z["u_full"])
            rhs = fp-ku
            for field,truth in dict(k_prime=kp,f_prime=fp,k_prime_u=ku,rhs=rhs,axial_direct=axial,
                                    axial_displacement=ext,N=ext+axial).items():
                _need(np.array_equal(z[field],truth), "gradients:derivative:"+field)
            residual = float(np.linalg.norm(m["K"][free][:,free].tocsc()@z["u"]-rhs[free])/
                             max(np.linalg.norm(rhs[free]),1e-12))
            _need(residual<=1e-10,"gradients:tangent_balance")
            maxima["tangent"] = max(maxima["tangent"],residual)
            for q in ("u","N"):
                y = {d:records.subset(m,row[q],q) for d,row in series.items()}
                tau = values[q+"_tau"]
                norm = float(np.linalg.norm(z[q]))
                denom = max(norm,tau/.1)
                errors = []
                for h, label in ((.001,"coarse"), (.0005,"fine")):
                    fd = ((4*(y[h]-y[0.])-(y[2*h]-y[0.]))/(2*h) if not point else
                          (y[round(point+h,4)]-y[round(point-h,4)])/(2*h))
                    _need(np.array_equal(fd,z[f"fd_{q}_{label}"]), "gradients:stencil")
                    delta = abs(fd-z[q])
                    l2 = float(np.linalg.norm(delta))
                    error = l2/denom
                    errors.append(error)
                    idx = int(delta.argmax())
                    if q == "u":
                        dof = free[idx]
                        worst = m["node_ids"][dof//3]+"."+"XYZ"[dof%3]
                    else:
                        worst = m["member_ids"][idx]
                    row = tables["gradient_manifest"][str(j),str(point),q,str(h)]
                    expected = dict(point=point,h=h,channel=q,direction=j,error=error,l2=l2,denominator=denom,
                        tangent_norm=norm,tau=tau,max_abs=float(delta.max()),worst_index=idx,units="m" if q=="u" else "N",
                        worst_id=worst,strong=values[q+"_strong"],dual=values["dual"],delta_at_010=values[q+"_delta"],
                        rhs_count=int(q=="u" and label=="coarse"),member_id=bar,member_role=m["roles"][target],
                        seat_id=_sid(i),mode=mode,load_id="C06",stencil="centered" if point else "right_second_order",
                        tangent_balance=residual,tangent_fixed_m=0.,free_load_derivative_N=float(np.linalg.norm(fp[free])),
                        direct_axial_derivative_N=float(np.linalg.norm(axial)),fine_limit=1e-5,
                        convergence_limit=max(.8*errors[0],1e-7),e_coarse=errors[0],passed=True,
                        output_ref=file.resolve().relative_to(plan.ROOT).as_posix(),output_sha256=digest,evaluation_keys=keys)
                    _match("gradient_manifest",row,expected)
                    _need(0<=float(row["tangent_wall_s"])<math.inf,"gradient_manifest:timing")
                    if j==0 and point==0. and q=="u" and h==.001:
                        wrong = keys.copy()
                        wrong[6] = keys[0]
                        _negative(controls,"swap_center_key","gradient_manifest:evaluation_keys",
                            lambda: _match("gradient_manifest",row|{"evaluation_keys":json.dumps(wrong)},expected))
                    maxima[label] = max(maxima[label],error)
                _need(errors[1]<=1e-5 and errors[1]<=max(.8*errors[0],1e-7), "gradient_manifest:convergence")
                for h in (.001,.0005):
                    _match("gradient_manifest",tables["gradient_manifest"][str(j),str(point),q,str(h)],{"e_fine":errors[1]})
    return bindings


def _regression(root, data, states, tags, tables, controls, maxima):
    for tag in tags:
        i, mode, bar, d = states[tag]
        folder = root/"regression"/tag
        source = records.read_record(root/"models"/(_sid(i)+".json.gz"))
        cfg = source["nominal"]
        state = plan.state(cfg["mech_config_id"],mode,bar,d)
        nominal = _json(folder/"nominal.json")
        g,seat = source["geometry"],source["seat"]
        _need(nominal["model"] == cfg and nominal["state"] == state and nominal["solver_automatic_gravity"] is False
              and nominal["role_codes"] == {"upper_chord":0,"lower_chord":1,"web":2}, "regression:nominal")
        m = fe.build(g,seat,mode,bar,d)
        perm,tr = regression._permuted(m,seat)
        _need(plan.plain(tr) == _json(folder/"transformation.json"), "regression:permutation")
        x = _npz(folder/"physical.npz")
        regression.check_features(x,g,cfg,state)
        regression.check_features(_npz(folder/"permuted.npz"),g,cfg,state,tr)
        y = _npz(folder/"responses.npz")
        if i==0 and mode=="M":
            _negative(controls,"response_in_role","regression_feature_mismatch:role",
                lambda: regression.check_features(x|{"role":y["F_N"]},g,cfg,state))
            bad = np.roll(x["modulus_loss"],1)
            _negative(controls,"swap_damage_bar","regression_feature_mismatch:modulus_loss",
                lambda: regression.check_features(x|{"modulus_loss":bad},g,cfg,state))
        D,w,live = (m["forces"][k] for k in ("D","W+X","Lr"))
        f = D+w
        loads = {"zero":np.zeros_like(D),"F":f,"twice_F":2*f,"neg_F":-f,"D":D,"neg_D":-D,
                 "Lr":live,"D_plus_Lr":D+live,"W+X":w,"permuted_F":f[tr["dof_new_to_old"]]}
        actual = _npz(folder/"forces_N.npz")
        _need(set(actual)==set(loads) and set(y)=={k+"_"+q for k in loads for q in records.CHANNELS},
              "regression:raw_keys")
        results = _json(folder/"results.json")
        _need(Counter(r["case"] for r in results)==Counter(r[0] for r in regression.CASES),"regression:results")
        sha = {p.name:plan.fingerprint(p)["sha256"] for p in folder.iterdir() if p.is_file() and p.name!="results.json"}
        keys = {k:"regression:"+_sid(i)+":"+state["state_id"]+":"+k for k in loads}
        solver = _bind("regression_solver",_rows(folder/"solver_checks.csv"),"load_id",[(k,) for k in loads])
        outputs = {}
        for k,force in loads.items():
            _need(np.array_equal(force,actual[k]),"regression:force:"+k)
            graph = perm if k=="permuted_F" else m
            sol = {q:y[k+"_"+q] for q in records.CHANNELS}
            metrics = fe.check(graph,force,sol)
            _need(metrics["passed"],"regression:physical:"+k)
            _match("regression_solver",solver[k,],dict(load_id=k,response_key=keys[k],state_id=state["state_id"],
                   solver="Python_FP64",**records.fp(graph,force),**plan.plain(metrics)),exact=True)
            outputs[k] = sol if k!="permuted_F" else regression._inverse(sol,tr)
        zero = {q:np.zeros_like(v) for q,v in outputs["zero"].items()}
        relations = {
            "zero":[("zero",outputs["zero"],zero)],
            "doubling":[("twice_F",outputs["twice_F"],{q:2*v for q,v in outputs["F"].items()})],
            "negation":[("neg_F",outputs["neg_F"],{q:-v for q,v in outputs["F"].items()})],
            "superposition":[("F",outputs["F"],{q:v+outputs["W+X"][q] for q,v in outputs["D"].items()}),
                             ("D+(-D)",{q:v+outputs["neg_D"][q] for q,v in outputs["D"].items()},zero)],
            "renumbering":[("permuted_F",outputs["permuted_F"],outputs["F"])],
            "fixed_increment":[("D_plus_Lr-D",{q:v-outputs["D"][q] for q,v in outputs["D_plus_Lr"].items()},outputs["Lr"])]}
        channels = _bind("regression_channels",_rows(folder/"channel_checks.csv"),"check load_id channel",
                         [(case,k,q) for case,items in relations.items() for k,_,_ in items for q in records.CHANNELS])
        for case,added,reused,limit in regression.CASES:
            errors = []
            for load,x1,x2 in relations[case]:
                for metric in records.compare(m,x1,x2,case,load,limit,zero=True):
                    _need(metric["passed"], "regression:relation:"+case)
                    _match("regression_channels",channels[case,load,metric["channel"]], plan.plain(metric),exact=True)
                    errors.append(metric["l2"] if metric["absolute_test"] else metric["rel"])
            maxima["regression"] = max(maxima["regression"],max(errors))
            row = tables["regression_manifest"][tag,case]
            local = next(v for v in results if v["case"]==case)
            _match("regression_manifest",row,local|{"tag":tag,
                   "source_C06":json.loads(tables["direct_manifest"][tag,"C06"]["key"])},exact=True)
            _match("regression_manifest",row,dict(seat_id=_sid(i),family=seat["family"],mode=mode,state_id=state["state_id"],
                   member_id=bar,geometry_id=cfg["geometry_id"],mech_config_id=cfg["mech_config_id"],
                   parent_group=data["rows"][i]["closure_group_id"],case=case,passed=True,additional_rhs=len(added),
                   additional_keys=[keys[k] for k in added],reused_keys=[keys[k] for k in reused],
                   force_hashes={k:solver[k,]["force_sha256"] for k in added+reused},checked_channels=len(errors),
                   max_error=max(errors),relative_limit=limit,absolute_limits={"u_m":1e-12,"N_N":1e-9,"R_N":1e-9},
                   sentinel_errors=0,force_cancel_norm_N=0.,sha256=sha,
                   evidence=folder.resolve().relative_to(plan.ctl.RUNS).as_posix(),
                   max_physics_error=max(float(solver[k,]["maximum"]) for k in added+reused)))


def audit(root, out=None):
    root = Path(root).resolve()
    data,states,directions,tags,cross,scan,tables,expected = _keys(root)
    controls = []
    maxima = dict(equilibrium=0.,combination=0.,cross=0.,coarse=0.,fine=0.,tangent=0.,regression=0.)
    _controls(tables,expected,controls)
    _static(root,data,states,cross,scan,tables,controls,maxima)
    sources = _gradients(root,data,directions,tables,controls,maxima)
    _regression(root,data,states,tags,tables,controls,maxima)
    _need(len(sources)==171 and len({tuple(r["key"]) for r in sources})==159,"gradient_source_count")
    coverage = {name:len(rows) for name,rows in tables.items()}
    if out is not None:
        out = Path(out)
        plan.ctl.table(out/"table_coverage.csv",[dict(table=name,expected=len(expected[name][1]),passed=size,
                       missing=0,unexpected=0,duplicate=0,key_fields=expected[name][0]) for name,size in coverage.items()])
        plan.ctl.table(out/"table_controls.csv",controls)
        plan.ctl.table(out/"gradient_sources.csv",sources)
    return plan.plain(dict(passed=True,checks=len(tables),tables=coverage,controls=controls,maxima=maxima,
                           gradient_source_links=len(sources),gradient_unique_sources=159,
                           regression_states=len(tags),regression_rhs=60,regression_channels=126))
