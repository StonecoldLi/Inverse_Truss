"""FP64 Gate D regression truth, §5.4. No network training or access to OOD labels."""
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy import sparse

from ..p2_apdl import plan, records
from . import sparse_fe as fe

# Each RHS is attributed exactly once. Later appearances are references.
CASES = (
    ("zero",("zero",),(),0.),
    ("doubling",("F","twice_F"),(),1e-12),
    ("negation",("neg_F",),("F",),1e-12),
    ("superposition",("D","W+X","neg_D"),("F","zero"),1e-12),
    ("renumbering",("permuted_F",),("F",),1e-10),
    ("fixed_increment",("Lr","D_plus_Lr"),("D",),1e-10),
)
FEATURES = {"xyz_m","edges","role","E0_Pa","A0_m2","rho_kg_m3","nu","outer_diameter_m",
            "wall_m","fixed_mask","modulus_loss"}
ROLE = {"upper_chord":0,"lower_chord":1,"web":2}


def _feature_guard(values):
    if set(values)!=FEATURES or any(not np.isfinite(v).all() for v in values.values()):
        raise ValueError("regression_feature_access")
    return values


def _features(m):
    """Identifiers, audit metadata, and FE labels are never packed in the input arrays."""
    mask=np.zeros(m["xyz"].size,dtype=bool)
    mask[m["fixed"]]=True
    d=np.zeros(len(m["edges"]))
    if m["mode"]=="M":
        d[m["target"]]=.25
    return _feature_guard(dict(xyz_m=m["xyz"],edges=m["edges"],role=np.array([ROLE[v] for v in m["roles"]]),
                               E0_Pa=m["E0"],A0_m2=m["A0"],rho_kg_m3=m["rho"],nu=m["nu"],
                               outer_diameter_m=m["outer_diameter_m"],wall_m=m["wall_m"],
                               fixed_mask=mask.reshape(-1,3),modulus_loss=d))


def check_features(values, record, cfg, state, tr=None):
    """Reverse-engineer allowable features from nominal SI values and the recorded map."""
    _feature_guard(values)
    g = record["l1"]
    ids = {key:i for i,key in enumerate(g["node_ids"])}
    fixed = np.zeros((len(ids),3), dtype=bool)
    for row in cfg["supports"]:
        fixed[ids[row["node_id"]],"XYZ".index(row["axis"])] = True
    bars = g["members"]
    edges = np.array([[ids[x] for x in b["ends"]] for b in bars], dtype=np.int64)
    loss = np.zeros(len(bars))
    for damage in state["damage"]:
        loss[cfg["member_ids"].index(damage["member_id"])] = damage["d"]
    nodes, members = np.arange(len(ids)), np.arange(len(bars))
    if tr is not None:
        nodes, members = np.asarray(tr["node_new_to_old"]), np.asarray(tr["bar_new_to_old"])
        edges = np.argsort(nodes)[edges[members]]
        edges[1::2] = edges[1::2,::-1].copy()
    expected = dict(xyz_m=np.asarray(g["xyz_m"], dtype=float)[nodes], edges=edges, fixed_mask=fixed[nodes],
                    role=np.array([ROLE[b["role"]] for b in bars])[members], modulus_loss=loss[members])
    for key, source in (("E0_Pa","E_Pa"), ("A0_m2","area_m2"), ("rho_kg_m3","density_kg_m3"),
                        ("nu","nu"), ("outer_diameter_m","outer_diameter_m"), ("wall_m","wall_m")):
        expected[key] = np.asarray(cfg[source], dtype=float)[members]
    for key, truth in expected.items():
        actual = values[key]
        if actual.dtype != truth.dtype or not np.array_equal(actual, truth):
            raise ValueError("regression_feature_mismatch:" + key)
    return values


def _sentinel(permutation,inverse):
    original=17+np.arange(len(permutation),dtype=np.int64)*23
    if not np.array_equal(original[permutation][inverse],original):
        raise ValueError("regression_sentinel_order")
    return int(len(original))


def _permuted(m,seat):
    # perm[new] points to the source row. Node and bar permutations consume the
    # same predeclared per-seat stream in that order, for H and M alike.
    rng=plan.rng(2,seat["index"])
    nodes=rng.permutation(len(m["node_ids"]))
    bars=rng.permutation(len(m["member_ids"]))
    dofs=(3*nodes[:,None]+np.arange(3)).ravel()
    inv_nodes,inv_bars,inv_dofs=map(np.argsort,(nodes,bars,dofs))
    sentinels=dict(nodes=_sentinel(nodes,inv_nodes),members=_sentinel(bars,inv_bars),
                   dofs=_sentinel(dofs,inv_dofs))
    # Even one-based member positions in the new order reverse their end nodes.
    edges=inv_nodes[m["edges"][bars]]
    edges[1::2]=edges[1::2,::-1].copy()
    xyz=m["xyz"][nodes]
    delta=xyz[edges[:,1]]-xyz[edges[:,0]]
    length=np.sqrt(np.sum(delta*delta,axis=1))
    direction=delta/length[:,None]
    fixed=np.sort(inv_dofs[m["fixed"]])
    free=np.sort(inv_dofs[m["free"]])
    cols=3*edges[:,:,None]+np.arange(3)
    b=sparse.csr_matrix((np.column_stack((-direction,direction)).ravel(),cols.ravel(),6*np.arange(len(bars)+1)),
                        shape=(len(bars),xyz.size))
    b.eliminate_zeros()
    b.sort_indices()
    change=inv_bars[m["target"]] if m["mode"]=="M" else None
    new=dict(xyz=xyz,edges=edges,direction=direction,L=length,Lchar=m["Lchar"],free=free,fixed=fixed,
             mode=m["mode"],target=change,node_ids=[str(i+1) for i in range(len(nodes))],
             member_ids=[str(i+1) for i in range(len(bars))],roles=[m["roles"][j] for j in bars],
             member=None if change is None else str(change+1),B=b,independent=False,
             timings=dict(factor_s=0.,factorizations=0,solve_s=0.,rhs_count=0,recovery_s=0.),
             symmetries=[(inv_nodes[p[nodes]],a,s) for p,a,s in m["symmetries"]])
    for k in ("E0","A0","rho","nu","outer_diameter_m","wall_m"):
        new[k]=m[k][bars].copy()
    new["E"]=new["E0"].copy()
    new["A"]=new["A0"].copy()
    if change is not None:
        new["E"][change]*=.75
    restored=nodes[edges].copy()
    restored[1::2]=restored[1::2,::-1].copy()
    plan.require(np.array_equal(restored[inv_bars],m["edges"]) and
                 np.array_equal(xyz[inv_nodes],m["xyz"]) and np.array_equal(length[inv_bars],m["L"]) and
                 np.array_equal(np.sort(dofs[fixed]),m["fixed"]) and
                 all(np.array_equal(new[k][inv_bars],m[k]) for k in ("E","A","E0","A0","rho","nu")),
                 "regression_physical_map")
    new["axial_stiffness"]=new["E"]*new["A"]/length
    new["K"]=fe._stiffness(new)
    new["K"].eliminate_zeros()
    new["K"].sort_indices()
    transformation=dict(stream=[30,2,seat["index"],1],node_new_to_old=nodes,bar_new_to_old=bars,
                        node_old_to_new=inv_nodes,bar_old_to_new=inv_bars,dof_new_to_old=dofs,dof_old_to_new=inv_dofs,
                        reversed_new_indices_0based=np.arange(1,len(bars),2),axial_orientation="tension_positive",
                        sentinel_counts=sentinels,sentinel_errors=0,original_target=m["member"],new_target=new["member"])
    return new,transformation


def _arith(a,scale,b=None):
    return {q:a[q]*scale+(0. if b is None else b[q]) for q in records.CHANNELS}


def _inverse(solution,transformation):
    return {q:solution[q][transformation["bar_old_to_new" if q=="N" else "dof_old_to_new"]]
            for q in records.CHANNELS}


def _check(m,kind,name,actual,expected,limit):
    return records.compare(m,actual,expected,kind,name,limit,zero=True)


def evaluate(record,seat,model,folder):
    begin=perf_counter()
    folder=Path(folder)
    plan.ctl.check_path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    m=model
    mode=m["mode"]
    plan.require(seat["index"] in (0,13,24) and seat["role"]=="T" and mode in ("H","M") and
                 (mode=="H" or (m["d"]==.25 and m["roles"][m["target"]]=="upper_chord")) and
                 record["seat_id"]==seat["seat_id"]==m["seat_id"],"regression_plan")
    cfg=plan.nominal(record)
    state=plan.state(cfg["mech_config_id"],mode,m["member"],m["d"])
    sid=state["state_id"]
    geo=record["l1"]["geometry_id"]
    original=m.copy()
    original["timings"]={k:0 for k in ("factor_s","factorizations","solve_s","rhs_count","recovery_s")}
    permuted,tr=_permuted(m,seat)
    d,w,live=(m["forces"][k] for k in ("D","W+X","Lr"))
    force=d+w
    loads=dict(zero=np.zeros_like(d),F=force,twice_F=2*force,neg_F=-force,D=d,neg_D=-d,
               Lr=live,D_plus_Lr=d+live)
    loads["W+X"]=w
    cancelled=loads["D"]+loads["neg_D"]
    plan.require(np.array_equal(cancelled,loads["zero"]),"regression_force_cancellation")
    changed=force[tr["dof_new_to_old"]]
    plan.require(np.array_equal(changed[tr["dof_old_to_new"]],force),"regression_force_map")
    plan.dump(folder/"nominal.json",dict(model=cfg,state=state,geometry_id=geo,group_id=record["l1"]["group_id"],
                                        unit_system="SI",solver_automatic_gravity=False,role_codes=ROLE,
                                        data_policy="physical inputs only; FE outputs for frozen regression evaluation"))
    plan.dump(folder/"transformation.json",tr)
    records.save_arrays(folder/"physical.npz",**check_features(_features(m),record,cfg,state))
    records.save_arrays(folder/"permuted.npz",**check_features(_features(permuted),record,cfg,state,tr))
    records.save_arrays(folder/"forces_N.npz",**loads,permuted_F=changed)
    start=perf_counter()
    sol=fe.solve(original,loads)
    primary_s=perf_counter()-start
    start=perf_counter()
    perm=fe.solve(permuted,{"permuted_F":changed})["permuted_F"]
    mapped=_inverse(perm,tr)
    permutation_s=perf_counter()-start
    all_loads=loads|{"permuted_F":changed}
    all_out=sol|{"permuted_F":perm}
    records.save_arrays(folder/"responses.npz",**{k+"_"+q:v for k,solution in all_out.items() for q,v in solution.items()})
    physics=[]
    keys={}
    for k,v in all_loads.items():
        graph=permuted if k=="permuted_F" else original
        prefix="regression:"+seat["seat_id"]+":"+sid+":"
        keys[k]=prefix+k
        metrics=fe.check(graph,v,all_out[k])
        physics.append(dict(load_id=k,response_key=keys[k],state_id=sid,solver="Python_FP64",
                            **records.fp(graph,v),**metrics))
    plan.ctl.table(folder/"solver_checks.csv",plan.plain(physics))
    _by_k={r["load_id"]:r for r in physics}
    zero={q:np.zeros_like(sol["zero"][q]) for q in records.CHANNELS}
    targets={
        "zero":[("zero",sol["zero"],zero)],
        "doubling":[("twice_F",sol["twice_F"],_arith(sol["F"],2.))],
        "negation":[("neg_F",sol["neg_F"],_arith(sol["F"],-1.))],
        "superposition":[("F",sol["F"],_arith(sol["D"],1.,sol["W+X"])),
                         ("D+(-D)",_arith(sol["D"],1.,sol["neg_D"]),zero)],
        "renumbering":[("permuted_F",mapped,sol["F"])],
        "fixed_increment":[("D_plus_Lr-D",_arith(sol["D"],-1.,sol["D_plus_Lr"]),sol["Lr"])],
    }
    channels=[]
    rows=[]
    for case,additional,reused,limit in CASES:
        start=perf_counter()
        detail=[row for name,a,b in targets[case] for row in _check(m,case,name,a,b,limit)]
        channels.extend(detail)
        sources=[_by_k[k] for k in additional+reused]
        ok=all(r["passed"] for r in detail+sources)
        errors=[row["l2"] if row["absolute_test"] else row["rel"] for row in detail]
        rows.append(dict(seat_id=seat["seat_id"],family=seat["family"],mode=mode,state_id=sid,
                         member_id=m["member"],geometry_id=geo,mech_config_id=cfg["mech_config_id"],
                         parent_group=record["l1"]["group_id"],case=case,passed=bool(ok),
                         additional_rhs=len(additional),additional_keys=[keys[k] for k in additional],
                         reused_keys=[keys[k] for k in reused],force_hashes={r["load_id"]:r["force_sha256"] for r in sources},
                         checked_channels=len(detail),max_error=max(errors),relative_limit=limit,
                         absolute_limits={"u_m":1e-12,"N_N":1e-9,"R_N":1e-9},sentinel_errors=0,
                         max_physics_error=max(r["maximum"] for r in sources),force_cancel_norm_N=float(np.linalg.norm(cancelled)),
                         comparison_s=perf_counter()-start))
    plan.ctl.table(folder/"channel_checks.csv",plan.plain(channels))
    plan.require(len(keys)==len(set(keys.values()))==sum(r["additional_rhs"] for r in rows)==10 and
                 set(k for r in rows for k in r["additional_keys"])==set(keys.values()) and len(channels)==21,
                 "regression_coverage")
    timing=dict(total_s=perf_counter()-begin,source_9_rhs_s=primary_s,permuted_1_rhs_s=permutation_s,
                source=original["timings"],permuted=permuted["timings"])
    plan.dump(folder/"timing.json",timing)
    refs={p.name:plan.fingerprint(p)["sha256"] for p in folder.iterdir() if p.is_file()}
    for row in rows:
        row.update(evidence=folder.relative_to(plan.ctl.RUNS).as_posix(),sha256=refs,state_elapsed_s=timing["total_s"])
    plan.dump(folder/"results.json",rows)
    return plan.plain(rows)


def _bias():
    m=dict(node_ids=["a","b"],member_ids=["rod"],free=np.arange(3),fixed=np.arange(3,6))
    truth=dict(u=np.zeros(6),N=np.zeros(1),R=np.zeros(6))
    biased=truth|dict(u=np.full(6,1.e-6))
    tests=_check(m,"zero","zero",biased,truth,0.)
    _ = next(r for r in tests if r["channel"]=="u")
    return dict(actual="constant_bias" if not _["passed"] and all(r["passed"] for r in tests[1:]) else "escaped",
                detail=tests)


def _misordered():
    p=np.array([2,0,1])
    try:
        _sentinel(p,p)
    except ValueError as exc:
        return dict(actual=str(exc))
    return dict(actual="escaped")


def _leak():
    schema={k:np.array([1.]) for k in FEATURES}
    _feature_guard(schema)
    caught=[]
    for key in ("seat_id","geometry_id","group_id","order","network_loss","u_FE","N_FE","R_FE","FE_scale"):
        try:
            _feature_guard(schema|{key:np.array([1.])})
        except ValueError as exc:
            if str(exc)=="regression_feature_access":
                caught.append(key)
    return dict(actual="regression_feature_access" if len(caught)==9 else "escaped",blocked=caught)


def fixture_cases():
    return {
        "D-REG-BIAS":("常偏置使零载位移超绝对限","constant_bias",_bias),
        "D-REG-ORDER":("不均匀哨兵反置换错序","regression_sentinel_order",_misordered),
        "D-REG-LEAK":("身份、分组、真值与 FE 尺度泄露","regression_feature_access",_leak),
    }
