"""§5.4 network equivariance checks on D's six frozen regression states, no FE solves."""
import json
from time import perf_counter

import numpy as np
import torch

from .. import pilot as ctl
from .gradients import (Audit, ORIGINAL, CHANNELS, arrays, check, entity_ids, indexed, restore,
                        rows, save_arrays)

FIELDS = {"xyz_m":"xyz_m","edges":"connectivity","role":"member_role","fixed_mask":"supports",
          "E0_Pa":"E_Pa","A0_m2":"area_m2","nu":"nu","rho_kg_m3":"density_kg_m3",
          "outer_diameter_m":"outer_diameter_m","wall_m":"wall_m","modulus_loss":"continuous_damage"}
CASES = ("zero","doubling","negation","superposition","renumbering","fixed_increment")
LOADS = ("zero","F","twice_F","neg_F","D","neg_D","Lr","D_plus_Lr","W+X","permuted_F")
FLOORS = {"u":1e-12,"N":1e-6,"R":1.}
ABS = {"u":1e-12,"N":1e-9,"R":1e-9}


def _safe_x(x):
    check(set(x)==set(FIELDS.values())|{"actual_force_N"}, "forbidden_regression_feature")
    check(all(np.isfinite(v).all() for v in x.values()),"regression_nonfinite")
    return x


def _sentinel(p,inv):
    original = np.arange(len(p),dtype=np.int64)*27+9
    check(np.array_equal(original[p][inv],original),"sentinel_mapping")


def _compare(left,right,q,ids):
    check(left.shape==right.shape==(len(ids),) and np.isfinite(left).all() and np.isfinite(right).all(),
          "regression_prediction")
    delta = np.abs(left-right)
    den = float(np.linalg.norm(right))
    err = float(np.linalg.norm(delta))
    check(np.isfinite((den,err)).all(),"regression_metric")
    idx = int(delta.argmax())
    return dict(channel=q,units="m" if q=="u" else "N",reference_norm=den,
                error_l2=err,relative=err/den if den>FLOORS[q] else None,max_abs=float(delta[idx]),
                worst_id=ids[idx],nonfinite_count=0)


def _permutation_error(metrics,scale,dtype):
    base = max(metrics["reference_norm"],scale)
    limit = 1e-5 if dtype==torch.float32 else 1e-10
    ratio = metrics["error_l2"]/base
    return dict(scale=scale,denominator=base,ratio=ratio,ratio_limit=limit,
                absolute_limit=limit*base,passed=ratio<=limit)


def _equations(y):
    # All quantities are in SI and in original DOF/member order.
    zero = np.zeros_like(y["F"])
    yield "zero","zero",y["zero"],zero
    yield "doubling","twice_F",y["twice_F"],2*y["F"]
    yield "negation","neg_F",y["neg_F"],-y["F"]
    yield "superposition","F",y["F"],y["D"]+y["W+X"]
    yield "superposition","D+(-D)",y["D"]+y["neg_D"],zero
    yield "renumbering","permuted_F",y["permuted_F"],y["F"]
    yield "fixed_increment","D_plus_Lr-D",y["D_plus_Lr"]-y["D"],y["Lr"]


def _linear(metrics,case):
    if metrics["relative"] is None:
        return metrics["error_l2"]<=ABS[metrics["channel"]]
    return metrics["relative"]<=(1e-10 if case in ("renumbering","fixed_increment") else 1e-12)


def fixtures():
    """CPU-only controls use the production comparison and feature guards."""
    from .gradients import alignment,errors,difference
    checks = []
    def test(ident,fixture,expected,fn):
        try:
            actual=fn()
        except ValueError as exc:
            actual=str(exc)
        checks.append(dict(case_id="E-"+ident,fixture=fixture,expected=expected,actual=actual))
    nonuniform = np.array([3.,1.,-2.])
    force = np.zeros(3)
    wrong = np.array([2,0,1])
    test("REG-BIAS","zero response + constant 1e-5 m","bias",
         lambda:"clean" if _linear(_compare(force+1e-5,force,"u",list("abc")),"zero") else "bias")
    test("REG-ORDER","same permutation used as inverse","sentinel_mapping",lambda:_sentinel(wrong,wrong))
    test("REG-REVERSE","wrong node mapping","renumbering",
         lambda:"clean" if _permutation_error(_compare(nonuniform[wrong],nonuniform,"u",list("abc")),
                                              1.,torch.float32)["passed"] else "renumbering")
    test("REG-LEAK","extra FE channel in input","forbidden_regression_feature",
         lambda:_safe_x(dict.fromkeys([*FIELDS.values(),"actual_force_N","N_FE"],force)))
    test("REG-ORDER-PASS","nonuniform exact inverse","pass",
         lambda:_sentinel(wrong,np.argsort(wrong)) or "pass")
    test("GRAD-ZERO","zero AD vector, nonzero FE, cosine undefined","near_zero",
         lambda:"near_zero" if alignment(force,nonuniform,1.)["cosine"] is None else "escaped")
    data = {x:np.array([1./(1.-x)]) for x in (0.,.0005,.001,.002)}
    test("GRAD-STENCIL","second order boundary difference","pass",
         lambda:"pass" if errors([difference(data,0.,h) for h in (.001,.0005)],np.ones(1),1e-6)[3] else "failed")
    test("GRAD-SECANT","substituted first order secant","rejected",
         lambda:"rejected" if not errors([(data[h]-data[0.])/h for h in (.001,.0005)],np.ones(1),1e-6)[3] else "escaped")
    return checks


def _states(audit):
    manifest = "regression_manifest.csv"
    audit.allowed.add((ORIGINAL,manifest))
    from .dataset import audit_pairs
    _,_,subset = audit_pairs(audit.ds.pairs)
    tags = {p[choice]:p for p in subset for choice in ("healthy","damaged")}
    check(len(tags)==6, "regression_scope")
    table = indexed(rows(audit.get(ORIGINAL,manifest)),lambda r:(r["tag"],r["case"]),
                    [(tag,c) for tag in tags for c in CASES],"regression")
    return tags,table


def _load_state(audit,tag,meta,table):
    all_cases = [table[tag,c] for c in CASES]
    refs = json.loads(all_cases[0]["sha256"])
    stage = f"regression/{tag}"
    check(all(r["seat_id"]==meta["seat_id"] and r["sentinel_errors"]=="0" and
              r["evidence"]==(ORIGINAL/stage).relative_to(ctl.RUNS).as_posix() and
              json.loads(r["sha256"])==refs for r in all_cases), "regression_sources")
    check(sum(int(r["additional_rhs"]) for r in all_cases)==10,"regression_rhs")
    audit.allowed.update((ORIGINAL,stage+"/"+f) for f in (
         "nominal.json","transformation.json","physical.npz","permuted.npz","forces_N.npz",
         "responses.npz","channel_checks.csv"))
    def src(name,kind="inputs"):
        return audit.get(ORIGINAL,stage+"/"+name,kind,refs[name])
    nominal = ctl.read_json(src("nominal.json"))
    model = nominal["model"]
    s = nominal["state"]
    check(all(s["state_id"]==r["state_id"] and model["mech_config_id"]==r["mech_config_id"] and
              nominal["geometry_id"]==r["geometry_id"] for r in all_cases),"regression_nominal")
    check(not nominal["solver_automatic_gravity"] and
          s["damage"]==([] if tag==meta["healthy"] else [
              dict(member_id=meta["member_id"],mechanism="axial_modulus_loss",d=.25)]), "regression_damage")
    tr = ctl.read_json(src("transformation.json"))
    seat = int(meta["seat_id"][-2:])
    check(tr["stream"]==[30,2,seat,1] and tr["axial_orientation"]=="tension_positive","map_provenance")
    x = audit.ds.inputs(tag)
    tr = {k:np.asarray(v) for k,v in tr.items() if isinstance(v,list)}
    nodes,bars,dofs = [tr[k+"_new_to_old"] for k in ("node","bar","dof")]
    for axis in ("node","bar","dof"):
        _sentinel(tr[axis+"_new_to_old"],tr[axis+"_old_to_new"])
    check(np.array_equal(dofs,(3*nodes[:,None]+np.arange(3)).ravel()) and
          np.array_equal(tr["reversed_new_indices_0based"],np.arange(1,len(bars),2)), "DOF_mapping")
    inverses = np.argsort(nodes)
    rearranged = {}
    for field in FIELDS.values():
        if field=="connectivity":
            value = inverses[x[field][bars]]
            value[1::2] = value[1::2,::-1].copy()
        else:
            value = x[field][nodes if field in ("supports","xyz_m") else bars]
        rearranged[field] = value
    for name,target in (("physical.npz",x),("permuted.npz",rearranged)):
        got = arrays(src(name))
        check(set(got)==set(FIELDS),"regression_feature_schema")
        for old,new in FIELDS.items():
            check(got[old].dtype==target[new].dtype and np.array_equal(got[old],target[new]),
                  "regression_feature_"+old)
    force = arrays(src("forces_N.npz"))
    check(set(force)==set(LOADS),"load_set")
    f = force["F"]
    expected = dict(F=force["D"]+force["W+X"],neg_F=-f,twice_F=2*f,neg_D=-force["D"],
                    D_plus_Lr=force["D"]+force["Lr"],zero=np.zeros_like(f),permuted_F=f[dofs])
    check(all(np.array_equal(force[k],v) for k,v in expected.items()) and
          np.array_equal(force["D"]+force["neg_D"],force["zero"]),"regression_actual_force")
    ids = entity_ids(model,x["supports"])
    ids["R"] = entity_ids(model,~x["supports"])["u"]
    raw = arrays(src("responses.npz","regression_truth"))
    check(set(raw)=={load+"_"+q for load in LOADS for q in ("u","N","R")},"regression_raw_keys")
    fixed = x["supports"].ravel()
    truth = {q:{} for q in ("u","N","R")}
    for q in truth:
        for name in LOADS:
            z = raw[name+"_"+q]
            if name=="permuted_F":
                z = z[tr["bar_old_to_new" if q=="N" else "dof_old_to_new"]]
            truth[q][name] = z if q=="N" else z[~fixed if q=="u" else fixed]
    channels = rows(src("channel_checks.csv","regression_truth"))
    expected_keys = [(case,name,q) for q in truth for case,name,_,_ in _equations(truth[q])]
    old = indexed(channels,lambda r:(r["check"],r["load_id"],r["channel"]),expected_keys,
                  "regression_FE_channels")
    fe_checks = []
    for q in truth:
        for case,name,a,b in _equations(truth[q]):
            v = _compare(a,b,q,ids[q])
            check(_linear(v,case) and np.isclose(v["error_l2"],float(old[case,name,q]["l2"]),rtol=1e-12,atol=0.),
                  "regression_FE_limit_"+case)
            fe_checks.append(dict(tag=tag,case=case,load_id=name,passed=True,
                                  reference_sha256=refs["responses.npz"],**v))
    return (x,rearranged,force,tr,ids,truth),fe_checks



def _evaluate(net,x,dtype,backprop):
    from .model import prepare
    graph = prepare(_safe_x(x),"cuda",dtype)
    net.train(backprop)
    net.zero_grad(set_to_none=True)
    with torch.set_grad_enabled(backprop):
        y = net(graph)
        check(all(torch.isfinite(y[k]).all().item() for k in ("u","N","su","sN")), "forward_nonfinite")
        grad_max = 0.
        if backprop:
            # A genuine zero-load training loss, with zero reference and no optimizer update.
            loss = sum(((y[q]/y["s"+q])**2).mean() for q in CHANNELS)/2.
            check(torch.isfinite(loss).item(),"zero_loss_nonfinite")
            loss.backward()
            grads = [v.grad for v in net.parameters() if v.requires_grad]
            check(grads and all(g is not None for g in grads), "zero_missing_grad")
            grad_max = float(torch.stack([g.detach().abs().max() for g in grads]).max())
            check(np.isfinite(grad_max),"zero_backward_nonfinite")
            net.zero_grad(set_to_none=True)
            net.eval()
    return {q:y[q].detach().cpu().double().numpy() for q in CHANNELS}, {
            q:float(y["s"+q].detach().item()) for q in CHANNELS}, grad_max


def _network(folder,net,arm,epoch,pin,dtype,tag,data):
    x,permuted,force,tr,ids,truth = data
    precision = "fp32" if dtype==torch.float32 else "fp64"
    info = dict(arm=arm,epoch=epoch,snapshot_sha256=pin,precision=precision,tag=tag)
    y = {q:{} for q in CHANNELS}
    scales = {}
    vectors = {}
    scores = []
    for load in LOADS:
        props = permuted if load=="permuted_F" else x
        a = props|dict(actual_force_N=force[load].reshape(-1,3))
        vals,scales[load],peak = _evaluate(net,a,dtype,load=="zero")
        if load=="zero":
            backward = peak
        if load=="permuted_F":
            full = np.zeros_like(force[load])
            full[~props["supports"].ravel()] = vals["u"]
            vals["u"] = full[tr["dof_old_to_new"]][~x["supports"].ravel()]
            vals["N"] = vals["N"][tr["bar_old_to_new"]]
        for q in CHANNELS:
            y[q][load] = vals[q]
            vectors[load+"_"+q] = vals[q]
            scores.append(dict(**info,load_id=load,**_compare(vals[q],truth[q][load],q,ids[q])))
    dst = folder/"regression_vectors"/arm/precision/(tag+".npz")
    fp = save_arrays(dst,vectors)
    results = []
    for q in CHANNELS:
        for case,load,left,right in _equations(y[q]):
            metric = _compare(left,right,q,ids[q])
            extra = (_permutation_error(metric,scales["F"][q],dtype) if case=="renumbering"
                     else dict(passed=None))
            results.append(dict(**info,case=case,load_id=load,collected=True,**metric,**extra,
                    interpretation="hard_equivariance" if case=="renumbering" else "physical_deviation_only",
                    zero_backward_max_abs=backward if case=="zero" else None,
                    vectors=dst.relative_to(folder).as_posix(),vectors_sha256=fp))
    return results,scores


def run(run,seed,tick):
    from .dataset import Dataset
    start = perf_counter()
    audit = Audit(run,Dataset(run,"audit"),"regressions")
    results,fe,scores = [],[],[]
    try:
        snapshots = audit.checkpoints(("best",))
        tags,table = _states(audit)
        data = {}
        for tag,meta in tags.items():
            data[tag],channels = _load_state(audit,tag,meta,table)
            fe.extend(channels)
        check(len(fe)==126,"FE_channel_coverage")
        tick("regression_FE_6x6")
        trials = 0
        for _,(weights,aliases) in snapshots.items():
            for alias in aliases:
                arm,epoch,pin = (alias[k] for k in ("arm","epoch","sha256"))
                for dtype in (torch.float32,torch.float64):
                    model = restore(weights,dtype)
                    for tag,inputs in data.items():
                        output,ref = _network(run,model,arm,epoch,pin,dtype,tag,inputs)
                        results.extend(output)
                        scores.extend(ref)
                        trials += 1
                        checks=[r for r in output if r["case"]=="renumbering"]
                        check(len(checks)==2 and all(r["passed"] is True for r in checks),
                              f"renumbering_limit_{arm}_{tag}_{dtype}")
                        tick(f"regression_{arm}_{tag}_{dtype}")
                    del model
        expected = 2*2*6*7*2
        check(len(scores)==2*2*6*10*2 and trials==24 and len(results)==expected==len({
            tuple(r[k] for k in ("arm","precision","tag","load_id","channel")) for r in results}),
            "regression_coverage")
        summary = dict(passed=True,states=6,arms=2,rows=len(results),expected=expected,
                       sentinel_errors=0,zero_backward=trials,fe_channels=len(fe),seed=seed,
                       seconds=perf_counter()-start,output_vs_FE_channels=len(scores))
        for precision in ("fp32","fp64"):
            summary["max_"+precision+"_ratio"] = max(r["ratio"] for r in results
                if r["case"]=="renumbering" and r["precision"]==precision)
        for q in CHANNELS:
            summary["max_zero_"+q] = max(r["error_l2"] for r in results if r["case"]=="zero" and r["channel"]==q)
        ctl.dumped(run/"regression_checks.json",summary)
        return summary
    finally:
        if results:
            ctl.table(run/"symmetry_regression.csv",results)
        if fe:
            ctl.table(run/"regression_fe.csv",fe)
        if scores:
            ctl.table(run/"regression_vs_fe.csv",scores)
        audit.close()
