"""Frozen post-selection audit of M and coupled-area G directional derivatives (§5.3)."""
import csv
import gzip
import json
from collections import defaultdict
from time import perf_counter

import numpy as np
import torch

from .. import pilot as ctl
from ..p2_schema.gate_guard import fingerprint
from ..p2_schema.schema import force_fingerprint, state_fingerprint

ORIGINAL = ctl.RUNS/"p2_2a/20261215T011228_bfe6c3d8"
REVISION = ctl.RUNS/"p2_2a/20261215T122526_dc46acdd"
PINS = {
    ORIGINAL: "38528CF2EB288B36EFDFC797E25F04D046EAEF378F9A90006C803FE7F8FDA5EE",
    REVISION: "82EB7F215A498A8424716C7837A49BA729F52C642866F6E88FC649E4C56673B9",
}
STEPS = (.001, .0005)
POINTS = (0., .10)
STENCIL = (0., .0005, .001, .002, .099, .0995, .10, .1005, .101)
CHANNELS = ("u", "N")
ROLES = {"upper_chord":0, "lower_chord":1, "web":2}


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    return fingerprint(path)["sha256"]


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def arrays(path, keys=None):
    # Hydrate only requested C06 columns from a multi-case archive.
    with np.load(path, allow_pickle=False) as data:
        check(len(data.files)==len(set(data.files)), "duplicate_array_name")
        out = {k:data[k] for k in (data.files if keys is None else keys)}
    check(out and all(v.size and np.isfinite(v).all() for v in out.values()), "nonfinite_array")
    return out


def save_arrays(path, output):
    ctl.check_path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("xb") as f:
        np.savez_compressed(f,**output)
    return sha(path)


def indexed(items, key, expected, name):
    lookup = {key(r):r for r in items}
    check(len(lookup)==len(items) and set(lookup)==set(expected)
          and all(r["passed"]=="True" for r in items),name+"_keys_or_pass")
    return lookup


class Audit:
    """Verify each requested file against the two sealed D indices before use."""
    def __init__(self, folder, ds, purpose):
        self.folder, self.ds, self.purpose = folder, ds, purpose
        self.log = []
        self.allowed = set()
        self.pins = {}
        for root,pin in PINS.items():
            src = root/"gate.json"
            self._check(src,pin,"manifest")
            gate = ctl.read_json(src)
            check(gate["technical_status"]=="通过" and gate["run_id"]==root.name, "audit_gate")
            self.pins[root] = gate["sealed_sha256"]

    def _check(self, path, pin, kind):
        ctl.check_path(path)
        ok = pin and sha(path)==pin
        self.log.append(dict(purpose=self.purpose,tag=path.parent.name,kind=kind,
                             path=path.relative_to(ctl.ROOT).as_posix(),sha256=pin,allowed=bool(ok)))
        check(ok, self.purpose+"_changed_source_"+path.name)
        return path

    def get(self, root, name, kind="manifest", pin=None):
        check((root,name) in self.allowed, "audit_unlisted_"+name)
        got = self.pins[root][name]
        check(pin is None or pin==got, self.purpose+"_source_reference")
        return self._check(root/name,got,kind)

    def checkpoints(self, roles):
        from .development import digest
        lock = self.folder/"selection.json"
        stage = ctl.read_json(self.folder/"stages/development.json")
        select = ctl.read_json(self._check(lock,stage["stats"]["selection_sha256"],"selection"))
        lookup = {}
        for arm in ("B0","B1"):
            record = select[arm]
            check(record["last"]==100 and record["second"]==2 and
                  1<=record["best"]<=100, "incomplete_selection")
            for role in roles:
                epoch = record[role]
                pin = record["sha256"][str(epoch)]
                path = self._check(self.folder/"weights"/arm/f"epoch{epoch:03d}.pt",pin,"weights")
                values = torch.load(path,map_location="cpu",weights_only=True)
                for tensor in values.values():
                    check(torch.isfinite(tensor).all().item(), "nonfinite_weights")
                key = digest(values)
                check(record["model_sha256"][str(epoch)]==key,"selection_parameters")
                # Several selection roles may refer to one tensor-exact snapshot.
                if key not in lookup:
                    lookup[key] = [values, []]
                lookup[key][1].append(dict(arm=arm,role=role,epoch=epoch,sha256=pin))
        return lookup

    def close(self):
        ctl.table(self.folder/"access"/(self.purpose+".csv"),self.ds.log+self.log)


def restore(values,dtype):
    from .model import Net
    model = Net()
    model.load_state_dict(values,strict=True)
    return model.to(device="cuda",dtype=dtype).eval()


def entity_ids(nominal, mask):
    return {"u":[f"{node}.{axis}" for node,fix in zip(nominal["node_ids"],mask,strict=True)
                 for axis,constrained in zip("XYZ",fix,strict=True) if not constrained],
            "N":nominal["member_ids"]}


def difference(series, point, h):
    if point==0.:
        return (4*(series[h]-series[0.])-(series[2*h]-series[0.]))/(2*h)
    return (series[round(point+h,4)]-series[round(point-h,4)])/(2*h)


def errors(diffs, derivative, tau):
    den = max(float(np.linalg.norm(derivative)),tau/.1)
    vals = [float(np.linalg.norm(y-derivative))/den for y in diffs]
    check(np.isfinite([*vals,den]).all() and den>0, "nonfinite_gradient")
    limit = max(.8*vals[0],1e-7)
    return den, vals, limit, vals[1]<=1e-5 and vals[1]<=limit


def alignment(pred, truth, tau):
    a,b = float(np.linalg.norm(pred)),float(np.linalg.norm(truth))
    lower = 1e-12*tau/.1
    check(np.isfinite([a,b,lower]).all(),"nonfinite_alignment")
    cos = None if min(a,b)<=lower else float((pred@truth)/(a*b))
    return dict(ad_norm=a, fe_norm=b, near_zero_cutoff=lower, prediction_near_zero=a<=lower,
                fe_evaluable=b>lower, amplitude_ratio=a/b if b>lower else None,
                cosine=cos, negative=None if cos is None else cos<0.)


def _files(audit):
    audit.allowed.update({(ORIGINAL,"gradient_manifest.csv"),(REVISION,"tables/gradient_sources.csv")})
    table = indexed(rows(audit.get(ORIGINAL,"gradient_manifest.csv")),
           lambda r:(int(r["direction"]),float(r["point"]),r["channel"],float(r["h"])),
           [(j,p,q,h) for j in range(19) for p in POINTS for q in CHANNELS for h in STEPS],"gradient")
    sources = indexed(rows(audit.get(REVISION,"tables/gradient_sources.csv")),
           lambda r:(int(r["direction"]),float(r["d"])),
           [(j,d) for j in range(19) for d in STENCIL],"gradient_sources")
    from .dataset import audit_pairs
    v,anchor,_ = audit_pairs(audit.ds.pairs)
    check(len(v)==18, "V_direction_count")
    wanted = {(r["seat_id"],r["member_id"],"M") for r in v}
    wanted.add(("seat_00",anchor["member_id"],"G"))
    check({(r["seat_id"],r["member_id"],r["mode"]) for r in table.values()}==wanted and
          len(wanted)==19, "gradient_role_or_member")
    return table,sources


def _direction(audit,j,table,sources):
    first = table[j,0.,"u",.001]
    seat,member,mode = (first[k] for k in ("seat_id","member_id","mode"))
    tag = "s"+seat[-2:]+"_H"
    x = audit.ds.inputs(tag)
    model_ref = f"contracts/in_dist/models/{seat}.json.gz"
    audit.allowed.add((REVISION,model_ref))
    model = json.loads(gzip.decompress(audit.get(REVISION,model_ref,"inputs").read_bytes()))["nominal"]
    idx = model["member_ids"].index(member)
    ids = entity_ids(model,x["supports"])
    check(not x["continuous_damage"].any() and ROLES[first["member_role"]]==x["member_role"][idx],
          "gradient_target")
    free = np.flatnonzero(~x["supports"].ravel())
    indicator = np.zeros_like(x["continuous_damage"])
    indicator[idx] = 1.
    force0 = x["actual_force_N"]
    fprime = np.zeros_like(force0)
    if mode=="G":
        a,b = x["connectivity"][idx]
        length = np.linalg.norm(x["xyz_m"][b]-x["xyz_m"][a])
        m0 = x["area_m2"][idx]*x["density_kg_m3"][idx]*length
        fprime[[a,b],2] = 9.81*m0/2
    source_keys = []
    series = {"u":{},"N":{}}
    for d in STENCIL:
        st = sources[j,d]
        current = f"s{seat[-2:]}_{mode}_{member}_{round(d*1e4):04d}" if d else tag
        damage = [dict(member_id=member,mechanism=("axial_modulus_loss" if mode=="M" else "axial_area_loss"),d=d)] if d else []
        state_id = state_fingerprint(model["mech_config_id"], damage,
                                    "coupled_self_weight" if mode=="G" and d else "fixed_load")
        key = [model["geometry_id"],model["mech_config_id"],state_id,"direct_combo","C06","Python_FP64","direct"]
        check(st["tag"]==current and json.loads(st["key"])==key, "gradient_source_key")
        source_keys.append(key)
        src = f"states/{current}/responses.npz"
        audit.allowed.add((ORIGINAL,src))
        z = arrays(audit.get(ORIGINAL,src,"C06_gradient_reference",st["source_sha256"]),
                   ("C06_u","C06_N","C06_F"))
        F = z["C06_F"].reshape(force0.shape)
        check(all(st[k]==v for k,v in force_fingerprint(model["node_ids"],F).items()) and
              np.linalg.norm(force0+d*fprime-F)<=1e-10*max(np.linalg.norm(F),1.), "gradient_F")
        series["u"][d],series["N"][d] = z["C06_u"][free],z["C06_N"]
    tau = {q:max(float(np.linalg.norm(vals[0.]))*.001,1e-6 if q=="u" else 10.) for q,vals in series.items()}
    delta = {q:float(np.linalg.norm(vals[.1]-vals[0.])) for q,vals in series.items()}
    dual = all(delta[q]>tau[q] for q in CHANNELS)
    truth = {}
    for p in POINTS:
        name = f"gradients/direction{j:02d}/point_{round(p*100)}.npz"
        audit.allowed.add((ORIGINAL,name))
        pin = table[j,p,"u",.001]["output_sha256"]
        path = audit.get(ORIGINAL,name,"gradient_truth",pin)
        z = arrays(path)
        check(np.array_equal(z["free"],free) and
              np.linalg.norm(z["f_prime"]-fprime.ravel())<=1e-10*max(1.,np.linalg.norm(fprime)), "gradient_fprime")
        for q in CHANNELS:
            fd = [difference(series[q],p,h) for h in STEPS]
            den,e,limit,passed = errors(fd,z[q],tau[q])
            for i,h in enumerate(STEPS):
                t = table[j,p,q,h]
                check(t["seat_id"]==seat and t["member_id"]==member and t["mode"]==mode and
                      t["member_role"]==first["member_role"] and t["load_id"]=="C06" and
                      t["output_ref"]==path.relative_to(ctl.ROOT).as_posix() and t["output_sha256"]==pin and
                      json.loads(t["evaluation_keys"])==source_keys and t["strong"]==str(delta[q]>tau[q]) and
                      t["dual"]==str(dual) and np.array_equal(fd[i],z[f"fd_{q}_{('coarse','fine')[i]}"]) and
                      np.allclose([float(t[k]) for k in ("tau","delta_at_010","error","denominator")],
                                  [tau[q],delta[q],e[i],den],atol=0,rtol=1e-12) and passed,
                      f"FE_gradient_hard_stop_{j}_{p}_{q}_{h}")
            truth[p,q] = dict(derivative=z[q],errors=e,limit=limit,den=den,pin=pin)
    return dict(seat_id=seat,member_id=member,member_role=first["member_role"],mode=mode,direction=j,
                dual=dual), x, ids, indicator, fprime, tau, delta, truth



def _model_series(net,x,mode,indicator,fprime):
    """One scalar leaf, including the health point. Never inject a stored tangent."""
    from .model import prepare
    def as_double(value):
        return torch.as_tensor(value,device="cuda",dtype=torch.float64)
    mask,base,slope = map(as_double,(indicator,x["actual_force_N"],fprime))
    zero = torch.zeros_like(mask)
    def evaluate(s):
        fraction = mask*s
        graph = prepare(x,"cuda",torch.float64,d=fraction if mode=="M" else zero,
                        area=fraction if mode=="G" else zero,force=base+s*slope)
        output = net(graph)
        return output["u"],output["N"]
    def host(t):
        value = t.detach().cpu().numpy()
        check(value.dtype==np.float64 and value.ndim==1 and value.size and
              np.isfinite(value).all(), "gradient_network_finite")
        return value
    results = {k:{} for k in CHANNELS}
    tangent = {}
    for value in STENCIL:
        s = as_double(value)
        if value in POINTS:
            s.requires_grad_(True)
            check(s.is_leaf and s.requires_grad,"severity_leaf")
            y,dy = torch.autograd.functional.jvp(evaluate,s,torch.ones_like(s),
                                                 create_graph=False,strict=True)
            for q,v in zip(CHANNELS,dy,strict=True):
                tangent[value,q] = host(v)
        else:
            with torch.no_grad():
                y = evaluate(s)
        for q,v in zip(CHANNELS,y,strict=True):
            results[q][value] = host(v)
    return results,tangent


def _model_rows(folder,key,aliases,net,inputs):
    meta,x,ids,mask,fprime,tau,delta,truth = inputs
    y,dy = _model_series(net,x,meta["mode"],mask,fprime)
    results = []
    saved = {}
    for q in CHANNELS:
        for d,vec in y[q].items():
            saved[f"{q}_{round(10000*d):04d}"] = vec
    for p in POINTS:
        for q in CHANNELS:
            z = truth[p,q]
            ad = dy[p,q]
            check(ad.shape==z["derivative"].shape==(len(ids[q]),),"gradient_map")
            saved[f"AD_{q}_{round(10000*p):04d}"] = ad
            fd = [difference(y[q],p,h) for h in STEPS]
            den,e,limit,passed = errors(fd,ad,tau[q])
            align = alignment(ad,z["derivative"],tau[q])
            for i,h in enumerate(STEPS):
                diff = np.abs(fd[i]-ad)
                worst = int(np.argmax(diff))
                saved[f"FD_{q}_{round(10000*p):04d}_{round(10000*h):02d}"] = fd[i]
                results.append(dict(snapshot=key,aliases=aliases,arm=aliases[0]["arm"],epoch=aliases[0]["epoch"],
                    **meta,point=p,h=h,channel=q,units="m" if q=="u" else "N",
                    delta_at_010=delta[q],tau=tau[q],strong=delta[q]>tau[q],
                    fe_tangent_sha256=z["pin"],fe_error=z["errors"][i],fe_denominator=z["den"],
                    fe_convergence_limit=z["limit"],fe_passed=True,ad_error=e[i],ad_denominator=den,
                    ad_l2=float(np.linalg.norm(diff)),ad_max_abs=float(diff[worst]),ad_worst_id=ids[q][worst],
                    ad_convergence_limit=limit,fine_limit=1e-5,passed=passed,nonfinite_count=0,**align))
    dst = folder/"directional_vectors"/key[:20]/f"direction{meta['direction']:02d}.npz"
    fp = save_arrays(dst,saved)
    for r in results:
        r.update(vectors=dst.relative_to(folder).as_posix(),vectors_sha256=fp)
    return results


def statistics(group):
    directional = [r["cosine"] for r in group if r["cosine"] is not None]
    ratios = [r["amplitude_ratio"] for r in group if r["amplitude_ratio"] is not None]
    negative = sum(v<0 for v in directional)
    return dict(effective=len(directional),evaluable=sum(r["fe_evaluable"] for r in group),
                near_zero=sum(r["prediction_near_zero"] for r in group),
                negative=negative,negative_fraction=negative/len(directional) if directional else None,
                cosine_mean=float(np.mean(directional)) if directional else None,
                amplitude_mean=float(np.mean(ratios)) if ratios else None,
                strong=sum(r["strong"] for r in group),weak=sum(not r["strong"] for r in group),
                diagnostic_status=("not_evaluable" if not directional else "weak_only" if
                                   not any(r["strong"] for r in group) else "diagnostic_only"))


def _summaries(folder,results):
    # AD/FE counts are per derivative, not per finite-difference step.
    fine = [r for r in results if r["h"]==.0005]
    groups = defaultdict(list)
    for r in fine:
        k = tuple(r[n] for n in ("snapshot","channel","point","mode","member_role"))
        groups[k+("all",)].append(r)
        groups[k+(("strong" if r["strong"] else "weak"),)].append(r)
    summary = [dict(snapshot=k[0],aliases=g[0]["aliases"],channel=k[1],point=k[2],mode=k[3],
                    member_role=k[4],signal=k[5],n=len(g),**statistics(g)) for k,g in sorted(groups.items())]
    ctl.table(folder/"gradient_summary.csv",summary)
    return dict(max_fe_fine=max(r["fe_error"] for r in fine),max_ad_fine=max(r["ad_error"] for r in fine),
                max_fe_coarse=max(r["fe_error"] for r in results if r["h"]==.001),
                max_ad_coarse=max(r["ad_error"] for r in results if r["h"]==.001),
                **statistics(fine))


def run(run,seed,tick):
    from .dataset import Dataset
    start = perf_counter()
    audit = Audit(run,Dataset(run,"audit"),"gradients")
    results = []
    try:
        snapshots = audit.checkpoints(("best","last"))
        data,refs = _files(audit)
        truth = []
        for j in range(19):
            truth.append(_direction(audit,j,data,refs))
        tick("gradient_FE_19x2x2x2")
        for key,(weights,labels) in snapshots.items():
            model = restore(weights,torch.float64)
            for j,args in enumerate(truth):
                detail = _model_rows(run,key,labels,model,args)
                results.extend(detail)
                tick(f"AD_{key[:8]}_{j:02d}")
            del model
        expected = len(snapshots)*19*2*2*2
        check(len(results)==len({tuple(r[k] for k in ("snapshot","direction","point","channel","h"))
                                  for r in results})==expected,"gradient_audit_denominator")
        summary = _summaries(run,results)
        n_errors = sum(not r["passed"] for r in results if r["h"]==.0005)
        report = dict(passed=not n_errors,snapshots=len(snapshots),directions=19,rows=len(results),
                      expected=expected,ad_failed_channels=n_errors,seed=seed,seconds=perf_counter()-start,**summary)
        ctl.dumped(run/"gradient_checks.json",report)
        check(n_errors==0,f"AD_FD_mismatch_{n_errors}_channels")
        return report
    finally:
        if results:
            ctl.table(run/"gradient_audit.csv",results)
        audit.close()
