"""Normalized evidence. Bind actual forces separately from the coefficient-defined linear combination."""
import gzip, json
import numpy as np
from .plan import schema, BASE, case_type, key, plain, require, ctl, fingerprint
from ..p2_schema import schema_forces as sf

CHANNELS=("u","N","R")
FLOOR={"u":1e-12,"N":1e-6,"R":1.}


def array_record(path,obj):
    ctl.write(path,gzip.compress(schema.canonical_json(plain(obj)).encode("utf8"),compresslevel=2,mtime=0))


def read_record(path):
    return json.loads(gzip.decompress(path.read_bytes()))


def save_arrays(path,**arrays):
    require(all(np.isfinite(x).all() for x in arrays.values()),"nonfinite_archive")
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("xb") as f:
        np.savez_compressed(f,**arrays)


def fp(m,F):
    return schema.force_fingerprint(m["node_ids"],np.asarray(F).reshape(-1,3))


def components(m):
    return {name+"."+part:v*c for name,c in (("D",1.),("Lr",.75),("W+X",.45))
            for part,v in m["parts"][name].items()}


def combine(solutions,coeff):
    return {ch:np.column_stack([solutions[b][ch] for b in BASE])@coeff for ch in CHANNELS}


def subset(m,x,ch):
    return x if ch=="N" else x[m["free" if ch=="u" else "fixed"]]


def compare(m,x,y,kind,case,limit,channels=CHANNELS,zero=False):
    rows=[]
    for q in channels:
        a,b=(subset(m,v[q],q) for v in (x,y))
        require(a.shape==b.shape and a.size and np.isfinite(a).all() and np.isfinite(b).all(),"invalid_channel")
        error=np.abs(a-b)
        bad=int(error.argmax())
        if q=="N":
            worst=m["member_ids"][bad]
        else:
            j=int(m["free" if q=="u" else "fixed"][bad])
            worst=m["node_ids"][j//3]+"."+"XYZ"[j%3]
        ref=float(np.linalg.norm(b))
        delta=float(np.linalg.norm(error))
        rel=delta/max(ref,FLOOR[q])
        absolute=zero and ref<=FLOOR[q]
        bound=(1e-12 if q=="u" else 1e-9) if absolute else limit
        val=delta if absolute else rel
        row=dict(check=kind,load_id=case,channel=q,reference_norm=ref,floor=FLOOR[q],l2=delta,rel=rel,
                 max_abs=float(error[bad]),worst_id=worst,absolute_test=absolute,limit=bound,
                 passed=bool(np.isfinite(val) and val<=bound),nonfinite_count=0)
        if q=="N" and kind.startswith("cross"):
            peak=max(abs(b))
            small=error[abs(b)<1e-3*peak] if peak else error
            row.update(near_zero_count=len(small),near_zero_max_N=float(small.max(initial=0.)),
                       near_zero_l2_N=float(np.linalg.norm(small)))
        rows.append(row)
    return rows


def strength(x,y,free):
    out={}
    for q in ("u","N"):
        a,b=(s[q][free] if q=="u" else s[q] for s in (x,y))
        n=float(np.linalg.norm(a))
        delta=float(np.linalg.norm(b-a))
        tau=max(1e-6 if q=="u" else 10.,n*.001)
        require(np.isfinite([n,delta,tau]).all(),"nonfinite_increment")
        out.update({q+"_healthy_norm":n,q+"_delta":delta,q+"_tau":tau,q+"_strong":delta>tau})
    return out|dict(dual=out["u_strong"] and out["N_strong"])


def contract(g,nominal,st,m,other,combos,extra,ood,ledger):
    l2=nominal|dict(states=[st])
    identity=dict(geometry_id=l2["geometry_id"],mech_config_id=l2["mech_config_id"],state_id=st["state_id"])
    ids=m["node_ids"]
    rows={(r["basis"],r["component"]):r for r in m["load_balance"]}
    truth={"external_forces_N":{},"net_force_N":{}}
    bases=[]
    for b in BASE:
        force=m["forces"][b]
        terms=[]
        if b=="D":
            parts={p:m["parts"][b][p].reshape(-1,3) for p in sf.WEIGHT_PARTS}
            terms.append(dict(physical_source="self_weight",region="all",normal=[0.,0.,-1.],area_m2=0.,
                              self_weight=True,force_N=sum(parts.values()),part_forces_N=parts))
        for p,x in m["parts"][b].items():
            if p in sf.WEIGHT_PARTS:
                continue
            row=rows[b,p]
            region=row["region"]
            terms.append(dict(physical_source=p,region=region,area_m2=row["area_m2"],self_weight=False,
                              normal=[0.,0.,1.],normal_field="geometric_loads.normal",force_N=x.reshape(-1,3)))
            truth["external_forces_N"].setdefault(b,{})[p]={region:other["parts"][b][p].reshape(-1,3)}
        bases.append(dict(id=b,role="synthetic_reference",components=terms,solver_automatic_gravity=False,
                          actual_force_N=force.reshape(-1,3),**fp(m,force)))
        truth["net_force_N"][b]=other["forces"][b].reshape(-1,3).sum(axis=0)
    matrix=np.column_stack([m["forces"][k] for k in BASE])
    definitions=[dict(id=k,coefficients=a,**fp(m,matrix@a)) for k,a in combos.items()]
    load=dict(version=schema.VERSION,**identity,node_order=ids,bases=bases,basis_count=8,
              combos=definitions,combo_count=24,combo_coefficient_precision="exact finite decimals as in combos.csv",
              self_weight_basis="D",direct_C06_actual=fp(m,sum(components(m).values())),
              geometry_integration_ref=extra)
    for name in ("full","free"):
        stats=m["checks"][name+"_rank"]
        load["rank_"+name]=stats["rank"]
        load["spectrum_"+name]=stats["original_singular_values_N"]
    if ood is not None:
        constraints={(s["node_id"],s["axis"]) for s in l2["supports"]}
        binding,_=sf.load_binding(load,constraints)
        origin=dict(source_id=ledger[-1]["node_id"]+".Z",source_role="maintenance_-1000N",
                    sha256=schema.digest(plain(ledger)),independent=True,known_old_combo=False)
        provenance=dict(binding=binding,source=origin,**fp(m,ood))
        truth["ood_sources"]={"OOD":provenance}
        projection=dict(version=sf.PROJECTION_VERSION,decision="novel",healthy_state_id=st["state_id"],
                        basis_sha256=schema.digest([dict(id=r["id"],sha256=r["force_sha256"]) for r in bases]),
                        eta=ledger[-1]["eta"],eta_raw=ledger[-1]["eta_raw"])
        load["ood_loads"]=[dict(id="OOD",**provenance,actual_force_N=ood.reshape(-1,3),projection=projection)]
        load["ood_ids"]=["OOD"]
    load=plain(load)
    load["load_set_id"]=sf.load_set_identity(load)
    return dict(l0=g["l0"],l1=g["l1"],l2=l2,l3=load),truth


def verify_outputs(run,record,truth,m,loads,solutions,metrics,raw,log):
    load=record["l3"]
    def relpath(p):
        return dict(path=p.relative_to(run).as_posix(),sha256=fingerprint(p)["sha256"].lower())
    rawref,checkref=relpath(raw),relpath(log)
    truth["response_evidence"]={}
    labels=[]
    keys=[]
    for k,v in solutions.items():
        rawref=relpath(run/"ood_eval"/(m["tag"]+".npz") if k=="OOD" else raw)
        st=record["l2"]["states"][0]
        fullkey=key(load["geometry_id"],load["mech_config_id"],st,k)
        keys.append(fullkey)
        chans=[]
        for q in CHANNELS:
            index=m["member_ids"] if q=="N" else [[m["node_ids"][j//3],"XYZ"[j%3]]
                    for j in m["free" if q=="u" else "fixed"]]
            chans.append(dict(name=q,units="m" if q=="u" else "N",index=index,values=subset(m,v[q],q).tolist()))
        shape=next(r for r in (*load["bases"],*load["combos"],*load.get("ood_loads",[])) if r["id"]==k)
        row=plain(dict(geometry_id=fullkey[0],mech_config_id=fullkey[1],state_id=fullkey[2],case_type=case_type(k),
                       case_id=k,solver_id=fullkey[5],solve_source="direct",channels=chans,status="verified",
                       raw_output_ref=rawref,validation_ref=checkref,validation={"maximum":metrics[k]["maximum"]},
                       actual_F=fp(m,loads[k]),**{field:shape[field] for field in sf.FORCE_KEYS}))
        truth["response_evidence"][fullkey]=dict(passed=True,raw_output=rawref,validation=checkref,
                                                   record_sha256=schema.digest(row))
        labels.append(row)
    record["l4"]=dict(version=schema.VERSION,load_set_id=load["load_set_id"],feature={"channels":[]},
                      labels=labels,audit=dict(N_convention="tension_positive",R_convention="support_on_structure"))
    result=schema.validate_record(record,"verified_response",truth)
    require(len(result["response_keys"])==len(keys),"L4_coverage")
    return keys
