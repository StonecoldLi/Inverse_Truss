"""CPU-only reconciliation of the sealed E scores with the D/DR C06 roster.

No model or CUDA imports. For multi-graph runs only the error numerators were
stored, so this verifies their consistency, not the missing prediction vectors.
"""
from collections import defaultdict
import csv
import hashlib
import json
import math
import re

import numpy as np

from ..p2_schema.budget_guard import encode
from . import dataset, metrics
from .data_checks import Archive
from .metrics import require, pair_key

ARMS=("B0","B1")
ROLES={"T":36,"V":18,"B":18,"R":36}
STAGES=("second","best","last")


def _json(path):
    return json.loads(path.read_bytes())


def _rows(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        table=csv.DictReader(f)
        require(table.fieldnames and len(table.fieldnames)==len(set(table.fieldnames)),"score_columns")
        for r in table:
            require(None not in r and None not in r.values(),"score_column_count")
            yield r


def _hash(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest().upper()


def _number(x):
    v=float(x)
    require(math.isfinite(v) and v>=0,"pair_nonfinite_or_negative")
    return v


def _match(row,expected,prefix="",reason="summary"):
    for k,v in expected.items():
        value=row[prefix+k]
        if isinstance(v,float):
            ok=_number(value)==v
        elif isinstance(v,dict):
            ok=(json.loads(value) if isinstance(value,str) else value)==v
        else:
            ok=str(value)==str(v)
        require(ok,reason+":"+prefix+k)


def _indexed(rows,fields,expected,reason):
    by_key={}
    for r in rows:
        k=tuple(r[f] for f in fields)
        require(k not in by_key,reason+"_duplicate")
        by_key[k]=r
    require(set(by_key)==set(expected),reason+"_coverage")
    return by_key


def _plans(run):
    archive=Archive()
    src=archive.obj(dataset.D/"input_plan.json")
    core=archive.table(dataset.D/"damaged_pairs_manifest.csv")
    anchor,=[r for r in archive.table(dataset.D/"anchor_manifest.csv") if r["mode"]=="M"]
    splits=dataset._splits(src,core,anchor)
    denom=list(_rows(run/"frozen_denominators.csv"))
    by_key=_indexed(denom,("group","damaged"),
            ((kind,p["damaged"]) for role in (*ROLES,"single") for p in splits[role]
             for kind in ["anchor" if role=="single" else "core"]),"denominator")
    ref={}
    targets={}
    free={}
    plans={}
    for role in (*ROLES,"single"):
        manifest=_json(run/("data_"+role+".json"))
        pairs=splits[role]
        require(manifest["purpose"]==role and manifest["source_run"]==dataset.REV.name
                and manifest["pairs"]==pairs and set(manifest["allowed"])==dataset._tags(pairs),
                "plan_binding:"+role)
        for t,pins in manifest["allowed"].items():
            root=dataset.DIST/"c06/payload"/t
            require(pins=={k:archive.pin(root/(k+".npz")) for k in ("inputs","targets")},"label_binding")
            if t not in targets:
                targets[t]=dataset._arrays(archive.get(root/"targets.npz"),"targets")
            if t.endswith("_H") and t not in free:
                x=dataset._arrays(archive.get(root/"inputs.npz"),"inputs")
                free[t]=np.flatnonzero(~x["supports"].ravel()).tolist()
        for p in pairs:
            h,d=targets[p["healthy"]],targets[p["damaged"]]
            frozen={}
            label=dict(p)
            for q,units in (("u","m"),("N","N")):
                n=float(np.linalg.norm(h[q]))
                m=float(np.linalg.norm(d[q]))
                delta=float(np.linalg.norm(d[q]-h[q]))
                tau=max(.001*n,metrics.SIGNAL[q])
                frozen.update({q+"_healthy_norm":n,q+"_tau":tau,q+"_delta":delta,q+"_strong":delta>tau})
                label.update({q+"_units":units,q+"_count":len(h[q]),q+"_delta":delta,
                      q+"_tau":tau,q+"_strong":delta>tau})
                for side,value in (("h",n),("d",m)):
                    label[side+"_"+q+"_norm"]=value
                    label[side+"_"+q+"_denom"]=max(metrics.FLOOR[q],value)
            frozen["dual"]=label["dual"]=frozen["u_strong"] and frozen["N_strong"]
            kind="anchor" if role=="single" else "core"
            _match(by_key[kind,p["damaged"]],p|frozen,reason="frozen")
            if role!="single":
                ref[p["damaged"]]=(label,free[p["healthy"]])
        if role!="single":
            plans[role]=metrics.bind_denominators(pairs,denom)
    return plans,ref


def _identity(r,ref):
    tag=r["damaged"]
    require(tag in ref,"pair_state")
    label,free=ref[tag]
    require(pair_key(r)==pair_key(label),"pair_identity")
    _match(r,label,reason="pair_label")
    require(r["status"]=="completed" and r["nonfinite"]=="0","pair_status")
    return label,free


def _row(r,ref):
    label,free=_identity(r,ref)
    result=dict(label,status="completed")
    for q in metrics.CHANNELS:
        count=label[q+"_count"]
        for pre in ("h_","d_",""):
            prefix=pre+q+"_"
            field=prefix+("" if pre else "delta_")
            err=_number(r[field+"abs"])
            index=int(r[prefix+"worst_index"])
            peak=_number(r[prefix+"max_abs"])
            require(0<=index<count and peak<=err<=math.sqrt(count)*peak*(1+1e-12),"pair_component")
            if q=="u":
                j=free[index]
                identity=f"{j//3+1}.{'XYZ'[j%3]}"
            else:
                identity=str(index+1)
            require(r[prefix+"worst_id"]==identity,"pair_component_id")
            if pre:
                rel=err/label[prefix+"denom"]
            else:
                delta=label[q+"_delta"]
                predicted=_number(r[q+"_pred_delta"])
                tol=1e-12*max(delta,predicted,err)
                require(abs(predicted-delta)<=err+tol and err<=predicted+delta+tol,"pair_triangle")
                rel=err/delta if label[q+"_strong"] else metrics.NA
                result[q+"_win"]=label[q+"_strong"] and err<delta
                result[field+"abs"]=err
            result[field+"rel"]=rel
            _match(r,{field+"rel":rel},reason="pair_error")
        _match(r,{q+"_win":result[q+"_win"]},reason="pair_win")
    result["joint_win"]=result["u_win"] and result["N_win"]
    _match(r,{"joint_win":result["joint_win"]},reason="pair_win")
    return result


def _plan_results(pairs,rows,frozen):
    summary=metrics.score_summary(rows,pairs,frozen)
    statuses={pair_key(r):r["status"] for r in rows}
    incomplete=[p|dict(status=statuses.get(pair_key(p),"missing")) for p in pairs
                if statuses.get(pair_key(p))!="completed"]
    return dict(summary=summary,incomplete=incomplete,selection_allowed=False)


def failure_diagnostics(run):
    """Called only in the controller after a worker has failed. No selection."""
    out=[]
    for path in sorted(run.glob("prediction_failure_*.json")):
        evidence=_json(path)
        role=evidence["role"]
        require(role in ROLES and evidence["planned"]==ROLES[role],"partial_plan")
        pairs=_json(run/("data_"+role+".json"))["pairs"]
        frozen=list(_rows(run/"frozen_denominators.csv"))
        out.append(dict(evidence=path.name,**_plan_results(pairs,evidence["rows"],frozen)))
    return out

def _batches(run,c):
    ss=np.random.SeedSequence(20261213,spawn_key=(40,1,0,1))
    seed=int(ss.generate_state(1)[0])
    rng=np.random.Generator(np.random.PCG64(ss))
    init=rng.bit_generator.state
    stream=_json(run/"random_streams.json")
    _match(stream,dict(algorithm="PCG64",training_seed=seed,entropy=20261213,key=[40,1,0,1],
                       initial=init,initial_sha256=hashlib.sha256(encode(init)).hexdigest()))
    batches=[rng.permutation(36).reshape(12,3).tolist() for _ in range(100)]
    require(_json(run/"batches.json")==dict(seed=seed,batches=batches) and c["seed"]==seed,"batch_seed")
    start=_json(run/"initialization.json")
    require(start["B0"]==start["B1"]==c["development"]["common"] and
            start["B0"]["seed"]==seed and start["B0"]["batches"]==_hash(run/"batches.json"),
            "common_initialization")
    for k in ("model","optimizer","rng"):
        require(re.fullmatch("[0-9A-F]{64}",start["B0"][k]),"initial_digest")
    micro_from=1201
    if (run/"microbatch.json").is_file():
        info=_json(run/"microbatch.json")
        micro_from=info["from_step"]
        require(1<=micro_from<=1200 and info["arms"]==list(ARMS) and info["accumulate"]==3
                and info["factor"]==1/3 and info["microbatch"]==1 and (run/"oom.log").is_file(),
                "microbatch_recovery")
    require(c["development"]["retries"]==int(micro_from<=1200),"microbatch_retries")
    history={}
    for epoch,blocks in enumerate(batches,1):
        updates=list(_rows(run/"epochs"/"updates"/f"{epoch:03d}.csv"))
        require(len(updates)==12,"epoch_updates")
        for j,(r,batch) in enumerate(zip(updates,blocks,strict=True)):
            step=12*(epoch-1)+j+1
            require(int(r["step"])==step and json.loads(r["pairs"])==batch and
                    int(r["microbatch"])==(1 if step>=micro_from else 3),"batch_order")
        for arm in ARMS:
            history[arm,epoch]=dict(step=12*epoch,microbatch=int(updates[-1]["microbatch"]),
                                    loss=float(np.mean([_number(r[arm]) for r in updates])))
    return history


def _snapshots(rows):
    return _indexed(rows,("arm","stage","role"),
            ((a,k,r) for a in ARMS for k in STAGES for r in ROLES),"snapshot")


def _group(raw,plan,ref):
    keys=set()
    rows=[]
    for r in raw:
        key=pair_key(r)
        require(key not in keys,"pair_duplicate")
        keys.add(key)
        rows.append(_row(r,ref))
    require(keys=={pair_key(p) for p in plan},"pair_coverage")
    result=metrics.score_summary(rows,plan)
    metrics.selectable(result)
    return result


def _tables(run,plans,ref,selection):
    """Bounded memory: retain one scoring batch at a time, compare both table levels."""
    from itertools import groupby
    expected={(a,e,r,"curve") for a in ARMS for e in range(1,101) for r in ("T","V")}
    expected.update((a,selection[a][k],r,k) for a in ARMS for r in ("B","R") for k in STAGES)
    result={}
    count=0
    key=lambda r:(r["arm"],int(r["epoch"]),r["role"],r["stage"])
    for idx,items in groupby(_rows(run/"per_pair_metrics.csv"),key):
        require(idx in expected and idx not in result,"pair_epoch")
        arm,epoch,role,stage=idx
        batch=list(items)
        require(all(int(r["step"])==12*epoch for r in batch),"pair_step")
        result[idx]=_group(batch,plans[role],ref)
        count+=len(batch)
        if stage=="curve":
            detail=run/"epochs"/role/arm/f"{epoch:03d}.csv"
            require(batch==list(_rows(detail)),"pair_epoch_file")
    require(result.keys()==expected and count==11124,"pair_coverage")
    return result,count


def verify(run,c):
    plans,ref=_plans(run)
    history=_batches(run,c)
    selection=_json(run/"selection.json")
    require(set(selection)==set(ARMS) and _hash(run/"selection.json")==c["development"]["selection_sha256"],
            "selection_binding")
    snapshots=_snapshots(_rows(run/"snapshot_scores.csv"))
    curves=_indexed(_rows(run/"dev_curves.csv"),("arm","epoch"),
                    ((a,str(i)) for a in ARMS for i in range(1,101)),"curve")
    groups,n=_tables(run,plans,ref,selection)
    final=_json(run/"final_state.json")
    bests={}
    recorded=_indexed(c["score"]["best_scores"],("arm","role"),
                      ((a,r) for a in ARMS for r in ROLES),"score_summary")
    peak=0.
    for arm in ARMS:
        meta=selection[arm]
        scores={}
        retained={}
        for epoch in range(1,101):
            e=str(epoch)
            curve=curves[arm,e]
            _match(curve,history[arm,epoch],reason="training")
            model=curve["model_sha256"]
            require(re.fullmatch("[0-9A-F]{64}",model),"model_sha256")
            for role in ("T","V"):
                summary=groups[arm,epoch,role,"curve"]
                path=run/"epochs"/role/arm/f"{epoch:03d}.json"
                raw=_json(path)
                _match(raw,summary|dict(epoch=epoch,arm=arm,sha256=model),reason="epoch_summary")
                _match(curve,{k:v for k,v in raw.items() if k not in ("arm","epoch","sha256")},
                       role+"_",reason="curve_summary")
                peak=max(peak,abs(_number(curve[role+"_total_rel_L2"])-summary["total_rel_L2"]))
                if role=="T":
                    _match(raw,history[arm,epoch],reason="training")
                else:
                    val=metrics.selectable(summary)
                    require(val==_number(curve["val_total_rel_L2"]),"selection_metric")
                    keep=epoch in (2,100) or not scores or val<min(scores.values())
                    require(raw["retained"] is keep,"retention_rule")
                    if keep:
                        retained[e]=model
                        require(meta["sha256"][e]==_hash(run/"weights"/arm/f"epoch{epoch:03d}.pt"),
                                "checkpoint_sha256")
                    scores[epoch]=val
        best=metrics.choose(scores)
        require(meta["model_sha256"]==retained and set(meta["sha256"])==set(retained)
                and final[arm]["model"]==retained["100"],"retained_snapshots")
        _match(meta,dict(best=best,last=100,second=2,epochs=100,updates=1200,n_val=18,parents=6,
                         best_val=scores[best],second_val=scores[2],last_val=scores[100]),reason="selection")
        bests[arm]=dict(epoch=best,val=scores[best])
        for k in STAGES:
            e=meta[k]
            for role in ROLES:
                summary=groups[arm,e,role,"curve" if role in ("T","V") else k]
                snap=snapshots[arm,k,role]
                _match(snap,summary|dict(epoch=e,model_sha256=retained[str(e)]),reason="snapshot")
                peak=max(peak,abs(_number(snap["total_rel_L2"])-summary["total_rel_L2"]))
                if k=="best":
                    fields=("completed","total_rel_L2","u_strong","u_wins","N_strong","N_wins",
                            "joint_strong","joint_wins","joint_macro")
                    _match(recorded[arm,role],dict(epoch=e)|{k:summary[k] for k in fields},reason="best_scores")
    updates={history[arm,100]["step"] for arm in ARMS}
    require(updates=={1200} and c["development"]["updates_per_arm"]==1200 and
            c["development"]["updates"]==2400,"updates_per_arm")
    require(c["score"]["best"]==bests and c["score"]["diagnostic_pairs"]==324,"score_best")
    return dict(pairs=n,core=len(ref),denominator_rows=109,groups=len(groups),curves=len(curves),
                snapshots=len(snapshots),best=bests,updates_per_arm=history["B0",100]["step"],
                max_total_diff=peak,missing=0,failed=0,
                basis="sealed C06 targets and recorded error numerators, no multi-graph vector replay")

def controls(run,c):
    """In-memory changes only. Each reason must be raised by the production validator."""
    plans,ref=_plans(run)
    epoch=c["score"]["best"]["B1"]["epoch"]
    raw=list(_rows(run/"epochs"/"V"/"B1"/f"{epoch:03d}.csv"))
    plan=_json(run/"data_V.json")["pairs"]
    denom=list(_rows(run/"frozen_denominators.csv"))
    ref_group=_group(raw,plans["V"],ref)
    check={}
    def reject(name,fn,reason):
        try:
            fn()
        except ValueError as exc:
            require(str(exc)==reason,"unexpected_reason:"+name+":"+str(exc))
            check[name]=str(exc)
        else:
            raise ValueError("escaped:"+name)
    strong=[r for r in raw if r["dual"]=="True"]
    target=next((r for r in strong if r["u_win"]=="False"),strong[0])
    flipped=str(target["joint_win"]!="True")
    changed="0" if float(target["u_delta_rel"])!=0 else "1"
    reject("pair_duplicate",lambda:_group([raw[0],raw[0],*raw[2:]],plans["V"],ref),"pair_duplicate")
    reject("pair_healthy_swap",lambda:_row(target|dict(healthy="s00_H"),ref),"pair_identity")
    reject("pair_false_win",lambda:_row(target|dict(u_delta_rel=changed,joint_win=flipped),ref),
           "pair_error:u_delta_rel")
    reject("pair_joint_flip",lambda:_row(target|dict(joint_win=flipped),ref),"pair_win:joint_win")
    reject("pair_strength_flip",lambda:_row(target|dict(u_strong="False"),ref),"pair_label:u_strong")
    reject("snapshot_empty",lambda:_snapshots([]),"snapshot_coverage")
    reject("pair_nonfinite",lambda:_row(target|dict(u_delta_abs="nan"),ref),"pair_nonfinite_or_negative")
    rows=[_row(r,ref) for r in raw]
    omit=next((x for x in rows if x["joint_win"]),next(x for x in rows if x["dual"]))
    partial=[x for x in rows if x!=omit]
    cases=(("V_drop_dual",partial,17,1,0),
           ("V_failed_dual",partial+[omit|dict(status="failed")],17,0,1),
           ("V_all_missing",[],0,18,0))
    for name,points,n,lost,failed in cases:
        d=_plan_results(plan,points,denom)
        stats=d["summary"]
        _match(stats,dict(planned=18,completed=n,missing=lost,failed=failed,u_strong=7,
                          N_strong=12,joint_strong=7,
                          joint_wins=ref_group["joint_wins"]-int(omit["joint_win"]) if n else 0,
                          total_rel_L2=metrics.NA),reason="partial")
        require(len(d["incomplete"])==lost+failed and not d["selection_allowed"],"partial_coverage")
        if not n:
            require(stats["u_delta_rel_strong_macro"]==stats["N_delta_abs_all_macro"]==metrics.NA
                    and stats["joint_macro"]==0.,"missing_means")
        reject(name,lambda:metrics.selectable(stats),"incomplete_selection")
    return check
