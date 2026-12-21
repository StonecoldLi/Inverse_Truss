"""T01 execution. With no arguments produce a NEW result in this directory.
--out <empty-directory> makes an independent reproduction. Never replaces a run.
"""
from pathlib import Path
import os, sys, csv, json, time, datetime, platform, subprocess, random, traceback
from collections import defaultdict
from time import perf_counter as clock
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HIST = ROOT/"Phase_2"
LEGACY = HIST/"stage_2/05"
LEARN = HIST/"stage_2/02/learning"
OUT = HERE if len(sys.argv)==1 else Path(sys.argv[2]).resolve() if len(sys.argv)==3 and sys.argv[1]=="--out" else None
if OUT is None or OUT.is_relative_to(HIST) or (OUT!=HERE and OUT.exists() and any(OUT.iterdir())):
    raise SystemExit("use an empty new --out folder outside historical files")
if any((OUT/p).exists() for p in ("split.csv","nominal","visible","verification","labels","failures.csv","results.csv")):
    raise SystemExit("existing run: use verify.py or --out with a NEW directory")
T0=clock()
def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="milliseconds")
started=now()
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[k]="1"
sys.dont_write_bytecode=True
import numpy as np
import scipy, scipy.sparse.linalg
import psutil
import threadpoolctl
from probe import Probe, encode, sha, result, require, LOADS
import check_sections
for d in ("nominal","labels","visible/models","visible/observations","verification"):
    (OUT/d).mkdir(exist_ok=False,parents=True)
V=OUT/"verification"
cfg=json.loads((HERE/"config.json").read_bytes())
require((cfg["n"],cfg["role"],cfg["loads"],cfg["fraction"],cfg["threads"])==(25,"train",list(LOADS),.1,1),"fixed protocol")
allowed={LEARN/"train/n25.json",LEARN/"reader.py",LEGACY/"gate.py",LEGACY/"records05.py",LEGACY/"design.json"}
access=[]
def audit(event,args):
    if event not in ("open","os.scandir","os.listdir") or not args or not isinstance(args[0],(str,bytes,os.PathLike)):
        return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(ROOT) or p.is_relative_to(HERE) or p.is_relative_to(OUT):
        return
    mode=str(args[1]) if event=="open" else ""
    # pathlib emits both io.open('r') and the underlying read-only os.open(mode=None).
    flags=args[2] if event=="open" else 0
    ok=(p in allowed and event=="open" and mode in ("r","rb","None") and
        not flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
    access.append(dict(time=now(),event=event,path=p.relative_to(ROOT).as_posix(),mode=mode,allowed=ok))
    if not ok:
        raise PermissionError("outside approved source list: "+str(p))
sys.addaudithook(audit)
def load_source(path):
    # Read the allowlisted source directly. No legacy directory enumeration or caches.
    import types
    module=types.ModuleType(path.stem)
    module.__file__=str(path)
    sys.modules[path.stem]=module
    exec(compile(path.read_bytes(),str(path),"exec"),module.__dict__)
    return module
reader=load_source(LEARN/"reader.py")
reader.guard()
Library=reader.Library
load_source(LEGACY/"records05.py")
gate=load_source(LEGACY/"gate.py")
from adapter import (SLOTS,FN,STATES,BEAM,layout,getmask,nominal,joined,project,
                     register,renumber,check_label,check_layout)
from controls import tests, packet_errors, nominal_errors, review_cases

def csvout(path,rows,names=None):
    with path.open("x",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=names or list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def dump(path,obj):
    with path.open("x",encoding="utf-8") as fp:
        json.dump(obj,fp,indent=2,ensure_ascii=False,allow_nan=False)

def threads():
    libs=threadpoolctl.threadpool_info()
    require(libs and all(l["num_threads"]==1 for l in libs),"native thread count")
    return libs

def cpu():
    if sys.platform=="win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return winreg.QueryValueEx(k,"ProcessorNameString")[0]
    return platform.processor()

def stats(values):
    return dict(n=len(values),median_ms=float(np.median(values)),p95_ms=float(np.quantile(values,.95)))

counts=defaultdict(lambda:[0,0])
failures=[]
checklog=[]
response=[]
leaks=[]
labels=[]
models=[]
seats=[]
layouts=[]
layout_audit=[]
times=[]
prepared=[]
aliases=[]
sections=[]
catalog=[]
minimal=[]
pending=[]
current="startup"
def record(name,passed,*,key=None,detail=""):
    counts[name][1]+=1
    counts[name][0]+=int(bool(passed))
    if not passed:
        failures.append(dict(key=key or current,check=name,detail=detail or "comparison failed"))
def challenge(name,ok,packet="",vector="",detail=""):
    record(name,ok,detail=detail)
    checklog.append(dict(key=current,test=name,passed=int(ok),packet_sha256=packet,vector_sha256=vector,detail=detail))
def groups(lib):
    for k in ("tag","parent","geometry_id","project_id","rank"):
        require(len({v[k] for v in lib.items.values()})==25,"duplicate "+k)
    records=[]
    for tag,meta in lib.items.items():
        row={k:meta[k] for k in ("tag","parent","role","family","scale","rank","project_id","geometry_id","config","inputs_sha","labels_sha")}
        row.update(layout=cfg["layout"],loads="C06|W+X",version=cfg["version"],noise_seed="none",
                   derived_group=meta["parent"],purpose="interface_only")
        records.append(row)
    csvout(OUT/"split.csv",records)
    for tag in lib.tags:
        for file in ("main_x.npz","main_y.npz"):
            allowed.add(LEARN/"train"/tag/file)
    for tag in lib.tags:
        record("train_parent",True,key=tag)
    return now()

def verify_response(tag, a, meta, state, j, x, y, mask):
    item=meta["states"][state]
    mode=state[0]
    slot=state+"__"+SLOTS[j]
    load=LOADS[j]
    key=tag+"/"+slot
    spec=meta["slots"][slot]
    F=x[slot+"_F"]
    sig=sha(F.tobytes())
    valid=(spec["state_id"]==item["state_id"] and spec["case_type"]==SLOTS[j].split("__")[0]
           and spec["source"]=="direct" and spec["case"]==load and spec["alpha"]==1-j
           and spec["force_sha256"]==sig and F.shape==(a.n,3) and np.isfinite(F).all())
    d=item["d"]
    ids=item["members"]
    delta=F-x[FN[j]]
    nonzero=np.flatnonzero(np.any(delta!=0.,axis=1))
    nz=np.flatnonzero((np.abs(delta)>cfg["force_delta_atol_N"]).any(axis=1))
    force_exact=not len(nonzero)
    if mode=="G":
        idx=a.members[ids[0]]
        ends=a.x["connectivity"][idx]
        expected=d*a.mass0[idx]*9.81/2*(1-j)
        target=np.zeros_like(F)
        target[ends,2]=expected
        fd=float(np.max(np.abs(delta-target)))
        match=set(nz)==set(ends) and set(nonzero)==set(ends)
        force_ok=fd<=cfg["force_delta_atol_N"] and (match if j==0 else force_exact)
        record("G.C06.recovered" if j==0 else "G.W+X.zero",force_ok,key=key)
        leaks.append(dict(key=key,tag=tag,state=state,load=load,member=ids[0],d=d,
                     node_i=a.x["node_ids"][ends[0]],node_j=a.x["node_ids"][ends[1]],
                     delta_nodes="|".join(a.x["node_ids"][nonzero]),nz_count=len(nonzero),
                     match_both=int(match),expected_z_each_N=expected,delta_z_i_N=delta[ends[0],2],
                     delta_z_j_N=delta[ends[1],2],max_abs_error_N=fd,pass_control=int(force_ok)))
    else:
        force_ok=force_exact
        if mode=="M":
            record("M.fixed_force."+load,force_ok,key=key)
    t=clock()
    sol=gate.forward(a,mode,dict.fromkeys(ids,d),load,method="FE",seed=cfg["seeds"]["gate_FE"])
    fe_ms=1000*(clock()-t)
    measured=tuple(y[slot+"_"+q] for q in "uNR")
    e=[]; ok=True
    for val,pred,atol in zip(measured,sol.y,cfg["absolute_l2"]):
        require(val.shape==pred.shape and val.dtype==np.float64 and np.isfinite(val).all(),key+" shape")
        diff=float(np.linalg.norm(val-pred))
        e.append(diff)
        ok &= diff <= atol+cfg["relative_l2"]*np.linalg.norm(val)
    f_err=float(np.max(abs(F.ravel()-sol.F)))
    same=np.array_equal(mask.apply(a,measured),measured[0][mask.slots]*1000.)
    passed=bool(valid and force_ok and ok and f_err<=cfg["force_delta_atol_N"] and same)
    record(mode+"."+load+".response",passed,key=key,detail=str((valid,force_ok,e,f_err,same)))
    record("response.healthy" if mode=="H" else "response.damaged",passed,key=key)
    response.append(dict(key=key,tag=tag,state=state,mode=mode,member="|".join(ids),d=d,load=load,
        state_id=spec["state_id"],source=spec["source"],slot=slot,baseline="H__"+SLOTS[j],force_sha256=sig,
        slot_ok=int(valid),force_ok=int(force_ok),mask_ok=int(same),u_l2_m=e[0],N_l2_N=e[1],R_l2_N=e[2],
        F_max_N=f_err,residual=sol.residual,passed=int(passed),fe_ms=fe_ms))
    return sol,fe_ms

def run_parent(lib,tag,idx,tokens):
    global current
    current=tag
    t=clock()
    tstart=now()
    native=threads()
    meta=lib.items[tag]
    x=lib.inputs(tag)
    a,fields=nominal(tag,x)
    sensors=layout(a)
    mask=getmask(a,sensors)
    # The layout is fixed before reading targets and reused for every state and load.
    y=lib.targets(tag)
    require(set(meta["states"])==set(STATES) and len({s["state_id"] for s in meta["states"].values()})==7,"states")
    require(set(y)=={k+"_"+q for k in meta["slots"] for q in "uNR"},"response inventory")
    np.savez_compressed(OUT/"nominal"/(tag+".npz"),**fields)
    with np.load(OUT/"nominal"/(tag+".npz"),allow_pickle=False) as stored:
        require(set(stored.files)==set(gate.FIELDS) and all(
            x[k].dtype==stored[k].dtype and np.array_equal(x[k],stored[k]) for k in stored.files),"legacy readback")
    record("nominal.legacy23",True)
    for i,mid in enumerate(a.x["member_ids"]):
        u,v=a.x["node_ids"][a.x["connectivity"][i]]
        sections.append(dict(tag=tag,member_id=mid,node_i=u,node_j=v,**{k:x[k][i] for k in BEAM},
                             area_m2=x["area_m2"][i],role=x["member_role"][i]))
    bootstrap_ms=1000*(clock()-t)
    sigma=[]; rms=[]
    for j,s in enumerate(SLOTS):
        vec=y["H__"+s+"_u"][a.f%3==2]*1000.
        rms.append(float(np.sqrt(np.mean(vec**2))))
        sigma.append(max(cfg["sigma_min_mm"],cfg["noise_ratio"]*rms[-1]))
        for order,(node,slot) in enumerate(zip(sensors,mask.slots)):
            dof=3*a.nodes[node]+2
            require(a.f[slot]==dof and dof not in a.c,"wrong direction")
            layouts.append(dict(tag=tag,load=LOADS[j],point=order+1,node=node,axis="Z",unit="mm",
                                dof0=dof,free_row0=slot,free_z=len(vec),selected=len(sensors),
                                rms_all_mm=rms[j],sigma_mm=sigma[j],baseline_mm=y["H__"+s+"_u"][slot]*1000.))
    m,ref=register(a,sensors,sigma)
    p=Probe(m,ref)
    (OUT/"visible/models"/(ref+".json")).write_bytes(encode(m))
    require(len(sensors)==(np.count_nonzero(a.f%3==2)+9)//10,"quota")
    record("layout.registered",True)
    models.append(dict(tag=tag,parent=meta["parent"],nodes=a.n,members=a.m,free=len(a.f),fixed=len(a.c),
                  free_z=int((a.f%3==2).sum()),points=len(sensors),model_sha256=ref,gate_key=a.key,
                  sensor_ids="|".join(sensors),sigma_C06_mm=sigma[0],sigma_WX_mm=sigma[1]))
    rng=np.random.default_rng(cfg["seeds"]["renumber"]+idx)
    b,renamed,take,restore,pn,pm=renumber(a,x,sensors,rng)
    am,ar=register(b,renamed,sigma)
    alias=(am,ar,getmask(b,renamed),Probe(am,ar),take,restore)
    require(p.physical==alias[3].physical,"physical registration after renumbering")
    layout_audit.append(check_layout(a,b,pn,sensors,renamed,p.physical))
    aliases.append(dict(tag=tag,group=meta["parent"],seed=cfg["seeds"]["renumber"]+idx,
                        nodes_new_to_old=pn.tolist(),rods_new_to_old=pm.tolist(),
                        new_node_ids=b.x["node_ids"].tolist(),new_rod_ids=b.x["member_ids"].tolist()))
    nominal_errors(m,ref,a,x,meta,challenge)
    for i in "123":
        sm,sg=(meta["states"][q+i] for q in "MG")
        require(sm["members"]==sg["members"] and sm["d"]==sg["d"],"M/G mismatch "+i)
        rod=sm["members"][0]
        ii=a.members[rod]
        u,v=a.x["node_ids"][a.x["connectivity"][ii]]
        seats.append(dict(tag=tag,parent=meta["parent"],role=a.x["member_role"][ii],member=rod,
                          node_i=u,node_j=v,d=sm["d"],M="M"+i,G="G"+i))
        record("paired_position",True,key=tag+"/"+rod)
    require(len(set(s["member"] for s in seats[-3:]))==3,"duplicate position")
    rows=[]
    for order,state in enumerate(STATES):
        current=tag+"/"+state
        item=meta["states"][state]
        check_label(a,x,state,item)
        record("materials."+state[0],True)
        fet=0.
        for j in range(2):
            current=tag+"/"+state+"__"+SLOTS[j]
            sol,ms=verify_response(tag,a,meta,state,j,x,y,mask)
            fet+=ms
        current=tag+"/"+state
        t=clock()
        raw=joined(x,y,state,item,str(LEARN/"train"/tag/"main_y.npz"),order)
        obs=project(raw,m,ref,mask)
        build_ms=(clock()-t)*1000.
        for j,row in enumerate(obs["readings"]):
            for k,src in (("current",state),("baseline","H")):
                ys=tuple(y[src+"__"+SLOTS[j]+"_"+q] for q in "uNR")
                require(np.array_equal(row[k],mask.apply(a,ys)), k+" permitted readout")
        t=clock()
        scores,used=p.run(obs)
        probe_ms=(clock()-t)*1000.
        expect=result(scores,used)
        record("packet."+state[0],used==2*len(sensors))
        tok=tokens[order]
        rows.append((tok,obs,expect))
        pending.append((tok,encode(obs)))
        labels.append(dict(token=tok,tag=tag,parent=meta["parent"],state=state,state_id=item["state_id"],
                        healthy=int(state=="H"),members="|".join(item["members"]),d=item["d"],mechanism=state[0],
                        use={"H":"self_control","M":"task","G":"leakage_only"}[state[0]],truth="simulation"))
        catalog.append(dict(key=current,token=tok,model=ref,packet_sha256=sha(encode(obs)),
                         **expect))
        tests(raw,m,ref,mask,obs,p,(scores,used),alias,challenge,a)
        packet_errors(obs,p,challenge)
        if state=="M1":
            review_cases(a,x,m,ref,raw,obs,p,challenge)
        times.append(dict(key=current,stage="first" if order==0 else "reuse",
                          conversion_ms=build_ms,probe_ms=probe_ms,two_FE_ms=fet))
    if idx==0:
        minimal.append((m,ref,rows[1]))
    after=threads()
    prepared.append(dict(tag=tag,start=tstart,end=now(),read_nominal_layout_targets_export_ms=bootstrap_ms,
                  threads_before="|".join(str(l["num_threads"]) for l in native),
                  threads_after="|".join(str(l["num_threads"]) for l in after)))
    print(tag,"checked",len(response),"failures",len(failures),flush=True)

def publish():
    global current
    current="publish"
    csvout(OUT/"nominal/beam_sections.csv",sections)
    csvout(OUT/"nominal/index.csv",models)
    csvout(OUT/"labels/states.csv",labels)
    csvout(V/"positions.csv",seats)
    csvout(V/"layout.csv",layouts)
    csvout(V/"layout_audit.csv",layout_audit)
    csvout(V/"responses.csv",response)
    csvout(V/"force_controls.csv",leaks)
    byload=[]
    for load in LOADS:
        subset=[r for r in leaks if r["load"]==load]
        byload.append(dict(load=load,mechanism="G",positions=len(subset),
            any_nonzero=sum(r["nz_count"]>0 for r in subset),
            exactly_both_endpoints=sum(r["match_both"] for r in subset),
            control_pass=sum(r["pass_control"] for r in subset),
            max_abs_error_N=max(r["max_abs_error_N"] for r in subset)))
    csvout(V/"by_load.csv",byload)
    csvout(V/"packets.csv",catalog)
    csvout(V/"preparation.csv",prepared)
    csvout(V/"timing.csv",times)
    dump(V/"renumber.json",aliases)
    totals=check_sections.check(OUT)
    with (OUT/"nominal/beam_sections.csv").open(encoding="utf-8-sig",newline="") as f:
        for row,src in zip(csv.DictReader(f),sections):
            record("section.original_id",totals[row["tag"]]>0 and all(float(row[k])==src[k] for k in BEAM)
                   and row["member_id"]==src["member_id"] and row["tag"]==src["tag"],
                   key=row["tag"]+"/"+row["member_id"])
    require(sum(totals.values())==len(sections),"beam count")
    # Independent filename tokens, with no creation sequence derived from the state order.
    by_model=defaultdict(list)
    truth={r["token"]:r for r in catalog}
    expected={}
    for token,data in sorted(pending):
        path=OUT/"visible/observations"/(token+".json")
        path.write_bytes(data)
        obs=json.loads(path.read_bytes())
        require(sha(encode(obs))==truth[token]["packet_sha256"],"observation readback")
        by_model[obs["model"]].append((token,obs))
    lines=[]
    for h,pairs in sorted(by_model.items()):
        m=json.loads((OUT/"visible/models"/(h+".json")).read_bytes())
        require(sha(encode(m))==h and len(pairs)==7,"nominal binding")
        lines.append(encode(dict(registered=h,nominal=m,observations=[obs for token,obs in pairs])))
        expected[h]=[token for token,obs in pairs]
    m,h,(token,obs,ans)=minimal[0]
    (OUT/"minimal.json").write_bytes(encode(dict(registered=h,nominal=m,observations=[obs]))+b"\n")
    dump(V/"minimal_expected.json",dict(token=token,**ans))
    t=clock()
    proc=subprocess.run([sys.executable,"-I","-B",str(HERE/"probe.py"),"--thread-report"],cwd=OUT/"visible",
                      input=b"\n".join(lines)+b"\n",stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    worker_ms=(clock()-t)*1000.
    require(proc.returncode==0,proc.stderr.decode("utf8","replace"))
    worker=json.loads(proc.stderr)
    require(worker["pid"]!=os.getpid() and worker["batches"]==25 and worker["packets"]==175 and
            all(worker[k] and all(lib["num_threads"]==1 for lib in worker[k])
                for k in ("before","after")),"child thread report")
    env.update(pid=os.getpid(),worker_threads=worker)
    answers=[json.loads(line) for line in proc.stdout.splitlines()]
    require(len(answers)==len(lines),"worker lines")
    for h,batch in zip(sorted(expected),answers):
        require(len(batch)==7,"batch size")
        for tok,row in zip(expected[h],batch):
            target=truth[tok]
            current=target["key"]
            challenge("worker.visible_only",row=={k:target[k] for k in ans},
                      target["packet_sha256"],row["vector_sha256"])
    csvout(V/"controls.csv",checklog)
    current="coverage"
    for metric,n in {"response.damaged":300,"response.healthy":50,"paired_position":75,
        "packet.H":25,"packet.M":75,"packet.G":75,"G.C06.recovered":75,"G.W+X.zero":75,
        "worker.visible_only":175,"renumber.physical_rods":175}.items():
        require(counts[metric][1]==n,metric+" denominator")
    require(all(counts["reject.CE%02d"%j][1]==25 for j in range(1,17)),"CE coverage")
    require(len({r["key"] for r in response})==350 and len({r["token"] for r in labels})==175 and
            len({r["state_id"] for r in labels})==175 and len(by_model)==25,"key uniqueness")
    require(all(r["allowed"] for r in access) and
            len({r["path"] for r in access if r["path"].endswith(".npz")})==50,"source access")
    env.update(worker_access="python -I -B probe.py --thread-report, stdin only after imports, thread telemetry to stderr",
               first_prepare=stats([r["read_nominal_layout_targets_export_ms"] for r in prepared]),
               conversion_first=stats([r["conversion_ms"] for r in times if r["stage"]=="first"]),
               conversion_reuse=stats([r["conversion_ms"] for r in times if r["stage"]=="reuse"]),
               probe_in_process=stats([r["probe_ms"] for r in times]),worker_including_pipe_startup_ms=worker_ms,
               reference_FE=stats([r["fe_ms"] for r in response]),threads_after=threads(),
               FE_checks=len(response),training_steps=0,candidate_solves=0,GPU=False,
               archive_d_range=[min(r["d"] for r in seats),max(r["d"] for r in seats)])
    csvout(OUT/"results.csv",[dict(check=k,passed=v[0],denominator=v[1],failed=v[1]-v[0])
                                for k,v in sorted(counts.items())])

def main():
    global current
    env.update(started=started,python=sys.version,executable=sys.executable,
               packages={m.__name__:m.__version__ for m in (np,scipy,psutil,threadpoolctl)},
               os=platform.platform(),cpu=cpu(),logical_cpus=psutil.cpu_count(),threads_before=threads(),
               command=subprocess.list2cmdline([sys.executable,"-B"]+sys.argv),cwd=str(Path.cwd()),
               code={p:sha((HERE/p).read_bytes()) for p in ("build.py","adapter.py","controls.py",
                       "probe.py","check_sections.py","verify.py","config.json","plan.md")})
    require(sha((LEARN/"train/n25.json").read_bytes())==cfg["n25_sha256"],"cohort revision")
    lib=Library("train",n=25)
    env["split_written"]=groups(lib)
    env["source_code"]={p.relative_to(ROOT).as_posix():sha(p.read_bytes()) for p in
                        sorted(allowed) if p.suffix in (".json",".py")}
    rng=random.Random(cfg["seeds"]["transport"])
    for idx,tag in enumerate(lib.tags):
        run_parent(lib,tag,idx,["%032x"%rng.getrandbits(128) for _ in STATES])
    publish()

if __name__=="__main__":
    env={}
    try:
        with threadpoolctl.threadpool_limits(limits=1):
            main()
    except Exception as exc:
        failures.append(dict(key=current,check="execution",detail=repr(exc)))
        (V/"exception.txt").write_text(traceback.format_exc(),encoding="utf-8")
        raise
    finally:
        csvout(OUT/"failures.csv",failures,["key","check","detail"])
        if access:
            csvout(V/"access.csv",access)
        pm=psutil.Process().memory_info()
        env.update(end=now(),wall_s=clock()-T0,peak_working_set_bytes=getattr(pm,"peak_wset",pm.rss),
                   failed=len(failures))
        dump(V/"environment.json",env)
    if failures:
        raise SystemExit("see failures.csv")
    print("OK",len(counts),"checks",len(sections),"sections",len(response),"responses",len(checklog),"controls")

