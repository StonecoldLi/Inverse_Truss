"""Table 3-1: four locked development graphs, 24 independent cold starts, no test data."""
from pathlib import Path
import sys, re, hashlib, traceback
from time import perf_counter
from unittest.mock import patch
HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "02"
sys.path[:0] = [str(BASE), str(BASE/"learning")]
import mapdl02 as engine
from batch02 import need, read, save, sha, table, csvrows, np, B, combos
from reader import Library, guard
from Phase_2.src.p2_apdl import apdl, records, runner
guard()
JOBS = HERE/"jobs"
TAGS = [f"dev_F1_S{i}_01" for i in range(2,6)]
KEYS = {1:{"C06":"H__direct_combo__C06"},
        30:{f"C{i:02d}":f"H__reconstructed_combo__C{i:02d}" for i in range(1,31)}}
def roster():
    return [dict(tag=t,scale=t.split("_")[2],n=n,rep=rep,mode="H",slot="d02",
                 run=f"s{t.split('_')[2][-1]}n{n:02d}r{rep}")
            for rep in (1,2,3) for t in TAGS for n in (1,30)]

def model(x,n):
    m=dict(node_ids=x["node_ids"].tolist(),member_ids=x["member_ids"].tolist(),
           xyz=x["xyz_m"],edges=x["connectivity"],E=x["H__E"],A=x["H__A"],
           rho=x["density_kg_m3"],fixed=x["fixed"],free=x["free"],mode="H")
    need((x["nu"]==.3).all() and ((x["ball_mass_kg"]+x["other_mass_kg"])==7).all(),"properties")
    F={k:x[slot+"_F"].ravel() for k,slot in KEYS[n].items()}
    need(all(np.isfinite(f).all() for f in F.values()),"nonfinite forces")
    return m,F

def deck(m,F):
    # Full SI vectors, one model per process, ANTYPE,STATIC,NEW for every RHS.
    # Original adapter is shared except for the pilot-only nine-load roster.
    spec=dict(job="d02",state="H",n_modes=0,units="m,N,kg,s,Hz,Pa",active=["b"],basis=False,
              components=[],static=[],static_files=[a+"b.txt" for a in apdl.ACTIVE],
              axial_fp64="POST1 current E, A, endpoints, coordinates and displacements",
              native_N="LINK180 ETABLE SMISC,1 in the result file")
    lines=["FINISH","/CLEAR,NOSTART"]+apdl._model(m,"b")
    for i,(case,vector) in enumerate(F.items(),1):
        tag=f"{i:02d}"
        identity=f"d02 H {tag} {case}"
        lines+=apdl._static(m,tag,[vector],False,identity)
        spec["static_files"] += [prefix+tag+".txt" for prefix in apdl.FIELDS]
        spec["static"].append(dict(case=case,tag=tag,identity=identity))
    lines+=["/GOPR","/EXIT,NOSAV",""]
    need(all(l.isascii() and len(l)<128 for l in lines),"deck lines")
    data="\n".join(lines).encode("ascii")
    spec["deck_sha256"]=hashlib.sha256(data).hexdigest().upper()
    return data,spec

def inputs(dev,j):
    t0=perf_counter()
    x=dev.inputs(j["tag"])
    t1=perf_counter()
    m,F=model(x,j["n"])
    t2=perf_counter()
    payload=deck(m,F)
    t3=perf_counter()
    return m,F,payload,dict(read_s=t1-t0,convert_s=t2-t1,deck_s=t3-t2)

def log_cost(path):
    text=path.read_text(encoding="ascii",errors="replace")
    fields={"license_s":"Elapsed time spent obtaining a license",
        "prep7_s":"Elapsed time spent pre-processing model (/PREP7)",
        "solution_pre_s":"Elapsed time spent solution - preprocessing",
        "compute_s":"Elapsed time spent computing solution",
        "solution_post_s":"Elapsed time spent solution - postprocessing",
        "post1_s":"Elapsed time spent post-processing model (/POST1)",
        "solver_used_MB":"Maximum total memory used",
        "written_GB":"Total amount of I/O written to disk",
        "read_GB":"Total amount of I/O read from disk"}
    values={}
    for k,label in fields.items():
        v,=re.findall(re.escape(label)+r"\s*:\s*([\d.]+)",text)
        values[k]=float(v)
    return values

def compare(j,m,F,out,dev):
    y=dev.targets(j["tag"])
    channels=[]
    for case,slot in KEYS[j["n"]].items():
        u=np.zeros_like(F[case]);R=np.zeros_like(u)
        u[m["free"]]=y[slot+"_u"];R[m["fixed"]]=y[slot+"_R"]
        goal=dict(u=u,N=y[slot+"_N"],R=R)
        # Use the same cross-solver denominator as Batch1a.
        obs=out[case]
        trials=records.compare(m,goal,obs,"cross",case,1.e-6)
        trials+=records.compare(m,goal,dict(N=obs["native_N"]),"cross_native",case,1.e-6,channels=("N",))
        for row in trials:
            q=row["channel"]
            a=records.subset(m,goal[q],q)
            b=records.subset(m,obs["native_N" if row["check"]=="cross_native" else q],q)
            channels.append(dict(**j,python_slot=slot,**row,
                rel_FE=float(np.linalg.norm(a-b)/max(np.linalg.norm(a),records.FLOOR[q]))))
    return channels

def process(j,dev,allow):
    folder=JOBS/j["run"]
    m,F,payload,host=inputs(dev,j)
    fresh=not (folder/"launch.json").exists()
    def bind(model,loads,components,modes,job):
        need(model is m and loads is F and not components and modes==0 and job=="d02","payload mismatch")
        return payload
    with patch.object(engine,"CROSS",JOBS),patch.object(apdl,"_payload",bind):
        if fresh:
            need(allow and not folder.exists(),"jobs are exclusive: "+str(folder))
            st=perf_counter()
            launch=engine.run_job(folder,j,m,F,{},0)
            host["adapter_and_process_s"]=perf_counter()-st
            save(folder/"host.json",host)
        else:
            launch=read(folder/"launch.json")
            need(launch["job"]==j and launch.get("exit_code")==0,"incomplete job retained")
            host=read(folder/"host.json")
        need(launch["deck_sha256"]==payload[1]["deck_sha256"],"receipt deck")
        st=perf_counter()
        out,audit=apdl.read_job(folder,m,F,{},0,j["slot"])
        receipt=perf_counter()-st
    tfile=folder/"timing.json"
    if not tfile.exists():
        need(allow,"missing readback time")
        save(tfile,dict(receipt_s=receipt))
    host.update(read(tfile))
    auditfile=folder/"audit.json"
    if not auditfile.exists():
        need(allow,"missing evidence");save(auditfile,audit)
    else:need(read(auditfile)==engine.json.loads(engine.dumps(audit)),"audit drift")
    timing=log_cost(folder/"solve.out")
    need(timing["license_s"]==audit["license_wait_s"],"license wait")
    channels=compare(j,m,F,out,dev)
    cross=[r for r in channels if r["check"]=="cross"]
    status=all(r["passed"] for r in channels)
    main=dict(**j,status="pass" if status else "cross_failed",
        rods=len(m["edges"]),nodes=len(m["xyz"]),process_s=launch["seconds"],
        peak_tree_MiB=launch["peak_tree_MiB"],cpu_sample_s=launch["cpu_sample_s"],
        **host,**timing,transfer_s=0.,cached=False,
        total_s=sum(host.values()),adapter_ex_process_s=host["adapter_and_process_s"]-launch["seconds"],
        warnings=audit["warnings"],errors=audit["errors"],passed=sum(r["passed"] for r in cross),
        mean_E_FE=np.mean([r["rel_FE"] for r in cross]),max_rel=max(r["rel"] for r in cross),
        max_native_rel=max(r["rel"] for r in channels if r["check"]=="cross_native"),
        max_load_rel=max(r["rel"] for r in audit["actual_loads"]),
        deck_sha256=sha(folder/"input.dat"),log_sha256=sha(folder/"solve.out"))
    return main,channels

def preflight(dev):
    for t in TAGS:
        x=dev.inputs(t);y=dev.targets(t)
        basis=np.stack([x["H__basis__"+k+"_F"].ravel() for k in B])
        for n in (1,30):
            m,F=model(x,n)
            for k,c in combos().items():
                if k not in F:continue
                need(np.linalg.norm(c@basis-F[k])/np.linalg.norm(F[k])<1e-12,"force")
                need(all(KEYS[n][k]+"_"+q in y for q in "uNR"),"slot")
            payload=deck(m,F)
            print(t,n,len(m["edges"]),len(payload[0]),payload[1]["deck_sha256"][:12],flush=True)

def main(mode):
    dev=Library("dev")
    if mode=="preflight":return preflight(dev)
    allow=mode=="run"
    need(mode in ("verify","run"),"mode")
    planfile=HERE/"plan.json"
    if not planfile.exists():
        need(allow,"missing plan")
        save(planfile,dict(jobs=roster(),timestamp=engine.time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               executable=runner.initialize(),source={t:dict(inputs=dev.items[t]["inputs_sha"],labels=dev.items[t]["labels_sha"]) for t in TAGS},
               code_sha=sha(Path(__file__)),lock_sha=sha(HERE.parent/"lock.json")))
    plan=read(planfile)
    need(plan["jobs"]==roster(),"plan changed")
    need(plan["lock_sha"]==sha(HERE.parent/"lock.json"),"lock drift")
    if allow:need(plan["executable"]==runner.initialize(),"executable drift")
    data=[];allchannels=[];failed=[]
    for j in roster():
        try:
            record,channels=process(j,dev,allow)
            data.append(record);allchannels.extend(channels)
            print(j["run"],record["status"],round(record["process_s"],3),record["max_rel"],flush=True)
        except Exception:
            if not allow:raise
            detail=dict(job=j,traceback=traceback.format_exc())
            failed.append(detail)
            save(HERE/"failures"/(j["run"]+".json"),detail)
            print(j["run"],"FAIL",detail["traceback"][-350:],flush=True)
            if not (JOBS/j["run"]/"launch.json").exists():raise
        if allow and data:table(HERE/"jobs.csv",data)
    if allow and allchannels:table(HERE/"channels.csv",allchannels)
    summary=dict(planned=24,starts=sum((JOBS/j["run"]/"launch.json").exists() for j in roster()),
        readbacks=len(data),failed=len(failed)+sum(i["status"]!="pass" for i in data),
        steps=sum(i["n"] for i in data),process_s=sum(i["process_s"] for i in data),
        license_s=sum(i["license_s"] for i in data),total_s=sum(i["total_s"] for i in data),
        peak_tree_MiB=max((i["peak_tree_MiB"] for i in data),default=None))
    for kind in ("cross","cross_native"):
        v=[r for r in allchannels if r["check"]==kind]
        summary[kind]=dict(rows=len(v),passed=sum(r["passed"] for r in v),max_rel=max((r["rel"] for r in v),default=None))
    grouped=[]
    for t in TAGS:
        for n in (1,30):
            items=[r for r in data if r["n"]==n and r["tag"]==t]
            if not items:continue
            quantities=["read_s","convert_s","deck_s","process_s","license_s","prep7_s","solution_pre_s","compute_s","solution_post_s","post1_s","receipt_s","total_s","mean_E_FE"]
            grouped.append(dict(tag=t,scale=t.split("_")[2],n=n,reps=len(items),
                          **{k:float(np.mean([r[k] for r in items])) for k in quantities},
                          peak_tree_MiB=max(r["peak_tree_MiB"] for r in items),max_rel=max(r["max_rel"] for r in items)))
    if allow:
        if grouped:table(HERE/"means.csv",grouped)
        save(HERE/"summary.json",summary)
    else:
        need(read(HERE/"summary.json")==summary,"summary drift")
        for name,vals in (("channels.csv",allchannels),("jobs.csv",data),("means.csv",grouped)):
            expected=csvrows(HERE/name)
            need(len(expected)==len(vals) and all(all(str(v)==old[k] for k,v in row.items())
                for old,row in zip(expected,vals)),"table drift: "+name)
    print(summary,flush=True)
    need(not failed and len(data)==24 and summary["steps"]==372 and summary["cross"]["passed"]==1116
         and summary["cross_native"]["passed"]==372,"incomplete or over tolerance")

if __name__=="__main__":main(sys.argv[1] if len(sys.argv)>1 else "verify")
