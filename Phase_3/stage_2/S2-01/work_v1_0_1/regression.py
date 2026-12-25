"""Executor regression. python -I -B regression.py smoke|submit|compare"""
import os, sys, platform, io, csv, json, time, hashlib, itertools, datetime, traceback, subprocess
from pathlib import Path
from collections import Counter
from types import ModuleType
for var in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","BLIS_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var]="1"
assert __debug__ and sys.dont_write_bytecode and sys.flags.isolated and len(sys.argv)==2
import numpy as np,scipy,psutil,threadpoolctl
from scipy.sparse.linalg import splu
phase=sys.argv[1]
assert phase in ("smoke","submit","compare")
W=Path(__file__).resolve().parent
base=W.parent/"work"
root=W.parents[3]
S1=W.parents[2]/"stage_1"
sys.path.insert(0,str(W))
t0=time.perf_counter()
now=lambda:datetime.datetime.now().astimezone().isoformat()
key=lambda p:p.relative_to(root).as_posix()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
peak=lambda:psutil.Process().memory_info().peak_wset/(2**20)
summary=W/(phase+"_receipt.json")
if summary.exists():
    receipt=json.loads(summary.read_bytes())
    for name,digest in {**receipt["inputs"],**receipt["outputs"]}.items():
        assert sha(root/name)==digest,name
    print(phase,"verified, skipped")
    sys.exit(0)
code={W/p for p in ("plan.md","threshold.py","reuse.py","worker.py","rules.json","regression.py","smoke.py")}
# Whitelist exact graph slots and immutable sources for each stage.
graphs=([35,44,53] if phase=="smoke" else list(range(25,55)))
regs={S1/f"T03-A/registry/{g}.npz" for g in graphs}
obsfiles={S1/f"T04-A/cache/{g}.npz" for g in graphs}
allowed=code|{base/k for k in ("manifest.csv","sources.csv","cuts.csv")}
if phase!="compare":
    allowed|=regs|{base/"sources.py"}
if phase=="submit":
    allowed|=obsfiles|{base/"adapter.py",W/"smoke_receipt.json",W/"smoke_results.json"}
if phase=="compare":
    allowed|={W/"submit_receipt.json",W/"submission.json",W/"submitted.csv",W/"worker.json",base/"null_check.csv"}
    allowed|={base/f"verification/g{g}_{n}_{p}.npz" for g,n,p in itertools.product(graphs,("main","fixed"),("raw","proj"))}
allowed|={base/f"calibration/g{g}_{n}_{p}.npz" for g,n,p in itertools.product(graphs,("main","fixed"),("raw","proj"))}
inputs={}
outputs=set()
reads=Counter()
denied=[]
def guard(event,args):
    if event!="open" or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(root):return
    wr=bool(args[2]&(os.O_WRONLY|os.O_CREAT|os.O_RDWR|os.O_TRUNC|os.O_APPEND))
    permitted=(p.parent==W and p not in code) if wr else (p in allowed or p in outputs)
    if not permitted:
        denied.append(key(p))
        raise PermissionError(p)
    if not wr:reads[key(p)]+=1
    elif p!=summary:outputs.add(p)
sys.addaudithook(guard)
def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:yield from csv.DictReader(f)
def write_json(p,obj):
    with p.open("x",encoding="utf-8") as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def table(p,data,fields):
    with p.open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
        w.writeheader()
        w.writerows(data)
def digest(paths):return {key(p):sha(p) for p in sorted(paths)}
def pin(p):
    assert p.resolve()==p
    h=sha(p)
    if p.is_relative_to(base) and p.name!="manifest.csv":assert h==archive[p.relative_to(base).as_posix()],p
    if p.is_relative_to(S1):assert h==history[key(p)],p
    inputs[key(p)]=h
    return p
def prior(name):
    d=json.loads(pin(W/(name+"_receipt.json")).read_bytes())
    assert d["ok"] and d["code"]==digest(code)
    for k,v in d["outputs"].items():assert sha(pin(root/k))==v
    return d["seconds"]+d["prior_s"]
def source_module(name, path):
    part=ModuleType(name)
    part.__file__=str(path)
    sys.modules[name]=part
    exec(compile(path.read_bytes(),str(path),"exec"),vars(part))
    return part
def module(name):
    return source_module("original_"+name,pin(base/(name+".py")))
def registry(g):return sources.read_registry(pin(S1/f"T03-A/registry/{g}.npz"))
def evidence(p):
    with np.load(pin(p),allow_pickle=False) as f:return {k:f[k] for k in f.files}
def budget():
    assert time.perf_counter()-t0+info["prior_s"]<900 and peak()<2048
    assert sum(p.stat().st_size for p in W.iterdir() if p.is_file())<250*2**20
def submit():
    adapter=module("adapter")
    # The frozen adapter originally ran inside run.py's module namespace.
    adapter.np,adapter.io,adapter.json=np,io,json
    adapter.OBS=S1/"T04-A"
    adapter.historical=lambda d,n:pin(d/n)
    fields="g row noise projection scenario line applicable alarm refusal candidates score first estimate interval p_mc failure pre group_n improved over_budget pre_over_budget alarm_over_budget pre_groups".split()
    num=0
    nms=[]
    proc=subprocess.Popen([sys.executable,"-I","-B",str(W/"worker.py")],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                         creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    try:
        with (W/"submitted.csv").open("x",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
            writer.writeheader()
            for g in graphs:
                budget()
                x=registry(g)
                keys,observed,checks=adapter.package(g,x)
                for n,p in itertools.product(cfg["noise"],cfg["projection"]):
                    row=index[g,n,p,"mc"]
                    spec=sources.spec(x,row["family"],n)
                    model,cuts=reuse.load_calibration(spec,n,p)
                    # Only the nominal score distribution and anonymous readings cross the pipe.
                    cal=evidence(base/row["evidence"])
                    prep=adapter.configure(proc,spec,n,p,cal)
                    assert prep["model_id"]==model["model_id"]==row["model_id"]
                    assert all(prep[k]==cuts[k]==float(index[g,n,p,k]["cut"]) for k in cfg["lines"])
                    for s in adapter.SCENARIOS:
                        for j,original in enumerate(keys):
                            data=np.ascontiguousarray(observed[n][s][j],dtype="<f8")
                            ans=adapter.exchange(proc,b"D"+data.tobytes())
                            for line in cfg["lines"]:
                                v,ms=ans[line]
                                r=adapter.result(g,original,n,p,s,line,v)
                                r.update(pre_over_budget=int(v["pre_over_budget"]),alarm_over_budget=int(v["alarm_over_budget"]),
                                         pre_groups=json.dumps(v["pre_groups"],separators=(",",":")))
                                writer.writerow(r)
                                nms.append(ms)
                                num+=1
                if g%10==4:print(g,num,flush=True)
        status=adapter.exchange(proc,b"E")
        assert proc.wait(timeout=30)==0 and status["version"]==api.VERSION and status["peak_MiB"]<2048
        status.update(imports=digest([W/"worker.py",W/"threshold.py"]),n=num,median_ms=float(np.median(nms)),
                      p95_ms=float(np.quantile(nms,.95)),order=["mc","union"])
        write_json(W/"worker.json",status)
    finally:
        if proc.poll() is None:proc.kill()
    assert num==57600
    write_json(W/"submission.json",dict(at=now(),n=num,code=digest(code),files=digest([W/"submitted.csv",W/"worker.json"])))
def compare():
    # No original decisions or scoring records are accessible before this point.
    stamp=json.loads(pin(W/"submission.json").read_bytes())
    assert stamp["code"]==digest(code) and stamp["n"]==57600
    assert stamp["files"]==digest([W/"submitted.csv",W/"worker.json"])
    allowed.update({base/"submitted.csv",base/"scored.csv"})
    old=pin(base/"submitted.csv")
    scored=pin(base/"scored.csv")
    seen=set()
    totals=Counter()
    changes=[]
    largest=0.
    width_max=0.
    for before,after,metric in itertools.zip_longest(rows(old),rows(W/"submitted.csv"),rows(scored)):
        keys=("g","row","noise","projection","scenario","line")
        case={k:after[k] for k in keys}
        ident=tuple(case.values())
        assert ident not in seen and all(metric[k]==v for k,v in case.items())
        seen.add(ident)
        for k,v in before.items():
            if k in ("pre","candidates"):
                assert sorted(v.split("|"))==sorted(after[k].split("|")), (case,k)
                totals[k+"_order_changes"]+=int(v!=after[k])
            elif k!="interval":
                assert after[k]==v,(case,k,v,after[k])
        raw=json.loads(after["pre_groups"])
        assert "|".join(itertools.chain.from_iterable(raw))==after["pre"]
        totals["nonfirst_tie_rows"]+=int(any(len(gr)>1 for gr in raw[1:]))
        assert after["pre_over_budget"]==after["over_budget"]==str(int(int(after["group_n"])>3))
        assert int(after["alarm_over_budget"])==int(after["failure"]=="TIE_OVERFLOW")
        assert int(metric["alarm"])==int(after["alarm"]) and int(metric["refusal"])==int(after["refusal"])
        totals["failed"]+=int(not int(after["applicable"]))
        totals["refusal"]+=int(after["refusal"])
        totals["alarm"]+=int(after["alarm"])
        totals["first_tie_rows"]+=int(int(after["group_n"])>1)
        a,b=json.loads(before["interval"]),json.loads(after["interval"])
        assert b==([min(.8,max(0.,t)) for t in a] if a else a)
        if not b:
            totals["empty" if b==[] else "missing"]+=1
            assert not int(metric["covered"])
        else:
            assert 0<=b[0]<=b[1]<=.8
            totals["valid_ci"]+=1
            hit=int(metric["unique_hit"])
            present=int(hit and b[0]-1e-14<=float(metric["d"])<=b[1]+1e-14)
            assert present==int(metric["covered"])
            totals["covered"]+=present
            if a!=b:
                gap=a[1]-b[1]
                assert a[0]==b[0] and b[1]==.8
                ulps=int(gap/np.spacing(.8))
                totals["excess_"+str(ulps)+"ulp"]+=1
                largest=max(largest,gap)
                width=b[1]-b[0]
                diff=abs(float(metric["width"])-width)
                width_max=max(width_max,diff)
                totals["width_changed"]+=int(diff!=0)
                changes.append(dict(**case,old_hi=a[1],new_hi=b[1],ulps=ulps,new_width=width,covered=present))
    assert len(seen)==57600
    table(W/"interval_changes.csv",changes,list(changes[0]))
    null={(int(v["g"]),v["noise"],v["projection"],v["line"]):v for v in rows(pin(base/"null_check.csv"))}
    assert set(null)==set(index) and len(null)==240
    checks=[]
    for g,n,p in itertools.product(graphs,cfg["noise"],cfg["projection"]):
        budget()
        r=index[g,n,p,"mc"]
        v=null[g,n,p,"mc"]
        cal=evidence(base/r["evidence"])
        sim=evidence(base/v["evidence"])
        assert len(sim["score"])==10000 and len(cal["score"])==9999
        ref=np.sort(cal["score"])
        cuts=dict(ref=ref,mc=float(ref[9499]),union=float(api.ndtri(1-.05/int(r["m"]))**2))
        for line in ("mc","union"):
            a=index[g,n,p,line]
            z=null[g,n,p,line]
            assert float(a["cut"])==cuts[line]==float(z["cut"])
            for src,batch in ((a,cal),(z,sim)):
                alarms,refusals,_=api.decide(batch,cuts,line)
                assert np.array_equal(alarms,batch[line+"_alarm"]) and int(alarms.sum())==int(src["alarms"])
                assert np.array_equal(refusals,batch[line+"_refusal"]) and int(refusals.sum())==int(src["refusals"])
            checks.append(dict(g=g,noise=n,projection=p,line=line,cut=cuts[line],cal_alarms=a["alarms"],
                               verify_alarms=z["alarms"],decision_mismatches=0))
    table(W/"threshold_checks.csv",checks,list(checks[0]))
    stats=dict(rows=len(seen),fixed_lines=len(checks),interval_changes=len(changes),
               max_endpoint_change=largest,max_width_change=width_max,changed_score=0,changed_p=0,
               changed_alarm=0,changed_refusal=0,changed_pre_set=0,changed_candidates_set=0,
               changed_first=0,changed_point=0,changed_coverage=0,**totals)
    print(stats)
    write_json(W/"comparison.json",stats)

info=dict(phase=phase,at=now(),prior_s=0,cpu=platform.processor(),python=sys.version,numpy=np.__version__,
          scipy=scipy.__version__,threadpoolctl=threadpoolctl.__version__,psutil=psutil.__version__)
try:
    api=source_module("threshold",W/"threshold.py")
    reuse=source_module("reuse",W/"reuse.py")
    smoke=source_module("smoke",W/"smoke.py")
    info["before"]=smoke.pools()
    info["code"]=digest(code)
    cfg=json.loads((W/"rules.json").read_bytes())
    assert cfg["version"]==api.VERSION and cfg["baseline_version"]==reuse.ARCHIVE_VERSION
    assert sha(pin(base/"manifest.csv"))==cfg["baseline_manifest_sha256"]
    archive={r["path"]:r["sha256"] for r in rows(base/"manifest.csv")}
    history={r["path"]:r["sha256"] for r in rows(pin(base/"sources.csv"))}
    assert sha(pin(base/"cuts.csv"))==reuse.ARCHIVE_SHA==cfg["baseline_index_sha256"]
    index={(int(v["g"]),v["noise"],v["projection"],v["line"]):v for v in rows(base/"cuts.csv")}
    assert len(index)==240
    for p in code:pin(p)
    if phase!="compare":
        sources=module("sources")
        for g,n,p in itertools.product(graphs,cfg["noise"],cfg["projection"]):
            pin(base/index[g,n,p,"mc"]["evidence"])
    if phase=="smoke":
        result=smoke.run(sources,registry)
        write_json(W/"smoke_results.json",result)
        print("synthetic:",result["boundaries"]["exhaustive_rows"],"nominal:",len(result["nominal"]))
    elif phase=="submit":
        info["prior_s"]=prior("smoke")
        submit()
    else:
        info["prior_s"]=prior("submit")
        compare()
    assert not denied and all(sha(root/k)==v for k,v in inputs.items())
    assert all(k in inputs or root/k in outputs for k in reads)
    info["after"]=smoke.pools()
    assert {(v["internal_api"],v["num_threads"]) for v in info["before"]}=={(v["internal_api"],v["num_threads"]) for v in info["after"]}
    budget()
    info.update(ok=True,unchanged=True)
except BaseException:
    info.update(ok=False,error=traceback.format_exc())
    raise
finally:
    info.update(seconds=time.perf_counter()-t0,ended=now(),peak_MiB=peak(),inputs=inputs,outputs=digest(outputs),
                project_read_counts=dict(reads),denied=denied)
    write_json(summary if info["ok"] else W/(phase+"_failed_"+str(time.time_ns())+".json"),info)
    print(phase,round(info["seconds"],3),"s",round(peak(),2),"MiB")
