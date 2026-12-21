"""T02-A static verification, Python 3.9+. See protocol.md.
--execute creates one new local MAPDL job, without reading Python results.
--compare checks the job against reference.npz and creates CSV evidence.
--audit reproduces all numeric CSVs in memory, never launching MAPDL.
"""
import os, sys, io, time, datetime, json, pathlib, hashlib, csv, re, platform
import ctypes, contextlib, subprocess
from pathlib import Path
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
sys.dont_write_bytecode = True
import numpy as np
from numpy.linalg import norm
import threadpoolctl, psutil

def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="milliseconds")

BEGIN = now()
T = time.perf_counter()
HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = HERE.parents[3]
JOB = HERE / "job"
TAG = "dev_C2_S1_01"
NOM = ROOT / "Phase_2/stage_2/05/nominal" / (TAG + ".npz")
SEL = BASE / "selection.csv"
REF = BASE / "verification/reference.npz"
MODEL_HASH = "bc169eccb0970527ca28501efda3fce62f2ef9a9a53a9e434afc1b78ad71d672"
EXE_HASH = "6f208342cf6f183767c292fae5e1e9c0254d0ee333e7517b139620b3d8b399ad"
CMD = sys.argv[1] if len(sys.argv)==2 else ""
if CMD not in ("--execute", "--compare", "--audit"):
    raise SystemExit("Use --execute, --compare or --audit.")
LOG = []
def need(status, msg):
    if not status:
        raise ValueError(msg)

def guard(event, args):
    if event != "open" or not args or not isinstance(args[0], (str,bytes,os.PathLike)):
        return
    p = Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(ROOT): return
    write = bool(args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
    ok = (p.is_relative_to(HERE) and (CMD!="--audit" or not write)) or (
            not write and (p in {NOM, SEL} or (p==REF and CMD!="--execute")))
    LOG.append(dict(time=now(), path=p.relative_to(ROOT).as_posix(), mode=str(args[1]),
                    write=int(write), allowed=int(ok)))
    if not ok: raise PermissionError(p)
sys.addaudithook(guard)
import deck
need(Path(deck.__file__).resolve()==HERE/"deck.py", "wrong APDL template")
def sha(data):
    return hashlib.sha256(data).hexdigest()

def digest(p):
    return sha(p.read_bytes())

def dump(p,data):
    with p.open("x",encoding="utf-8") as fp:
        json.dump(data,fp,indent=2,ensure_ascii=False,allow_nan=False,default=lambda v:v.item())

def emit(name, rows, fields=None):
    fp=io.StringIO(newline="")
    w=csv.DictWriter(fp,fieldnames=fields if fields else rows[0].keys())
    w.writeheader()
    w.writerows(rows)
    data=fp.getvalue().encode("utf-8-sig")
    p=HERE/name
    if CMD=="--audit":
        need(data==p.read_bytes(),"replay mismatch "+name)
    else:
        with p.open("xb") as f: f.write(data)

def pools():
    np.eye(4)@np.eye(4)
    v=threadpoolctl.threadpool_info()
    need(v and all(q["num_threads"]==1 for q in v),"single-thread BLAS/OpenMP")
    return v

def design():
    b=NOM.read_bytes()
    need(sha(b)==MODEL_HASH, "unregistered development model")
    with np.load(io.BytesIO(b),allow_pickle=False) as f:
        x={key:f[key] for key in ("tag","units","node_ids","member_ids","member_role","xyz_m",
              "connectivity","area_m2","length_m","E_Pa","fixed","free","density_kg_m3",
              "ball_mass_kg","other_mass_kg","H__direct_combo__C06_F","H__basis__W+X_F")}
    need(str(x["tag"])==TAG and str(x["units"])=="m,N,kg,Pa","tag or units")
    need(x["xyz_m"].shape==(98,3) and len(x["member_ids"])==336,"development model size")
    need(np.all(x["ball_mass_kg"]+x["other_mass_kg"]==7.),"joint mass")
    need(np.array_equal(np.sort(np.r_[x["fixed"],x["free"]]),np.arange(294)),"constraints")
    need(np.sum(x["free"]%3==2)==72,"vertical dofs")
    ids=x["member_ids"].astype(str).tolist()
    selected=list(csv.DictReader(io.StringIO(SEL.read_text(encoding="utf-8-sig"))))
    need(len(selected)==len({v["member"] for v in selected})==9,"selection")
    ans=[v for v in selected if v["ansys"]=="1"]
    need(len(ans)==3 and {v["role"] for v in ans}=={"upper_chord","lower_chord","web"},
         "expected one MAPDL member per family")
    need(all(x["member_role"][ids.index(v["member"])]==v["role"] for v in selected),"member role")
    load={"C06":x["H__direct_combo__C06_F"].ravel(),"W+X":x["H__basis__W+X_F"].ravel()}
    lines=[]; actions=[]
    cases=[({"member":"","role":"","kind":""},0.)]+[(r,d) for r in ans for d in (.10,.25)]
    for k,(r,d) in enumerate(cases):
        name=r["member"]
        E=x["E_Pa"].copy()
        if name: E[ids.index(name)]*=1.-d
        mode="M" if name else "H"
        m=dict(xyz=x["xyz_m"],edges=x["connectivity"],node_ids=x["node_ids"],
               member_ids=x["member_ids"],mode=mode,member=name,E=E,A=x["area_m2"],
               rho=x["density_kg_m3"],fixed=x["fixed"],free=x["free"])
        stage=f"{k:02d}"
        lines+=["FINISH","/CLEAR,NOSTART"]+deck._model(m,stage)
        for label,F in load.items():
            step=f"{len(actions)+1:02d}"
            ident="T02A_"+step+"_"+mode+(name or "0")+"_"+str(round(100*d))+"_"+label.replace("+","P")
            lines+=deck._static(m,step,[F],False,ident)
            info=dict(step=step,stage=stage,tag=TAG,mode=mode,member=name,role=r["role"],
                      kind=r["kind"],d=d,load=label,identity=ident)
            actions.append((info,m,F))
    lines+=["/EXIT,NOSAVE",""]
    need(len(actions)==14 and all(len(line)<128 and line.isascii() for line in lines),"deck")
    return x,selected,actions,"\n".join(lines).encode("ascii")

@contextlib.contextmanager
def drive():
    # MAPDL 2021 R2 requires a short ASCII working path on this machine.
    need(JOB.resolve()==HERE/"job" and JOB.is_dir(),"job folder")
    system=Path(os.environ["SystemRoot"])/"System32"
    kernel=ctypes.windll.kernel32
    def query(letter):
        buf=ctypes.create_unicode_buffer(32768)
        return buf.value if kernel.QueryDosDeviceW(letter,buf,len(buf)) else ""
    letter=next(chr(v)+":" for v in range(90,69,-1) if not query(chr(v)+":"))
    def subst(arg):
        subprocess.run([str(system/"subst.exe"),letter,arg],check=True,capture_output=True,
                       creationflags=subprocess.CREATE_NO_WINDOW)
    subst(str(HERE))
    target=query(letter)
    try:
        cwd=Path(letter+"/job")
        need(target and cwd.samefile(JOB),"MAPDL short path")
        yield cwd,target
    finally:
        need(query(letter)==target and cwd.samefile(JOB),"unexpected mapping change")
        subst("/D")
        need(not query(letter),"drive still mapped")

def bind():
    return {p.relative_to(ROOT).as_posix():digest(p)
            for p in (NOM,SEL,HERE/"protocol.md",HERE/"deck.py")}

def run(data,actions):
    exe=Path(os.environ["ANSYS212_DIR"])/"bin/winx64/ansys212.exe"
    need(digest(exe)==EXE_HASH,"MAPDL version")
    cmd=[str(exe),"-b","-smp","-np","1","-j","t02a","-i","input.dat","-o","solve.out"]
    need(not JOB.exists(),"job already present, use --compare or --audit")
    JOB.mkdir()
    (JOB/"input.dat").write_bytes(data)
    emit("steps.csv",[v for v,m,f in actions])
    receipt=dict(tag=TAG,inputs=bind(),exe_sha256=EXE_HASH,command=cmd,
                 deck_sha256=sha(data),steps_sha256=digest(HERE/"steps.csv"))
    with drive() as (cwd,mapped), (JOB/"launcher.log").open("xb") as fp:
        receipt.update(cwd=str(cwd),mapping=mapped,started=now())
        t=time.perf_counter()
        p=subprocess.run(cmd,cwd=str(cwd),env=dict(os.environ,TMP=str(cwd),TEMP=str(cwd),ANSYS_LOCK="ON"),
                         stdout=fp,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW,timeout=600)
        receipt.update(code=p.returncode,seconds=time.perf_counter()-t,ended=now())
    receipt["mapping_released"]=True
    receipt["raw"]={p.name:dict(bytes=p.stat().st_size,sha256=digest(p)) for p in sorted(JOB.iterdir()) if p.is_file()}
    dump(HERE/"receipt.json",receipt)
    print("MAPDL",p.returncode,receipt["seconds"],"seconds",len(receipt["raw"]),"files")
    need(p.returncode==0,"MAPDL exit status "+str(p.returncode))

def verify_job(data,actions):
    receipt=json.loads((HERE/"receipt.json").read_bytes())
    need(receipt["tag"]==TAG and receipt["exe_sha256"]==EXE_HASH and
         receipt["inputs"]==bind() and receipt["steps_sha256"]==digest(HERE/"steps.csv"),"run inputs")
    need(receipt["code"]==0 and receipt["deck_sha256"]==sha(data)==digest(JOB/"input.dat"),"command file")
    need(receipt["raw"]=={p.name:dict(bytes=p.stat().st_size,sha256=digest(p))
             for p in sorted(JOB.iterdir()) if p.is_file()},"raw files")
    log=(JOB/"solve.out").read_text(encoding="latin1")
    need("2021 R2" in log and "*** ERROR ***" not in log and "*** FATAL ***" not in log,"solver")
    # MAPDL echoes numbered input lines before printing actual /COM records.
    # Verify only standalone runtime records, in order, with one solution per pair.
    marks=list(re.finditer(r"(?m)^[ \t]*(DSTATIC|DSTATEND) (T02A_\S+)[ \t]*$",log))
    expected_marks=[(k,info["identity"]) for info,m,F in actions for k in ("DSTATIC","DSTATEND")]
    need([r.groups() for r in marks]==expected_marks,"runtime step marks")
    for i in range(0,len(marks),2):
        block=log[marks[i].end():marks[i+1].start()]
        need(block.count("FINISH SOLUTION PROCESSING")==1 and
             block.count("EXIT THE ANSYS POST1 DATABASE PROCESSOR")==1,"step "+marks[i].group(2))
    need("SINGLE PROCESS WITH SINGLE THREAD REQUESTED" in log and
         "ANSYS RUN COMPLETED" in log and re.search(r"NUMBER OF ERROR +MESSAGES ENCOUNTERED= +0\b",log),
         "solver receipt")
    expected={name+info["stage"]+".txt" for info,m,F in actions for name in deck.ACTIVE}
    expected.update(name+info["step"]+".txt" for info,m,F in actions for name in deck.FIELDS)
    need(expected=={p.name.lower() for p in JOB.glob("*.txt")},"model and solution tables")
    return dict(warnings=log.count("*** WARNING ***"),seconds=receipt["seconds"],
                state_exports=7*6,step_exports=14*5,receipt_sha256=digest(HERE/"receipt.json"))

def readref(selected):
    with np.load(REF,allow_pickle=False) as fp:
        ref={name:fp[name] for name in ("members","rates","loads","U","U0","N","N0","R","R0")}
    members=ref["members"].astype(str).tolist()
    need(len(members)==len(set(members))==9 and set(members)=={v["member"] for v in selected},
         "reference rods")
    need(np.array_equal(ref["rates"],[.10,.25]) and ref["loads"].astype(str).tolist()==["C06","W+X"],
         "reference ordering")
    for name,n in (("U",294),("N",336),("R",34)):
        for key,shape in ((name,(9,2,2,n)),(name+"0",(2,n))):
            a=ref[key]
            need(a.shape==shape and np.isfinite(a).all(),key+" reference dimensions")
    return ref

def compare(x,selected,actions,summary):
    ref=readref(selected)
    fi=x["fixed"]; fr=x["free"]
    z=fr[fr%3==2]
    axes=[(int(x["node_ids"][q//3]),int(q%3+1)) for q in fi]
    xyz=x["xyz_m"]; i,j=x["connectivity"].T
    vec=xyz[j]-xyz[i]; l2=np.sum(vec**2,axis=1)
    base={}; active={}; totals=[]; increments=[]; rounding=[]
    errors=[]
    for info,m,F in actions:
        st=info["stage"]; step=info["step"]; key=info["load"]
        if st not in active: active[st]=deck._active(JOB,m,st)
        nodes,rods,_,_=deck._definitions(m)
        def get(name,ids,n):return deck._table(JOB/(name+step+".txt"),ids,n)
        need(np.array_equal(np.loadtxt(JOB/("index"+step+".txt")),[1,1,1]),"load set "+step)
        actual=get("force",nodes,3).ravel()
        force_rel=deck._rel(actual,F,1e-15)
        need(force_rel<=1.e-11,"applied load "+step)
        U=get("u",nodes,3).ravel()
        need(np.max(np.abs(U[fi]))<1.e-12,"fixed dofs "+step)
        N,raw=get("bar",rods,2).T
        R=get("rf",axes,1).ravel()
        du=U.reshape(-1,3)[j]-U.reshape(-1,3)[i]
        N_post=m["A"]*m["E"]*np.sum(du*vec,axis=1)/l2
        recovery_rel=deck._rel(N_post,N,1.e-15)
        need(recovery_rel<1.e-10,"independent recovery "+step)
        native_ok=raw.astype(np.float32).astype(np.float64)==raw
        round_ok=N.astype(np.float32).astype(np.float64)==raw
        rounding.append(dict(**info,n=len(raw),native_is_float32=int(native_ok.sum()),
             native_equals_rounded_N=int(round_ok.sum()),max_abs_native_minus_recovered_N=float(abs(N-raw).max()),
             mismatched_ids="|".join(np.array(rods)[~round_ok].astype(str))))
        ll=ref["loads"].astype(str).tolist().index(key)
        if info["mode"]=="H":
            refu,refn,refr=(ref[name+"0"][ll] for name in ("U","N","R"))
        else:
            rod=ref["members"].astype(str).tolist().index(info["member"])
            rate=ref["rates"].tolist().index(info["d"])
            refu,refn,refr=(ref[name][rod,rate,ll] for name in ("U","N","R"))
        need(np.max(np.abs(refu[fi]))<1.e-12,"reference fixed dofs")
        got=dict(u_m=U[fr],N_rec_N=N,R_N=R,z72_m=U[z],N_raw_N=raw)
        goal=dict(u_m=refu[fr],N_rec_N=refn,R_N=refr,z72_m=refu[z],N_raw_N=refn)
        if info["mode"]=="H": base[key]=(got,goal)
        def record(kind,a,b):
            row=dict(**info,force_rel=force_rel,recovery_rel=recovery_rel)
            for name in got:
                signal=float(norm(b[name]))
                delta=float(norm(a[name]-b[name]))
                floor=0. if kind=="total" else (1.e-11 if name.endswith("_m") else 1.e-5)
                limit=signal*1.e-6+floor
                row.update({name+"_norm":signal,name+"_error":delta,name+"_limit":limit,
                           name+"_rel":delta/signal if signal else "",name+"_pass":int(delta<=limit)})
                if delta>limit:
                    flag="primary" if name in ("u_m","N_rec_N","R_N") else "supplement"
                    errors.append(dict(step=step,member=info["member"],d=info["d"],load=key,
                         metric=kind,field=name,scope=flag,error=delta,limit=limit))
            return row
        totals.append(record("total",got,goal))
        if info["mode"]=="M":
            increments.append(record("increment",{q:got[q]-base[key][0][q] for q in got},
                                                 {q:goal[q]-base[key][1][q] for q in goal}))
    need(len(base)==2 and len(active)==7 and len(totals)==14 and len(increments)==12,"denominators")
    summary.update(reference_sha256=digest(REF),active_models=len(active),healthy=len(base),
                   max_force_rel=max(t["force_rel"] for t in totals),
                   max_recovery_rel=max(t["recovery_rel"] for t in totals),
                   native_is_float32=sum(t["native_is_float32"] for t in rounding),
                   native_equals_rounded_N=sum(t["native_equals_rounded_N"] for t in rounding),
                   native_count=sum(t["n"] for t in rounding),primary_failures=sum(t["scope"]=="primary" for t in errors),
                   other_exceedances=sum(t["scope"]!="primary" for t in errors))
    if CMD=="--audit": need(json.loads((HERE/"active.json").read_bytes())==active,"readback")
    else: dump(HERE/"active.json",active)
    emit("totals.csv",totals)
    emit("increments.csv",increments)
    emit("rounding.csv",rounding)
    emit("failures.csv",errors,"step member d load metric field scope error limit".split())
    main=[]
    for kind,rows in (("total",totals),("increment",increments)):
        for name in got:
            rels=[r[name+"_rel"] for r in rows if r[name+"_rel"]!=""]
            main.append(dict(metric=kind,field=name,scope="primary" if name in ("u_m","N_rec_N","R_N") else "supplement",
                 passed=sum(v[name+"_pass"] for v in rows),denominator=len(rows),
                 failed=sum(1-v[name+"_pass"] for v in rows),max_rel=max(rels) if rels else "",
                 max_error=max(v[name+"_error"] for v in rows),
                 max_error_over_limit=max(v[name+"_error"]/v[name+"_limit"] for v in rows if v[name+"_limit"])))
    emit("results.csv",main)
    if CMD=="--audit":
        need(json.loads((HERE/"summary.json").read_bytes())==summary,"summary")
    else: dump(HERE/"summary.json",summary)
    print(json.dumps(summary,indent=2))
    need(not summary["primary_failures"],"primary discrepancy")

def main():
    out=HERE/(CMD[2:]+"_run.json")
    if CMD!="--audit" and out.exists(): raise FileExistsError(out)
    meta=dict(start=BEGIN,command=[sys.executable,"-B",*sys.argv],python=sys.version,
              numpy=np.__version__,threadpoolctl=threadpoolctl.__version__,psutil=psutil.__version__,
              processor=platform.processor(),script_sha256=digest(HERE/"run.py"),
              template_sha256=digest(HERE/"deck.py"),before=pools())
    try:
        x,selected,actions,data=design()
        if CMD=="--execute": run(data,actions)
        summary=verify_job(data,actions)
        if CMD!="--execute": compare(x,selected,actions,summary)
        meta.update(status="ok",summary=summary)
    except Exception as exc:
        meta.update(status="incomplete",error=repr(exc))
        raise
    finally:
        meta.update(end=now(),seconds=time.perf_counter()-T,after=pools(),
                    python_peak_working_set_bytes=psutil.Process().memory_info().peak_wset)
        if CMD!="--audit":
            meta["project_open_events_before_log_flush"]=len(LOG)
            emit(CMD[2:]+"_access.csv",LOG)
            dump(out,meta)
        else: print("audit",meta["status"],"project opens",len(LOG),"seconds",meta["seconds"])

if __name__=="__main__": main()

