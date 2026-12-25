"""Evaluation adapter. Identity, bias conditions, and sequencing never enter estimator messages."""
import struct
def talk(proc,b):
    proc.stdin.write(b)
    proc.stdin.flush()
    out=proc.stdout.readline()
    if not out:raise RuntimeError("worker failed")
    return json.loads(out)
def configure(proc,spec,roles,g,method,lookup):
    raw={k:v for k,v in spec.items() if isinstance(v,np.ndarray)}
    meta={k:v for k,v in spec.items() if k not in raw}
    tab=lookup[g,method]
    p=evidence(g,method,1)
    assert sha(p)==tab["sha256"]
    scores=arrays(p,["score"])["score"]
    b=io.BytesIO()
    np.savez(b,spec=json.dumps(meta),roles=roles if method.startswith("Class") else np.array([],dtype="U1"),
             method=method,scores=scores,**raw)
    a=b.getvalue()
    fid,binding,cut,prepare=talk(proc,b"M"+struct.pack("<I",len(a))+a)
    assert fid==tab["model_id"] and binding==tab["binding"] and cut==float(tab["cut"])
    return prepare
def asbytes(x):return np.ascontiguousarray(x,dtype="<f8").tobytes()
def frames(full,sc,j,mu):
    end="" if sc=="clean" else "_bias"
    return full["z0"+end][j]-mu,full["z1"+end][j]-mu
def preflight(proc,lookup):
    source=obj(W/"generation.json")
    logdata=[]
    for g in G:
        sp,roles=pack(g)
        m=sp["paired"]
        configure(proc,m,roles,g,"paired",lookup)
        mu=m["directions"].sum(axis=1)
        full=arrays(W/f"observations/g{g}.npz",["z0","z1","z0_bias","z1_bias"])
        # Pair probes are qualified only for metadata and access checks, never threshold fitting.
        for sc in ("clean","bias"):
            order=np.random.default_rng([2026122403,g,2]).permutation(174)[:8]
            def evaluate(seq):
                answers={}
                for j in seq:
                    val=asbytes(np.concatenate(frames(full,sc,j,mu)))
                    h,z,ok,num=talk(proc,b"P"+val)
                    assert hashlib.sha256(val).hexdigest()==h
                    answers[h]=(z,ok,num)
                return answers
            a=evaluate(order)
            b=evaluate(order[::-1])
            ok=(len(a)==8 and a==b and all(v[1] for v in a.values()))
            logdata.append(dict(g=g,scenario=sc,probes=len(a),negative_tests=sum(v[2] for v in a.values()),
                   identical_after_reorder=a==b,passed=ok,digest=hashlib.sha256(json.dumps(a,sort_keys=True).encode()).hexdigest()))
    table(W/"gate_probes.csv",logdata)
    passed=source["passed"] and all(v["passed"] for v in logdata)
    dump(W/"gate.json",{"pass":passed,"generator":source["passed"],"before_joint":now(),
             "input_order_probes":sum(v["probes"] for v in logdata),"negative_checks":sum(v["negative_tests"] for v in logdata),
             "disabled_reason":"" if passed else "dual-frame input gate not passed"})
    print("dual input gate",passed,flush=True)
def submit(proc,lookup):
    joint=obj(W/"gate.json")["pass"]
    methods=(*core.METHODS,*core.Z) if joint else (*core.METHODS,*core.Z[:2])
    output=[]
    timing=[]
    prep=[]
    for g in G:
        budget()
        t=time.perf_counter()
        sp,roles=pack(g)
        full=arrays(W/f"observations/g{g}.npz")
        mu=sp["paired"]["directions"].sum(axis=1)
        loadsec=time.perf_counter()-t
        for method in methods:
            mix=method in core.METHODS
            spec=sp["mix" if mix else method]
            startp=time.perf_counter()
            runtime=configure(proc,spec,roles,g,method,lookup)
            prep.append(dict(g=g,method=method,load_once_s=loadsec if method=="A0" else 0,
                   prepare_s=time.perf_counter()-startp,worker_s=runtime))
            for sc in (["clean"] if mix else ["clean","bias"]):
                for j in range(174):
                    if mix:values=full["mix_delta"][j]
                    elif method=="nominal":
                        values=full["z1" if sc=="clean" else "z1_bias"][j]-mu
                    else:
                        x,y=frames(full,sc,j,mu)
                        values=y-x if method=="paired" else np.concatenate((x,y))
                    payload=asbytes(values)
                    v,ms=talk(proc,b"D"+payload)
                    ident=dict(g=g,j=j,branch="mix" if mix else "z",method=method,scenario=sc)
                    output.append(dict(**ident,input_sha=hashlib.sha256(payload).hexdigest(),cut=lookup[g,method]["cut"],
                           applicable=int(v["applicable"]),score=v["score"],p_mc=v["p_mc"],improved=int(v["improved"]),
                           alarm=int(v["alarm"]),refusal=int(v["refusal"]),over_budget=int(v["over_budget"]),
                           group_n=v["group_n"],pre="|".join(v["pre"]),candidates="|".join(v["candidates"]),
                           first=v["first"],estimate=v["estimate"],interval=json.dumps(v["interval"],separators=(",",":")),
                           failure=v["failure"]))
                    timing.append(dict(**ident,ms=ms,fits=len(roles)))
        if g%5==4:print("submitted",g,len(output),flush=True)
    assert len(output)==5220*(9 if joint else 7)
    table(W/"submitted.csv",output)
    table(W/"online.csv",timing)
    table(W/"preparation.csv",prep)
    return len(output)
def main():
    tab=rows(W/"cal_rows.csv")
    if mode=="submit":
        null=rows(W/"verify_rows.csv")
        if obj(W/"gate.json")["pass"]:
            tab+=rows(W/"calj_rows.csv")
            null+=rows(W/"verifyj_rows.csv")
        table(W/"cuts.csv",tab)
        table(W/"null_check.csv",null)
    lookup={(int(r["g"]),r["method"]):r for r in tab}
    proc=subprocess.Popen([sys.executable,"-I","-B",str(W/"worker.py")],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                  creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    try:
        if mode=="gate":preflight(proc,lookup)
        else:n=submit(proc,lookup)
        stat=talk(proc,b"E")
        assert proc.wait(timeout=30)==0 and stat["peak_mib"]<3072
        stat.update(project_imports={key(p):sha(p) for p in [W/"worker.py",W/"core.py",OLD/"threshold.py"]},
                    file_access_after_import="denied",protocol="single anonymous input")
        dump(W/(mode+"_worker.json"),stat)
    finally:
        if proc.poll() is None:proc.kill()
    if mode=="submit":
        dump(W/"submission.json",dict(at=now(),rows=n,files=digest([W/k for k in ("submitted.csv","cuts.csv","null_check.csv",
               "gate.json","submit_worker.json","worker.py","core.py","rules.json","pipeline.py","plan.md")])))
