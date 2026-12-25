"""Evaluation-side observation packaging and anonymous IPC. No truth access."""
import subprocess,struct
SCENARIOS=("base","plus","minus","opposite","drift","support")
FIELDS=("row","ids","nodes","sigma","T","p","base","rho","fix01_sd","delta","fix01",
        "loadplus","loadminus","unknown","drift","support")
def package(g,x):
    with np.load(historical(OBS,f"cache/{g}.npz"),allow_pickle=False) as f:
        p=int(f["p"])
        assert p==len(x["pick"])
        for a,b in (("ids","member_ids"),("base","base"),("sigma","sigma"),("rho","rho")):
            assert np.array_equal(f[a],x[b])
        assert np.array_equal(f["T"][:,:p],x["T"])
        assert np.array_equal(f["nodes"][:p],x["node_ids"][x["pick"]])
        assert np.array_equal(f["fix01_sd"],[.01,.01])
        keys=list(map(int,f["row"]))
        assert len(set(keys))==len(keys)==40
        base=f["delta"][:,:p].copy()
        main=dict(base=base,plus=f["loadplus"],minus=f["loadminus"],opposite=f["unknown"],
                  drift=f["drift"],support=f["support"])
        fixed=dict(base=f["fix01"])
    for a in list(main.values())+[fixed["base"]]:
        assert a.shape==(40,p,2) and a.dtype==np.float64 and np.isfinite(a).all()
    # Paired perturbations carry only the deterministic increment from the main-noise archive.
    for k in SCENARIOS[1:]:
        fixed[k]=fixed["base"]+(main[k]-base) if k!="drift" else fixed["base"]+np.array([.02,-.02])
    shock=main["plus"]-base
    checks=dict(g=g,rows=len(keys),plus_minus_err_mm=np.max(abs(main["minus"]-base+shock)),
        opp_err_mm=np.max(abs(main["opposite"]-base-shock*[1,-1])),
        drift_err_mm=np.max(abs(main["drift"]-base-x["sigma"]*[2,-2])),
        pair_error_mm=0.,same_sd_equal=True)
    signal=shock/.05-x["base"]
    checks["pair_error_mm"]=np.max(abs((base-signal)*(.01/x["sigma"])-(fixed["base"]-signal)))
    if np.all(x["sigma"]==.01):
        checks["same_sd_equal"]=np.array_equal(base,fixed["base"])
    assert checks["same_sd_equal"] and max(v for k,v in checks.items() if k.endswith("_mm"))<1e-8
    return keys,dict(main=main,fixed=fixed),checks


def exchange(proc,b):
    proc.stdin.write(b)
    proc.stdin.flush()
    line=proc.stdout.readline()
    if not line:raise RuntimeError("inference worker exited")
    return json.loads(line)
def configure(proc,spec,n,p,cal):
    d={k:v for k,v in spec.items() if isinstance(v,np.ndarray)}
    meta={k:v for k,v in spec.items() if k not in d}
    buf=io.BytesIO()
    np.savez(buf,**d,spec=json.dumps(meta),noise=n,projection=p,scores=cal["score"])
    blob=buf.getvalue()
    return exchange(proc,b"M"+struct.pack("<I",len(blob))+blob)
def result(g,j,n,p,s,line,v):
    return dict(g=g,row=j,noise=n,projection=p,scenario=s,line=line,
                applicable=int(v["applicable"]),alarm=int(v["alarm"]),refusal=int(v["refusal"]),
                candidates="|".join(v["candidates"]),score=v["score"],first=v["first"],estimate=v["estimate"],
                interval=json.dumps(v["interval"],separators=(",",":")),p_mc=v["p_mc"],failure=v["failure"],
                pre="|".join(v["pre"]),group_n=v["group_n"],improved=int(v["improved"]),over_budget=int(v["over_budget"]))
def main():
    assert tuple(cfg["stress"])==SCENARIOS
    code=snapshot([W/n for n in ("worker.py","adapter.py","score.py","summarize.py","rules.json",
                               "sources.py","threshold.py","plan.md","cuts.csv","cal_receipt.json")])
    dump(W/"evaluation_config.json",dict(files=code,fields=FIELDS,at=now()))
    limits={(int(r["g"]),r["noise"],r["projection"],r["line"]):r for r in rows(W/"cuts.csv")}
    out=[]
    times=[]
    prep=[]
    checks=[]
    proc=subprocess.Popen([sys.executable,"-I","-B",str(W/"worker.py")],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                          creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
    try:
        for g in G:
            bounds()
            t=time.perf_counter()
            x=registry(g)
            keys,observations,diag=package(g,x)
            checks.append(diag)
            read_s=time.perf_counter()-t
            for n,p in configs():
                cal=contents(W/"calibration"/(label(g,n,p)+".npz"))
                setup=configure(proc,sources.spec(x,split[g]["family"],n),n,p,cal)
                for line in cfg["lines"]:
                    limit=limits[g,n,p,line]
                    assert limit["model_id"]==setup["model_id"] and float(limit["cut"])==setup[line]
                prep.append(dict(g=g,noise=n,projection=p,adapter_s_once=read_s if (n,p)==("main","raw") else 0,
                                 worker_prep_s=setup["prep_s"]))
                for s in SCENARIOS:
                    for j,row in enumerate(keys):
                        r=exchange(proc,b"D"+np.ascontiguousarray(observations[n][s][j],dtype="<f8").tobytes())
                        for line in cfg["lines"]:
                            v,ms=r[line]
                            out.append(result(g,row,n,p,s,line,v))
                            times.append(dict(g=g,row=row,noise=n,projection=p,scenario=s,line=line,
                                              ms=ms,candidate_fits=len(x["rho"])))
            if g%5==4:print("submitted through graph",g,len(out),flush=True)
        status=exchange(proc,b"E")
        assert proc.wait(timeout=30)==0
        status.update(worker_reads=["worker.py","threshold.py"],protocol="one anonymous difference per call")
        dump(W/"worker.json",status)
    finally:
        if proc.poll() is None:proc.kill()
    assert len(out)==57600
    csvout(W/"submitted.csv",out)
    csvout(W/"online.csv",times)
    csvout(W/"preparation.csv",prep)
    csvout(W/"pair_checks.csv",checks)
    verify_files(code)
    dump(W/"submission.json",dict(at=now(),rows=len(out),files={**code,**snapshot([W/"submitted.csv",
                              W/"evaluation_config.json",W/"worker.json",W/"pair_checks.csv"])}))
