"""A0 uses original S2-01 draw. Discrete laws share only input vectors."""
def freeze(g,x,sp):
    d={"roles":x["member_role"]}
    meta={}
    for k,s in sp.items():
        meta[k]={f:v for f,v in s.items() if not isinstance(v,np.ndarray)}
        d.update({k+f:v for f,v in s.items() if isinstance(v,np.ndarray)})
    d["metadata"]=json.dumps(meta)
    archive(W/f"nominal/g{g}.npz",d)
def interval(k,n):
    z=1.959963984540054
    t=k/n
    b=z*np.sqrt(t*(1-t)/n+z*z/(4*n*n))
    c=t+z*z/(2*n)
    return dict(rate=t,se=np.sqrt(t*(1-t)/n),lo=max(0,(c-b)/(1+z*z/n)),hi=min(1,(c+b)/(1+z*z/n)))
def pilot(g,sp,roles):
    diag=[]
    for method in (*core.METHODS,"nominal","paired"):
        m=core.model(sp["mix" if method in core.METHODS else method],method,roles)
        sd=mc.seed(m,3)
        st=time.perf_counter()
        if method in core.METHODS[1:]:
            data=core.draw_classes(m,3)[method]
        else:data=mc.draw(m,3)
        sec=time.perf_counter()-st
        y=np.random.Generator(np.random.PCG64(sd)).standard_normal((128,m["q"]))@m["L"].T
        gap=0.
        for j in (0,1,127):
            z=m["W"]@y[j]
            U=m["U"]
            a=m["a"]
            b=U@z
            if method in core.METHODS[1:]:
                k=int(method[-1])
                ell=np.stack([(d/(1-d*m["rho"]))*b-.5*(d/(1-d*m["rho"]))**2*a for d in core.LEVELS[:k]])
                v=logsumexp(ell,axis=0)-np.log(k)+m["prior"]
                loss=-v
                score=logsumexp(np.sort(v)[-3:])
                tol=1e-10+1e-12*abs(max(v))
            else:
                w=np.divide(b,a,out=np.zeros_like(b),where=m["ok"]).clip(0,m["cap"])
                loss=np.linalg.norm(z-U*w[:,None],axis=1)
                score=max(0,np.linalg.norm(z)**2-min(loss)**2)
                tol=1e-7+1e-10*np.linalg.norm(z)
            gap=max(gap,abs(score-data["score"][j]))
            ix=np.argsort(loss,kind="stable")
            t=0
            while t<3:
                end=int((loss<=loss[ix[t]]+tol).sum())
                if t==0:assert data["first_n"][j]==end
                if end>3:break
                t=end
            assert t==data["n"][j]
        assert gap<1e-8
        c=core.bind(m,np.arange(9999,dtype=float))
        fit=dict(score=np.array([9499.,np.nextafter(9499.,np.inf)]),improved=np.ones(2,bool),n=np.array([3,0]))
        a,r,num=mc.decide(fit,c,"mc")
        assert num.tolist()==[501,500] and a.tolist()==[False,True] and r.tolist()==[False,True]
        diag.append(dict(g=g,method=method,n=128,max_gap=gap,sec=sec,peak=rss()))
    return diag
def main():
    out=[]
    timing=[]
    info0=[]
    layout=[]
    joint=mode.endswith("j")
    stream=2 if mode.startswith("verify") else 1
    if joint and not obj(W/"gate.json")["pass"]:
        dump(W/(mode+"_skipped.json"),dict(reason="dual frame audit failed"))
        return
    if not joint and mode!="pilot":
        old={int(r["g"]):r for r in rows(src(OLD,"cuts.csv" if stream==1 else "null_check.csv"))
             if r["noise"]=="main" and r["projection"]=="raw" and r["line"]=="mc"}
    for g in ([35,44,53] if mode=="pilot" else G):
        budget()
        startg=time.perf_counter()
        if mode in ("pilot","cal"):
            x,sp,meta=specs(g)
            roles=x["member_role"]
            if mode=="pilot":
                out.extend(pilot(g,sp,roles))
                continue
            freeze(g,x,sp)
            info0.append(dict(g=g,**split[g],**{k:v for k,v in meta.items() if k!="p"}))
            layout.extend(stations[g])
        else:sp,roles=pack(g)
        prep=time.perf_counter()-startg
        for method in (["joint"] if joint else [*core.METHODS,"nominal","paired"]):
            t=time.perf_counter()
            m=core.model(sp["mix" if method in core.METHODS else method],method,roles)
            t1=time.perf_counter()
            if method=="paired":
                r=old[g]
                assert m["model_id"]==r["model_id"] and r["version"]==mc.VERSION
                data=arrays(src(OLD,r["evidence"]),["score","improved","n","first_n"])
            elif method=="Class2":
                both=core.draw_classes(m,stream)
                data=both.pop(method)
            elif method=="Class4":data=both.pop(method)
            else:data=mc.draw(m,stream)
            elapsed=time.perf_counter()-t1
            cal=data if stream==1 else arrays(evidence(g,method,1),["score"])
            cut=core.bind(m,cal["score"])
            if method=="paired":assert float(r["cut"])==cut["mc"]
            a,ref,num=mc.decide(data,cut,"mc")
            data.update(alarm=a,refusal=ref)
            path=evidence(g,method,stream)
            archive(path,data)
            sid=mc.seed(m,stream)
            n=len(a)
            k=int(a.sum())
            if method=="paired":assert k==int(r["alarms"])
            entry=dict(g=g,method=method,model_id=m["model_id"],binding=m["binding"],
                       q=m["q"],m=m["m"],stream="|".join(map(str,sid)),cut=cut["mc"],n=n,alarms=k,
                       refusals=int(ref.sum()),failed=0,source="01/main/raw/mc" if method=="paired" else "02",
                       evidence=path.relative_to(W).as_posix(),sha256=sha(path))
            if stream==1:entry.update(rank=9500,equal=int((cal["score"]==cut["mc"]).sum()),above=int((cal["score"]>cut["mc"]).sum()))
            else:entry.update(**interval(k,n))
            assert n==(9999 if stream==1 else 10000)
            out.append(entry)
            timing.append(dict(g=g,method=method,load_once=prep if method in ("A0","joint") else 0,view_s=t1-t,
                score_s=elapsed,shared_class_timing=method in ("Class2","Class4"),fits=0 if method=="paired" else n*m["m"]))
        if g%5==4:print(mode,g,round(time.perf_counter()-start,1),flush=True)
    if mode=="pilot":
        table(W/"pilot.csv",out)
        estimate=max(r["sec"] for r in out)*30*5*19999/128
        dump(W/"pilot.json",dict(max_scaled_s=estimate,peak_mib=rss()))
        assert estimate<4700 and rss()<2000
        return
    if mode=="cal":
        table(W/"graphs.csv",info0)
        table(W/"stations.csv",layout)
        assert sum(v["Z"] for v in info0)==659 and sum(v["axial"] for v in info0)==685
    table(W/(mode+"_cost.csv"),timing)
    table(W/(mode+"_rows.csv"),out)
