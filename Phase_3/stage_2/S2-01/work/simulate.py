"""Preflight, nominal-only calibration and independent verification."""
def pilot(g,n,p,x,model,spec):
    st=time.perf_counter()
    sim=api.draw(model,3,128)
    seconds=time.perf_counter()-st
    q=model["q"]
    W0=model["W"]
    err=float(np.max(np.abs(W0@spec["cov"]@W0.T-np.eye(len(W0)))))
    assert err<1e-11 and len(W0)==q-2*int(p=="proj")
    bias=np.linalg.norm(W0@spec["directions"]@np.array([.05,-.05]))
    if p=="proj":assert bias<1e-9
    rng=np.random.Generator(np.random.PCG64(api.seed(model,3)))
    deltas=rng.standard_normal((128,q))@model["L"].T
    maxgap=0.
    for i in (0,1,2,127):
        y=W0@deltas[i]
        t=model["U"]
        c=np.divide(t@y,model["a"],where=model["ok"],out=np.zeros(len(t))).clip(0,model["cap"])
        r=np.linalg.norm(y-t*c[:,None],axis=1)
        z=np.linalg.norm(y)
        score=max(0,z**2-r.min()**2)
        ix=np.argsort(r)
        b=0
        while b<3:
            end=int((r<=r[ix[b]]+1e-7+1e-10*z).sum())
            if b==0:assert end==sim["first_n"][i]
            if end>3:break
            b=end
        fit=api._fit(model,deltas[i:i+1])
        assert b==sim["n"][i] and set(ix[:b])==set(fit["idx"][0,:b])
        maxgap=max(maxgap,abs(score-sim["score"][i]))
    assert maxgap<1e-9
    dummy=api.table(model,np.arange(api.B,dtype=float))
    fit=dict(score=np.array([9499.,np.nextafter(9499.,np.inf),9500.]),improved=np.array([1,1,0],bool),
             n=np.array([3,0,1]))
    a,r,numer=api.decide(fit,dummy,"mc")
    assert a.tolist()==[False,True,False] and r.tolist()==[False,True,False] and numer.tolist()==[501,500,500]
    obs=sources.one(model,deltas[0])
    for changes in ({"valid":np.zeros(q,bool)},{"reference":""},{"support":"other"},
                    {"delta":np.full(q,np.nan)},{"channels":obs["channels"][::-1]},{"unlisted":1}):
        z=api.infer(model,dummy,dict(obs,**changes))
        assert not z["applicable"] and z["refusal"] and not z["alarm"]
    assert api.infer(model,dummy,obs)["applicable"]
    ties=np.array([[1,1,1,1,1],[1,2,2,2,3],[1,1,2,3,4],[1,2,3,3,4],[1,1+9e-8,1+18e-8,2,3]])
    _,f,k,_=api.shortlist(ties,np.full(5,1e-7))
    assert f.tolist()==[5,1,2,1,2] and k.tolist()==[0,1,3,2,3]
    return dict(**common(g,n,p),members=model["m"],q=q,dim=len(W0),N=128,sec=seconds,
                white_max_err=err,opp_norm=bias,direct_max_gap=maxgap,rank_equal_numer=501,
                rank_above_numer=500,tie_tests=5,reject_tests=6,peak_MiB=mem())


def interval(k,n):
    z=1.959963984540054
    rate=k/n
    h=z*np.sqrt(rate*(1-rate)/n+z*z/(4*n*n))
    mid=rate+z*z/(2*n)
    return dict(rate=rate,se=np.sqrt(rate*(1-rate)/n),lo=max(0.,(mid-h)/(1+z*z/n)),
                hi=min(1.,(mid+h)/(1+z*z/n)))


def main():
    out=[]
    timing=[]
    stats=[]
    streams=set()
    for g in (cfg["pilot"] if mode=="pilot" else G):
        bounds()
        start_g=time.perf_counter()
        x=registry(g)
        N,diag=sources.validate(x,split[g])
        prep=time.perf_counter()-start_g
        stats.append(dict(g=g,**diag,station_ids="|".join(x["node_ids"][x["pick"]]),
                          stations=len(x["pick"]),readings=4*len(x["pick"]),m=len(N)))
        for n,p in configs():
            st=time.perf_counter()
            spec=sources.spec(x,split[g]["family"],n)
            model=api.prepare(spec,n,p)
            view=time.perf_counter()-st
            sid=api.seed(model,{"cal":1,"verify":2,"pilot":3}[mode])
            assert tuple(sid) not in streams
            streams.add(tuple(sid))
            st=time.perf_counter()
            if mode=="pilot":
                out.append(pilot(g,n,p,x,model,spec))
                continue
            fname=label(g,n,p)+".npz"
            cp=W/"calibration"/fname
            if mode=="cal":
                cal=api.draw(model,1)
                cut=api.table(model,cal["score"])
                cal.update(api.outcomes(cal,cut))
                data=cal
                path=cp
            else:
                cal=contents(cp)
                cut=api.table(model,cal["score"])
                data=api.verify(model,cut)
                path=W/"verification"/fname
            sim=time.perf_counter()-st
            archive(path,data)
            timing.append(dict(g=g,noise=n,projection=p,nominal_s_once=prep if (n,p)==("main","raw") else 0,
                               view_s=view,simulate_s=sim,n_cases=len(data["score"]),
                               candidate_fits=model["m"]*len(data["score"]),peak_MiB=mem()))
            for line in cfg["lines"]:
                limit=cut[line]
                k=int(data[line+"_alarm"].sum())
                r=dict(**common(g,n,p),line=line,version=api.VERSION,model_id=model["model_id"],
                       m=model["m"],p=len(x["pick"]),q=model["q"],dim=model["dim"],
                       sigma_C06=x["sigma"][0] if n=="main" else .01,
                       sigma_WX=x["sigma"][1] if n=="main" else .01,cut=limit,
                       stream="|".join(map(str,sid)),evidence=path.relative_to(W).as_posix(),sha256=sha(path))
                if mode=="cal":
                    r.update(B=api.B,rank1=api.RANK if line=="mc" else "",equal=int((cal["score"]==limit).sum()),
                             above=int((cal["score"]>limit).sum()),alarms=k,
                             refusals=int(data[line+"_refusal"].sum()),failed=0)
                else:
                    r.update(n=api.CHECK,alarms=k,**interval(k,api.CHECK),
                             refusals=int(data[line+"_refusal"].sum()),failed=0)
                out.append(r)
        print(mode,g,"elapsed",round(time.perf_counter()-start,2),flush=True)
    if mode=="pilot":
        upper=max(v["sec"] for v in out)*120*(api.B+api.CHECK)/128
        csvout(W/"pilot.csv",out)
        dump(W/"pilot.json",dict(max_sample_scaled_s=upper,peak_MiB=mem(),batch=api.BATCH,
             estimated_two_stream_MiB=120*(api.B+api.CHECK)*18/2**20))
        assert upper<4500 and mem()<2000
    else:
        assert len(out)==240 and len(streams)==120
        csvout(W/("cuts.csv" if mode=="cal" else "null_check.csv"),out)
        csvout(W/(mode+"_cost.csv"),timing)
        if mode=="cal":csvout(W/"nominal.csv",stats)
