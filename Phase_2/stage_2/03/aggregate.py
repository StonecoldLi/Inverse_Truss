"""Aggregate by parent before comparing paired methods. Never treat seed repetitions as parents."""
from ops import *
from collections import defaultdict
def grouped(values,keys):
    out=defaultdict(list)
    for v in values:out[tuple(v[k] for k in keys)].append(v)
    return out
def avg(a):
    a=np.asarray(a,dtype=float)
    return np.mean(a[np.isfinite(a)]) if np.isfinite(a).any() else None
def parent_mean(a):
    return avg([avg(v) for v in a])
def quant(a):return np.quantile(a,[.025,.975])
def boot(tags):
    rng=np.random.default_rng(2403);pairs=defaultdict(list)
    for j,t in enumerate(tags):pairs[tuple(t.split("_")[1:3])].append(j)
    return np.column_stack([rng.choice(i,(2000,len(i))) for i in pairs.values()])
def sets(tags):
    return {key:np.array([i for i,t in enumerate(tags) if fn(t)]) for key,fn in {
        "all":lambda t:True,"ID":lambda t:cohort(t)=="ID","small":lambda t:t.split("_")[2] in ("S1","S2"),
        **{s:lambda t,s=s:t.split("_")[2]==s for s in ("S1","S2","S3","S4","S5")}}.items()}
def index():
    a=read("index.json");meta=a["methods"];ids=[(m["id"],m["step"],m["output"]) for m in meta]
    info=[dict(method="LU",seed=0,output="model",stage="best",step=0,id="LU",pos=0)]
    for r in rows("training.csv"):
        for key,pt in [("common",a["common"]),("best",int(r["beststep"]))]:
            for out in (["model","same_u"] if r["arm"]=="0a" else ["model"]):
                info.append(dict(method=r["id"].rsplit("_",1)[0],seed=int(r["seed"]),output=out,stage=key,
                                 step=pt,id=r["id"],pos=ids.index((r["id"],pt,out))))
    need(len({m["pos"] for m in info})==len(ids),"index")
    return info
def totals():
    tags=Library("dev").tags;idx=index();sub=sets(tags);st=now()
    per=[];summ=[];inc=[];worst=[];vals={};M=defaultdict(list)
    for t in tags:
        with np.load(R/"cases"/(t+".npz")) as a:
            for k in a.files:
                if "max_" not in k:M[k].append(a[k])
    M={k:np.array(v) for k,v in M.items()}
    for k in ("u","N","R"):
        need(M["delta_strong_"+k][:,0].sum()==dict(u=93,N=249,R=88)[k],"strong")
    keys=["E","u","N","R","fixed_m","equil","residual_N","constitutive","reaction","energy_J","exact_J","energy_gap"]
    for a in idx:
        j=a["pos"];rid=a["id"]
        P={k[6:]:v[:,j] for k,v in M.items() if k.startswith("total_")}
        b={k[6:]:v[:,j] for k,v in M.items() if k.startswith("basis_")}
        healthy=slice(8,38)
        E=P["E"][:,healthy].mean(1)
        vals[a["method"],a["seed"],a["output"],a["stage"]]=E
        for it,t in enumerate(tags):
            per.append(dict(**a,tag=t,region=cohort(t),**{k:P[k][it,healthy].mean() for k in keys},
                reconstructed=b["E"][it].mean(),M=P["E"][it,38:44].mean(),G=P["E"][it,44:50].mean()))
        for domain,z in sub.items():
            v={k:P[k][z,healthy] for k in keys}
            stat=dict(**a,domain=domain,n=len(z),cases=30*len(z),**{k:r.mean() for k,r in v.items()},
                E95=np.quantile(v["E"],.95),res95=np.quantile(v["equil"],.95),
                E_basis=b["E"][z].mean(),M=P["E"][z,38:44].mean(),G=P["E"][z,44:50].mean(),
                original=P["E"][z,8:32].mean(),interpolated=P["E"][z,32:38].mean())
            for q in Q:
                stat["p95_"+q]=np.quantile(v[q],.95)
                stat["hits_"+q]=int((v[q]<=.02).sum())
                r2=P["r2_"+q][z,healthy]
                stat["r2_hits_"+q]=int((r2>=.99).sum());stat["r2_valid_"+q]=int(np.isfinite(r2).sum())
                stat["basis_consistency_"+q]=b["vs_direct_"+q][z].max()
            summ.append(stat)
            if domain in ("ID","S4","S5","all"):
                order=np.argsort(v["E"].ravel())[-5:][::-1]
                for ix in order:
                    pi=z[ix//30];si=8+ix%30
                    worst.append(dict(**a,domain=domain,tag=tags[pi],slot=H[si],
                           **{k:P[k][pi,si] for k in ("E","u","N","R","equil","peak_mm","FE_mm","critical_id","critical_kN","FE_kN")}))
            mask={"both":np.arange(12),"M":np.arange(6),"G":np.arange(6,12)}
            if domain in ("all","ID","S4","S5"):
                mask.update({m+"_"+load:np.arange(i+offset,i+offset+6,2)
                       for m,offset in (("M",0),("G",6)) for i,load in enumerate(("C06","wind"))})
            for part,ix in mask.items():
                for q in Q:
                    def get(k):return M["delta_"+k+"_"+q][:,j][z][:,ix]
                    strong=get("strong");e=get("rel")
                    inc.append(dict(**a,domain=domain,group=part,q=q,total=strong.size,strong=strong.sum(),
                        strong_parents=strong.any(1).sum(),valid=np.isfinite(e).sum(),wins=get("win").sum(),
                        relative=parent_mean(e),weak_abs_SI=avg(get("error")[~strong])))
    table("parents.csv",per);table("scores.csv",summ);table("increments.csv",inc);table("worst.csv",worst)
    # Verify selection values from independently recovered physical vectors.
    for r in rows("training.csv"):
        sel="small" if r["size"].endswith("87") else "ID"
        val,=[m["E"] for m in summ if m["stage"]=="best" and m["output"]=="model" and m["id"]==r["id"] and m["domain"]==sel]
        need(abs(float(r["E"])-val)<1.e-10,"selection drift "+r["id"])
    curve=[];compare=[]
    arms=[("0aH_130","0aP_130"),("0bH_130","0bP_130"),("0aP_small87","0aP_mixed87"),
          ("0aP_130","0bP_130"),("0aP_130","same_u"),("same_u","0bP_130")]+[
        ("0bP_"+n,a+"P_"+n) for n in ("25","130") for a in ("1a","1b")]
    for stage in ("common","best"):
        for domain,z in sub.items():
            sample=boot([tags[i] for i in z])
            def value(m,seed):
                return vals["0aP_130" if m=="same_u" else m,seed,"same_u" if m=="same_u" else "model",stage][z]
            for m1,m2 in arms:
                delta=[]
                for seed in [11,29,47,"mean"]:
                    v=np.mean(delta,axis=0) if seed=="mean" else value(m2,seed)-value(m1,seed)
                    delta.append(v);lo,hi=quant(v[sample].mean(1))
                    compare.append(dict(stage=stage,domain=domain,A=m1,B=m2,seed=seed,n=len(z),BminusA=v.mean(),lo=lo,hi=hi))
            for arm in ("0aP","0bP"):
                gs=[]
                for seed in (11,29,47):
                    d={str(n):value(arm+"_"+str(n),seed) for n in (25,50,100,130)}
                    a,b=d["100"],d["130"];g=1-b.mean()/a.mean()
                    dist=1-b[sample].mean(1)/a[sample].mean(1)
                    lo,hi=quant(dist);gs.append((g,dist))
                    curve.append(dict(stage=stage,domain=domain,arm=arm,seed=seed,**{"E"+k:v.mean() for k,v in d.items()},
                                g=g,lo=lo,hi=hi))
                lo,hi=quant(np.median([d for g,d in gs],axis=0))
                curve.append(dict(stage=stage,domain=domain,arm=arm,seed="median",g=np.median([g for g,d in gs]),lo=lo,hi=hi))
    table("curves.csv",curve);table("paired.csv",compare)
    print("totals",len(summ),len(inc),round(now()-st,2),flush=True)

def directions():
    d=rows("directions.csv");out=[]
    for (m,q),v in grouped(d,["method","q"]).items():
        for domain in ("all","M","G","ID","S4","S5"):
            s=[r for r in v if domain=="all" or domain in (r["mechanism"],cohort(r["tag"]))]
            strong=[r for r in s if r["strong"]=="True"]
            ok=[r for r in strong if r["near_zero"]=="False" and r["fd_pass"]=="True"]
            def means(key):
                by=grouped(ok,["tag"])
                return avg([avg([i[key] for i in a]) for a in by.values()])
            out.append(dict(method=m,q=q,domain=domain,total=len(s),strong=len(strong),valid_strong=len(ok),
               near_zero=sum(i["near_zero"]=="True" for i in s),negative=sum(float(i["cosine"])<0 for i in ok),
               fd_failed=sum(i["fd_pass"]=="False" for i in s),cosine=means("cosine"),ratio=means("ratio"),scaled=means("scaled_error")))
    table("direction_summary.csv",out)
def iterations():
    from pcg import rescore_pairs
    lib=Library("dev")
    d=[v for t in lib.tags for v in rows("pcg/"+t+".csv")]
    need(len(d)==len({(r["tag"],r["key"],r["mode"],r["seed"]) for r in d})==13440,"pcg")
    rescore_pairs(d)
    out=[];control={};delta=[];bad=[]
    for (mode,seed),rs in grouped(d,["mode","seed"]).items():
        for scale in ("all","ID","S1","S2","S3","S4","S5"):
            items=[r for r in rs if scale in ("all",r["scale"],cohort(r["tag"]))]
            a={q:np.array([float(v[q]) for v in items]) for q in ("it","residual","E","u","N","R","total_s","init_s","graph_s","assembly_s","recovery_s","iteration_s","transfer_s","energy_gap")}
            idx=[i for i,v in enumerate(items) if v["key"].startswith("H")]
            o=dict(mode=mode,seed=seed,scale=scale,n=len(items),failed=sum(v["status"]=="limit" for v in items),
                   early=sum(v["status"]=="early" for v in items),**{k:w.mean() for k,w in a.items()},
                   H=a["E"][idx].mean(),max_residual=max(a["residual"]),p95_iteration=np.quantile(a["it"],.95))
            out.append(o)
            v=grouped([r for r in items if not r["key"].startswith("H")],["tag"])
            for part in ("both","M","G"):
                for q in Q:
                    e=np.array([[float(r["rel_"+q]) for r in group if part=="both" or r["key"][0]==part] for group in v.values()])
                    wins=sum(r["win_"+q]=="True" for group in v.values() for r in group if part=="both" or r["key"][0]==part)
                    strong=sum(r["strong_"+q]=="True" for group in v.values() for r in group if part=="both" or r["key"][0]==part)
                    delta.append(dict(mode=mode,seed=seed,scale=scale,group=part,q=q,total=e.size,strong=strong,
                                wins=wins,relative=parent_mean(e)))
        bad.extend(r for r in rs if r["status"]=="limit")
    table("iteration_summary.csv",out);table("iteration_delta.csv",delta)
    if bad:table("failures/nonconverged.csv",bad)
    reps=[v for p in sorted((R/"timing").glob("*.csv")) for v in rows(p)]
    need(len(reps)==len({(r["tag"],r["rep"],r["mode"],r["seed"]) for r in reps})==3200,"repeats")
    time_rows=[]
    for kind,records in [("all_dev",d),("F1_20",reps)]:
        for (mode,),group in grouped(records,["mode"]).items():
            for scale in ("all","S1","S2","S3","S4","S5"):
                v=[r for r in group if scale in ("all",r["tag"].split("_")[2])]
                keys=("tag","key" if kind=="all_dev" else "rep")
                pairs=grouped(v,keys)
                need(all(len(g)==4 for g in pairs.values()),"timing pair")
                for seed in ("11","29","47","pooled"):
                    ls=[(next(i for i in g if i["seed"]=="0"),r) for g in pairs.values() for r in g
                        if r["seed"]!="0" and seed in ("pooled",r["seed"])]
                    a,b=np.array([(float(l["total_s"]),float(r["total_s"])) for l,r in ls]).T
                    time_rows.append(dict(scope=kind,scale=scale,mode=mode,seed=seed,n=len(a),
                            cold_ms=1000*a.mean(),warm_ms=1000*b.mean(),net_ms=1000*(a-b).mean(),faster=(b<a).sum(),
                            ratio=b.sum()/a.sum(),median_pair_ms=np.median(a-b)*1000,
                            cold_it=avg([l["it"] for l,r in ls]),warm_it=avg([r["it"] for l,r in ls])))
    table("net_time.csv",time_rows)
    perf=[]
    for (tag,n,cached,mode,method),g in grouped([r for r in rows("benchmark.csv") if int(r["rep"])>=0],["tag","n","cached","mode","method"]).items():
        need(len(g)==20,"repeat count")
        perf.append(dict(tag=tag,n=n,cached=cached,mode=mode,method=method,reps=len(g),
            **{k+"_ms":1000*avg([r[k] for r in g]) for k in ("build","factor","solve","recovery","combination","transfer","total")}))
    table("cost_summary.csv",perf)
if __name__=="__main__":totals();directions();iterations()
