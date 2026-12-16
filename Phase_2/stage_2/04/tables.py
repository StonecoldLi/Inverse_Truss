"""No labels or fitting. Derive publication tables from the committed per-case scores."""
from exam import *
from scope04 import parent_records
from collections import defaultdict,Counter
from functools import lru_cache
def group(data,*keys):
    out=defaultdict(list)
    for r in data:out[tuple(r[k] for k in keys)].append(r)
    return out
def mean(v):
    a=[float(x) for x in v if x not in ("",None) and np.isfinite(float(x))]
    return float(np.mean(a)) if a else None
def avg(v,key):return mean(r[key] for r in v)
def model_parts(m):return ("LU",0) if m=="LU" else (m.rsplit("_",1)[0],int(m.split("_")[-1]))
def model(m):return model_parts(m)[0]
def region(t):return "ID" if t.split("_")[2] in ("S1","S2","S3") else "OOD"
@lru_cache(None)
def sample(tags,only_family=False):
    g=defaultdict(list);rng=np.random.default_rng(L["seed"])
    for i,t in enumerate(tags):g[t.split("_")[1] if only_family else tuple(t.split("_")[1:3])].append(i)
    return np.column_stack([rng.choice(x,(2000,len(x))) for x in g.values()])
def ci(m,only_family=False):
    tags=tuple(sorted(m))
    if not tags:return dict(n=0,value=None,lo=None,hi=None)
    v=np.array([m[t] for t in tags],float)
    k=sample(tags,only_family);lo,hi=np.quantile(v[k].mean(1),[.025,.975])
    ok=len(tags)>3 and np.any(k!=k[0])
    return dict(n=len(tags),value=v.mean(),lo=lo if ok else None,hi=hi if ok else None)
def grid_averages(r,ks):
    return {k:avg(r,k) for k in ks}
def common_difference(left,right):
    """Compute both means on the same completed state/load keys, even after a failure."""
    need(left.keys()==right.keys(),"paired state/load mismatch")
    keys=[k for k in left if left[k] is not None and right[k] is not None]
    if not keys:return None,0
    return mean(right[k] for k in keys)-mean(left[k] for k in keys),len(keys)
def load_count(keys):
    first=keys[0].keys()
    need(all(z.keys()==first for z in keys),"seed state/load mismatch")
    return len(first)
def publishing():
    fields=["E","u","N","R","equil","fixed_m","reaction","constitutive","energy_gap","peak_mm","FE_mm","critical_kN","FE_kN"]
    fields +=[prefix+q for q in Q for prefix in ("rmse_","rRMSE_","r2_")]
    parents=[];worst=defaultdict(list);cells=[];weak=[];nrows=0
    scores={};coverage=[]
    def lookup(r):return scores[r["panel"],r["tag"],r["model"]]
    for t in L["test"]+L["C"]:
        data,_=parent_records(t);bins=defaultdict(list);nrows+=len(data)
        for r in data:
            a=r["group"];m=r["model"]
            if a=="A":
                if "87" not in m:
                    bins["A",m].append(r)
                    bins["A24" if int(r["key"][-2:])<=24 else "A6",m].append(r)
                if r["scale"] in ("S3","S4","S5") and m.startswith("0aP_"):bins["B",m].append(r)
            if a=="C":
                name="C_new" if r["state"]=="H" else ("C_support" if r["state"]=="support" else "C_"+r["state"]+("_fixed" if "fixed" in r["key"] else "_follow"))
                bins[name,m].append(r)
            if a=="D" and "87" not in m:bins["D",m].append(r)
            if a=="E":
                bins[("E_region_" if r["state"].startswith("region") else "E_single_")+r["state"].split("_")[-1][0],m].append(r)
            if any(int(r["near_"+q]) for q in Q) or not int(r["valid"]):weak.append(r)
        for (table_name,m),values in bins.items():
            fam,sc=t.split("_")[1:3];valid=[v for v in values if int(v["valid"])]
            need(len({r["key"] for r in values})==len(values),"duplicate")
            scores[table_name,t,m]={(r["state"],r["key"]):float(r["E"]) if int(r["valid"]) else None for r in values}
            v=dict(panel=table_name,tag=t,family=fam,scale=sc,domain=region(t),model=m,
                  method=model(m),seed=model_parts(m)[1],cases=len(values),failed=len(values)-len(valid),
                  **grid_averages(valid,fields))
            for q in Q:
                for k in ("pass2_","pass99_","near_"):v[k+q]=sum(int(i[k+q]) for i in values)
            parents.append(v)
            worst[table_name,m].extend(sorted(valid,key=lambda w:-float(w["E"]))[:5])
    report=[];seeds=[];paired=[]
    for (panel,),tab in group(parents,"panel").items():
        for (m,),vals in group(tab,"model").items():
            for key in ["all","ID","OOD","S1","S2","S3","S4","S5","F1","C1","C2"]:
                v=[r for r in vals if key in ("all",r["scale"],r["domain"],r["family"])]
                if not v:continue
                seeds.append(dict(panel=panel,model=m,subset=key,parents=len(v),cases=sum(i["cases"] for i in v),
                      failed=sum(i["failed"] for i in v),**grid_averages(v,fields)))
            for (f,sc),v in group(vals,"family","scale").items():
                cells.append(dict(panel=panel,model=m,family=f,scale=sc,parents=len(v),cases=sum(i["cases"] for i in v),
                                   failed=sum(i["failed"] for i in v),**grid_averages(v,fields)))
        for subset in ("all","ID","OOD","S1","S2","S3","S4","S5","F1","C1","C2"):
            v=[r for r in tab if subset in ("all",r["scale"],r["domain"],r["family"])]
            if not v:continue
            for (a,),y in group(v,"method").items():
                by=group(y,"tag");cases=sum(load_count([lookup(r) for r in i]) for i in by.values())
                E={t:avg(r,"E") for (t,),r in by.items() if all(i["failed"]==0 for i in r)}
                record=dict(panel=panel,subset=subset,method=a,parents=len(by),loads=cases,executions=sum(r["cases"] for r in y),
                   failed=sum(r["failed"] for r in y),**ci(E,panel.startswith("E_region")),**grid_averages(y,fields),
                   parent_P95=np.quantile(list(E.values()),.95) if E else None)
                for q in Q:
                    for k in ("pass2_","pass99_","near_"):record[k+q]=sum(i[k+q] for i in y)
                report.append(record)
            for left,right in [("0aH_130","0aP_130"),("0aP_130","0bP_130"),("0bP_130","1aP_130"),("0bP_130","1bP_130"),
                ("0bH_130","0bP_130"),("0aP_130","recover"),("Classic_T20","Arm2_T20"),("Classic_eps6","Arm2_eps6"),("0aP_small87","0aP_mixed87"),("0aP_mixed87","0aP_130")]:
                x={(r["tag"],r["seed"]):r for r in v if r["method"]==left}
                if not x:continue
                differences=defaultdict(dict)
                counts=defaultdict(lambda:[0,0])
                for r in v:
                    if r["method"]!=right:continue
                    t=r["tag"];a=x.get((t,r["seed"]),x.get((t,0)))
                    need(a is not None,"unmatched parent/seed")
                    delta,used=common_difference(lookup(a),lookup(r))
                    seed=r["seed"];per_seed=differences[seed]
                    counts[seed][0]+=r["cases"];counts[seed][1]+=used
                    if used:per_seed[t]=delta
                if not differences:continue
                for seed,(expected,used) in counts.items():
                    coverage.append(dict(panel=panel,subset=subset,left=left,right=right,seed=seed,
                        expected=expected,common=used,excluded=expected-used))
                common=set.intersection(*[set(z) for z in differences.values()])
                differences["mean"]={t:mean([z[t] for z in differences.values()]) for t in common}
                for seed,a in differences.items():paired.append(dict(panel=panel,subset=subset,left=left,right=right,seed=seed,**ci(a,panel.startswith("E_region"))))
    def n(panel):return next(z["loads"] for z in report if z["method"]=="0aP_130" and z["panel"]==panel and z["subset"]=="all")
    need([n(p) for p in ["A","B","C_new","C_support","D"]]==[1200,780,9,9,40],"coverage")
    savecsv("tables/parent_scores.csv",parents)
    savecsv("tables/worst5.csv",[dict(panel=k[0],**v) for k,z in worst.items() for v in sorted(z,key=lambda w:-float(w["E"]))[:5]])
    if weak:savecsv("failures/near_or_failed.csv",weak)
    savecsv("review/paired_scope.csv",coverage)
    for name,values in (("ABCD",report),("by_seed",seeds),("cells",cells),("paired",paired)):
        savecsv("tables/"+name+".csv",values)
    for panel in "ABCDE":
        savecsv("tables/"+panel+".csv",[v for v in report if v["panel"].startswith(panel)])
    print("ABCD",nrows,len(report))
def increments():
    rs=[r for t in L["test"] for r in parent_records(t)[1]]
    for r in rs:
        r["method"],r["seed"]=model_parts(r["model"])
        r["group"]="region" if r["role"]=="region" else ("A" if r["mechanism"]=="A" else "MG")
    need(len(rs)==30*780*3,"pair scope")
    def describe(v):
        strong=[r for r in v if int(r["strong"])]
        weak=[r for r in v if not int(r["strong"])]
        ok=[r for r in strong if int(r["eligible"])]
        by=group(ok,"tag")
        return dict(total=len(v),strong=len(strong),valid=len(ok),failed=sum(1-int(r["eligible"]) for r in v),
           wins=sum(int(r["win"]) for r in v),weak_abs=avg(weak,"absolute"),
           **ci({t:avg(g,"relative") for (t,),g in by.items()},v[0]["group"]=="region"))
    slices=[]
    for keys in [("group","model","q"),("group","model","q","mechanism","case","role","scale")]:
        for k,v in group(rs,*keys).items():slices.append(dict(**dict(zip(keys,k)),**describe(v)))
    savecsv("tables/E_increment_seed.csv",slices)
    summ=[]
    for (panel,m,q),v in group(rs,"group","method","q").items():
        by=group(v,"seed");a=describe(v)
        a.update(panel=panel,method=m,q=q,seeds=len(by),independent_pairs=len(v)//len(by))
        summ.append(a)
    savecsv("tables/E_increment.csv",summ)
def directions():
    parent=[];fd=[];other=[];rank=[]
    for t in L["E"]:
        def readtab(name):return rows(O/"bars"/t/(name+".csv"))
        parent+=readtab("parents");fd+=readtab("fd");other+=readtab("other")
        rank.extend([dict(tag=t,**r) for r in rows(O/"directions"/t/"checks.csv")])
    for r in parent:r["method"]=model(r["model"])
    measures=("cos","ratio","scaled","relative","weak_abs","hop2_rel","hop3_rel")
    counts=("total","strong","strong_valid","negative","near","good90","precise","wins")
    def describe(v):
        return {**{k:sum(int(r[k]) for r in v) for k in counts},**grid_averages(v,measures),
                "negative_fraction":sum(int(r["negative"]) for r in v)/sum(int(r["strong_valid"]) for r in v)
                     if sum(int(r["strong_valid"]) for r in v) else None}
    seed=[]
    for keys in [("model","mode","d","q","role"),("model","mode","d","q","role","scale")]:
        for k,v in group(parent,*keys).items():seed.append(dict(**dict(zip(keys,k)),**describe(v)))
    savecsv("tables/E_direction_seed.csv",seed)
    allrows=[r for r in parent if r["role"]=="all"]
    dirs=[];inter=[]
    for (m,mech,d,q),v in group(allrows,"method","mode","d","q").items():
        sel=dict(method=m,mode=mech,d=d,q=q);by=group(v,"tag")
        z=describe(v);nst=len(group(v,"model"));need(z["total"]==26320*nst and len(by)==15,"direction coverage")
        dirs.append(dict(**sel,seeds=nst,points_per_seed=26320,**z))
        for k in ("cos","ratio","relative","scaled"):
            a={t:avg(g,k) for (t,),g in by.items() if all(i[k]!="" for i in g)}
            inter.append(dict(**sel,metric=k,**ci(a,True)))
    savecsv("tables/3-2.csv",dirs);savecsv("tables/E_intervals.csv",inter)
    failed=[i for i in fd if i["valid"]=="0"]
    if failed:savecsv("failures/FD.csv",failed)
    need(len(fd)==26*180*3,"FD count")
    savecsv("tables/FD.csv",[dict(model=m,q=q,checks=len(v),failed=sum(i["valid"]=="0" for i in v),
          primal=max(float(i["primal"]) for i in v),jvp=max([float(i["ad_vs_jvp"]) for i in v if i["ad_vs_jvp"]] or [0]),
          fine=max(float(i["fine"]) for i in v)) for (m,q),v in group(fd,"model","q").items()])
    savecsv("tables/E_other.csv",other)
    save("direction_report.json",dict(FD=len(fd),failed=len(failed),FE_failed=sum(i["model"]=="LU" for i in failed),
          max_rank_residual=max(float(i["residual"]) for i in rank),fallback=sum(int(i["fallback"]) for i in rank),
          min_den=min(float(i["den"]) for i in rank),blocks=len(rank),n=sum(int(i["end"])-int(i["start"]) for i in rank)))
    print(load("direction_report.json"))
if __name__=="__main__":
    if sys.argv[1]=="responses":publishing();increments()
    else:directions()
