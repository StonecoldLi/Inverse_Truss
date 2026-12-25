"""Aggregate locked outcomes. Unit of paired sampling = exposed parent graph."""
from collections import defaultdict
import itertools
COUNTS="truth_n pre_hit alarm no_alarm refusal failed over_budget any_wrong wrong_rods miss_list sent recovered top_hit unique_hit published missing interval_valid empty_ci covered".split()
VALS="error l1 zero_l1 width width_correct".split()
SCOPES=("healthy","primary","strong","pair")
ARMS=(("raw","mc"),("raw","union"),("proj","mc"),("proj","union"))
def div(x,y):return x/y if y else ""
def metrics(a):
    N=len(a)
    d={k:sum(v[k] for v in a) for k in COUNTS}
    def avg(k):
        arr=[v[k] for v in a if v[k]!=""]
        return div(sum(arr),len(arr))
    single=a[0]["scope"] in ("primary","strong")
    damage=a[0]["scope"]!="healthy"
    d.update(alarm_rate=d["alarm"]/N,pre_rate=d["pre_hit"]/N if damage else "",
             top_rate=d["top_hit"]/N if damage else "",top_given_alarm=div(d["top_hit"],d["alarm"]) if damage else "",
             unique_rate=d["unique_hit"]/N if single else "",rod_recall=div(d["recovered"],d["truth_n"]),
             release_rate=d["published"]/N,conditional_mae=avg("error"),mean_l1=avg("l1"),
             constant_zero=avg("zero_l1"),ci_coverage_correct=div(d["covered"],d["unique_hit"]),
             ci_coverage_all=d["covered"]/N if single else "",mean_width=avg("width"),
             mean_width_correct=avg("width_correct"),diagnostic_only=int(a[0]["scenario"]!="base" or a[0]["scope"]=="pair"))
    return d

def dimensions():
    groups=[("all","all",G)]
    for name,values in [("family",("C1","C2","F1")),("scale",("S1","S2","S3","S4","S5")),("design",("0","1"))]:
        for value in values:groups.append((name,value,[g for g in G if split[g][name]==value]))
    return groups+[("graph",str(g),[g]) for g in G]
def conf(x):
    lo,hi=np.quantile(x,[.025,.975])
    return float(lo),float(hi)
def by_dim():
    rng=np.random.Generator(np.random.PCG64(2026122302))
    D=dimensions()
    for level,value,gs in D:
        l=len(gs)
        if l<3:
            yield level,value,gs,None
            continue
        ix=rng.integers(0,l,size=(10000,l))
        counts=np.zeros((10000,l))
        np.add.at(counts,(np.arange(10000)[:,None],ix),1./l)
        yield level,value,gs,counts

def sum_cases():
    cells=defaultdict(list)
    for r in rows(W/"scored.csv"):
        for k in COUNTS+["g","row"]:r[k]=int(r[k])
        for k in VALS:
            if r[k]!="":r[k]=float(r[k])
        cells[r["noise"],r["scenario"],r["scope"],r["projection"],r["line"],r["g"]].append(r)
    for a in cells.values():a.sort(key=lambda v:v["row"])
    transfers=[]
    pairs=[]
    strata=[]
    for level,value,gs,counts in by_dim():
        for n,s,scope in itertools.product(cfg["noise"],cfg["stress"],SCOPES):
            base=dict(level=level,value=value,parents=len(gs),noise=n,scenario=s,scope=scope)
            arrays=[]
            draws=[]
            allkeys=None
            for pr,line in ARMS:
                parts=[cells[n,s,scope,pr,line,g] for g in gs]
                assert all(len(a)==(4 if scope=="pair" else 12) for a in parts)
                a=list(itertools.chain.from_iterable(parts))
                keys=[(v["g"],v["row"]) for v in a]
                if allkeys is None:allkeys=keys
                assert keys==allkeys
                head=dict(**base,projection=pr,line=line,n=len(a))
                extra={}
                cols=["alarm","top_hit","unique_hit","pre_hit","published","l1"]
                values=np.array([[v[k] for k in cols] for v in a],float)
                arrays.append(values)
                sims=counts@values.reshape(len(gs),-1,len(cols)).mean(axis=1) if counts is not None else None
                draws.append(sims)
                for j,k in enumerate(cols):
                    defined=(k!="unique_hit" or scope in ("primary","strong")) and (k not in ("top_hit","pre_hit") or scope!="healthy")
                    lo,hi=conf(sims[:,j]) if defined and counts is not None else ("","")
                    extra[k+"_lo"],extra[k+"_hi"]=lo,hi
                transfers.append(dict(**head,**metrics(a),**extra))
                if level=="all" and scope in ("primary","strong"):
                    for k in ("role","d","force_bin","signal_bin"):
                        for val in sorted(set(v[k] for v in a)):
                            part=[v for v in a if v[k]==val]
                            strata.append(dict(noise=n,scenario=s,scope=scope,projection=pr,line=line,stratum=k,
                                    value=val,n=len(part),parents=len({v["g"] for v in part}),**metrics(part)))
            for i,j in ((0,1),(2,3),(2,0),(3,1),(0,3),(1,2)):
                for t in (0,1,2):
                    if t and scope=="healthy" or t==2 and scope=="pair":continue
                    diff=arrays[i][:,t]-arrays[j][:,t]
                    lo,hi=conf(draws[i][:,t]-draws[j][:,t]) if counts is not None else ("","")
                    pairs.append(dict(**base,metric=cols[t],A="/".join(ARMS[i]),B="/".join(ARMS[j]),
                         n=len(diff),added=int((diff>0).sum()),lost=int((diff<0).sum()),A_minus_B=diff.mean(),lo=lo,hi=hi))
    csvout(W/"transfer.csv",transfers)
    csvout(W/"paired.csv",pairs)
    csvout(W/"strata.csv",strata)
    print("transfer, pairs, strata",len(transfers),len(pairs),len(strata),flush=True)

def sum_null():
    z=rows(W/"null_check.csv")
    out=[]
    for level,value,gs in dimensions():
        for n,(pr,line) in itertools.product(cfg["noise"],ARMS):
            a=[v for v in z if int(v["g"]) in gs and (v["noise"],v["projection"],v["line"])==(n,pr,line)]
            assert len(a)==len(gs)
            den=sum(int(v["n"]) for v in a)
            k=sum(int(v["alarms"]) for v in a)
            se=np.sqrt(sum(float(v["se"])**2 for v in a))/len(gs)
            rates=[float(v["rate"]) for v in a]
            out.append(dict(level=level,value=value,parents=len(gs),noise=n,projection=pr,line=line,
                n=den,alarms=k,rate=k/den,se_of_mean=se,minimum=min(rates),maximum=max(rates),
                above_05=sum(r>.05 for r in rates),wilson_excludes_05=sum(not float(v["lo"])<=.05<=float(v["hi"]) for v in a)))
    csvout(W/"null_summary.csv",out)
def cost():
    data=rows(W/"online.csv")
    out=[]
    for n,(pr,line),s in itertools.product(cfg["noise"],ARMS,["all"]+cfg["stress"]):
        a=[r for r in data if (r["noise"],r["projection"],r["line"])==(n,pr,line) and s in ("all",r["scenario"])]
        ms=[float(r["ms"]) for r in a]
        out.append(dict(noise=n,projection=pr,line=line,scenario=s,rows=len(a),median_ms=np.median(ms),
                  p95_ms=np.quantile(ms,.95),total_s=sum(ms)/1000,candidate_fits=sum(int(r["candidate_fits"]) for r in a)))
    csvout(W/"online_summary.csv",out)
def main():
    assert submitted
    sum_cases()
    sum_null()
    cost()
