"""Read the final training artifacts, check compressed scores and B.T @ Dk @ B separately."""
from aggregate import *
from metrics import weights
import train
def audit():
    st=now();tr=rows("training.csv");plan=read("plan.json");ids={j["id"] for j in plan["jobs"]}
    need(len(tr)==len(ids)==48 and ids=={r["id"] for r in tr},"jobs")
    lib=Library("dev");trainlib=Library("train");tags=read("cache/tags.json")
    need(list(trainlib.tags+lib.tags)==tags,"parent order")
    need(train.views()==plan["views"],"cohorts")
    for p,h in plan["orders"].items():
        need(sha(p)==h,p)
        n,seed=Path(p).stem.split("_")
        a=np.load(R/p)
        need(np.array_equal(a,train.order(int(seed),plan["views"][n],plan["cap"])),"sample order")
    stats=train.loadstats()
    histories=0;drift=0.;checks=[]
    for r in tr:
        rid=r["id"];history=rows("runs/"+rid+"/history.csv")
        best=min(history,key=lambda i:float(i["E"]));pt=int(r["beststep"])
        need(best["step"]==r["beststep"] and history[-1]["step"]==r["step"] and
             [int(i["step"]) for i in history]==list(range(100,int(r["step"])+1,100)),rid)
        need(all(int(i["step"])-int(i["beststep"])<1000 for i in history[:-1]) and
            (int(r["step"])==10000 or int(r["step"])-pt==1000),rid+" stopping rule")
        need(int(r["states"])==int(r["parents"])*(1 if r["regime"]=="H" else 7) and
             int(r["unique_cases"])==int(r["parents"])*(38 if r["regime"]=="H" else 50),rid+" coverage")
        histories+=len(history)
        for point in (pt,read("index.json")["common"]):
            W=weights(rid,point);v=train.validate(W,stats,plan["views"]["select"+r["selection"]])
            drift=max(drift,abs(v.mean()-float(history[point//100-1]["E"])))
        # At F=0 the predicted field and its Jacobian with respect to trainable weights vanish.
        # Unit-floor synthetic zero-label objective, explicit backpropagation.
        I=np.arange(2);Z={}
        for key,mat in stats.items():Z[key]=np.array(mat[:2])
        Z["z"]*=0
        for q in "UNTUVRAE":
            Z[q+"b"]*=0;Z[q+"c"]*=0;Z[q+"d"][:]=1e24
        l,pen,grad=train.gradients(W,Z,I,r['arm'])
        need(l==pen==0 and all((g==0).all() for g in grad),rid+" zero pullback")
    need(drift<1.e-11,"checkpoint")
    # Independently multiply sparse B and K for all 130-size arms. Use all states & loads.
    for t in lib.tags:
        x=lib.inputs(t);free=x["free"];c=x["fixed"]
        for s in ST:
            k=state(x,s);G=graph(x,k);keys=[a for a in KEYS if a.split("__")[0]==s]
            F=loads(x,keys)
            b,A,K=matrix(x,k=k)
            U=[];forces=[]
            for i in tr:
                if i["size"]!="130":continue
                W=weights(i["id"]);h=encode(W,code(G,F),G["g"])[0]
                U.append((h@W[2])@G["U"].T);forces.append(F)
            u=np.vstack(U);f=np.vstack(forces)
            (_,N,T),r=recover(x,k,f,u)
            Y=(A[:,free]@u.T).T-f
            check=dict(tag=t,state=s,fields=len(u),
                 N=rel(N,(b[:,free]@u.T).T*k,1).max(),R=rel(T,Y[:,c],2).max(),
                 equilibrium=(norm(r-Y[:,free],axis=1)/np.maximum(norm(f[:,free],axis=1),1e-12)).max())
            need(max(check[q] for q in ("N","R","equilibrium"))<1e-10,str(check))
            checks.append(check)
    table("endpoint.csv",checks)
    fail=[r for r in tr if r["truncated"]=="True"]
    if fail:table("failures/budget.csv",fail)
    dump("audit.json",dict(histories=histories,score_max_drift=drift,training_runs=len(tr),truncated=len(fail),
       updates=sum(int(i["step"]) for i in tr),exposures=sum(int(i["samples"]) for i in tr),
       zero_backward=len(tr),endpoint_fields=sum(c["fields"] for c in checks),
       endpoint_max={q:max(c[q] for c in checks) for q in ("N","R","equilibrium")},wall_s=now()-st,peak_MiB=memory()))
    print(read("audit.json"))
def paired():
    # One pair per parent after averaging 14 loads and, separately, the neural seeds.
    tags=Library("dev").tags;sample=boot(tags);data=[rows("pcg/"+t+".csv") for t in tags]
    records=[]
    for mode in ("T0","T2","T5","T10","T20","eps2","eps4","eps6"):
        for seed in ("11","29","47","mean"):
            for metric in ("it","total_s","E","residual"):
                pair=[]
                for d in data:
                    base=[r for r in d if r["mode"]==mode and r["seed"]=="0"]
                    arm=[r for r in d if r["mode"]==mode and r["seed"]!="0" and seed in ("mean",r["seed"])]
                    need(len(base)==14 and len(arm) in (14,42),"PCG cluster")
                    pair.append([avg([r[metric] for r in a]) for a in (base,arm)])
                a,b=np.array(pair).T;lo,hi=quant((b-a)[sample].mean(1))
                records.append(dict(mode=mode,seed=seed,metric=metric,classic=a.mean(),warm=b.mean(),
                                    warm_minus_classic=(b-a).mean(),lo=lo,hi=hi))
    table("iteration_paired.csv",records)
def intersection():
    data=rows("directions.csv");out=[]
    for q in Q:
        for step in (0,2,5,10,20):
            names=["PCG_"+s+"_"+str(step) for s in ("0","11","29","47")]
            groups=grouped([i for i in data if i["method"] in names and i["q"]==q and i["strong"]=="True"],["tag","mechanism"])
            need(all(len(v)==4 for v in groups.values()),"PCG direction keys")
            valid=[r for v in groups.values() if all(i["fd_pass"]=="True" and i["near_zero"]=="False" for i in v) for r in v]
            for m in names:
                selected=[r for r in valid if r["method"]==m]
                clusters=grouped(selected,["tag"])
                def mean_of(k):return avg([avg([r[k] for r in rs]) for rs in clusters.values()])
                out.append(dict(channel=q,step=step,method=m,all_directions=60,strong=len(groups),
                        common=len(selected),parents=len(clusters),cosine=mean_of("cosine"),ratio=mean_of("ratio"),
                        reverse=sum(float(r["cosine"])<0 for r in selected)))
    table("direction_common.csv",out)
if __name__=="__main__":audit();paired();intersection()
