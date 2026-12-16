"""Locked roster, joins, checkpoints and the input-only predictor. No access to 02/sealed."""
from freeze import *
from ops import *
from freeze import S
import ops,metrics,pcg,train,io
from functools import lru_cache
L=read(O/"lock.json")
def file(p):
    p=O/p;p.parent.mkdir(exist_ok=True,parents=True);return p
def putz(p,values):
    p=file(p);tmp=p.with_suffix(".part")
    with tmp.open("wb") as f:np.savez(f,**values)
    tmp.replace(p)
def unpack(p):
    with np.load(O/p,allow_pickle=False) as a:return dict(a)
def save(p,obj):dump(file(p),obj)
def savecsv(p,data):table(file(p),data)
def load(p):return read(O/p)
def digest(p):return sha(O/p)
def lockcheck():
    need(sha(S/"seal.json")==L["source03"] and sha(B2/"seal.json")==L["source02"],"seals")
    need(np.array_equal(combos(),L["combos"]) and all(sha(S/k)==v for k,v in L["code03"].items()),"code drift")
    need(all(sha(S/"runs"/rid/"weights.npz")==r["sha"] for rid,r in L["selection"].items()),"weights")
def replay():
    lockcheck()
    A=train.loadstats();lib=Library("train");x=lib.inputs(lib.tags[0]);G=graph(x,state(x,"H"))
    log=[];params={}
    for rid,row in L["selection"].items():
        model,n,seed=rid.split("_");arm=model[:2]
        w=init(int(seed),G,arm!="0a");opt=train.Adam(w)
        seq=np.load(S/row["order"])[int(model[-1]=="P")]
        for i,j in enumerate(seq[:100],1):
            opt.step(A,j,arm)
            if i==2:params.update({rid+"_"+str(t):v.copy() for t,v in enumerate(w)})
        err=max(np.max(abs(a-b)) for a,b in zip(w,metrics.weights(rid,100)))
        need(err<=1.e-12,"step replay "+rid)
        log.append(dict(id=rid,anchor100=err,second=2,validation2=200,best=row["best"],last=row["last"]))
    putz("second.npz",params);savecsv("checkpoints.csv",log)
@lru_cache(None)
def weights4(rid,step):
    if step==2:
        with np.load(O/"second.npz") as a:return [a[rid+"_"+str(t)] for t in range(5 if rid.startswith("0a") else 3)]
    return metrics.weights(rid,step)
MAIN=[rid for rid in L["selection"] if "_130_" in rid]
EXTRA=[rid for rid in L["selection"] if rid not in MAIN]
SEEDS=(11,29,47)
IDS=(0,*SEEDS)
def hard(seed):return "recover_"+str(seed)
def pc(mode,seed):return ("Classic" if seed==0 else "Arm2")+"_"+mode+"_"+str(seed)
def netid(seed):return "0bP_130_"+str(seed)
def wbest(rid):return weights4(rid,L["selection"][rid]["best"])
def paths(tag):
    if tag in L["C"]:return ["main","table_C"]
    if tag.startswith("dev"):return ["main"]
    return ["main","control","table_D"]+(["region"] if tag in L["E"] else [])
def expected(tag,scope):
    if scope=="main":return KEYS
    if scope in ("control","region"):
        pre=["A1","A2","A3"] if scope=="control" else ["region_M","region_G"]
        return [p+"__"+tail for p in pre for tail in ("direct_combo__C06","basis__W+X")]
    v=["H__ood_direct__point_Z"]
    if scope=="table_C":
        v.append("support__direct_combo__C06")
        if "_F1_" not in tag:v.extend(a+"__"+b for a in ("rise095","rise105") for b in ("direct_combo__C06","probe__fixed_C06"))
    return v
def groups(tag):
    if tag in L["C"]:return {"support":["support__direct_combo__C06"],"H":["H__ood_direct__point_Z"],**(
       {} if "_F1_" in tag else {a:[a+"__direct_combo__C06",a+"__probe__fixed_C06"] for a in ("rise095","rise105")})}
    keys=sum((expected(tag,s) for s in paths(tag)),[])
    return {s:[k for k in keys if k.split("__")[0]==s] for s in dict.fromkeys(k.split("__")[0] for k in keys)}
def candidate(x,s):
    if s in ("support","rise095","rise105"):
        a={k.split("__",1)[1]:v for k,v in x.items() if k.startswith(s+"__")}
        a["H__A"]=a["A"];a["H__E"]=a["E"]
        return a,state(a,"H")
    return x,state(x,s)
def methods(tag,s):
    ids=MAIN+(EXTRA if s=="H" and tag.startswith("test") and tag.split("_")[2] in ("S3","S4","S5") else [])
    return ids
def roster(tag,s):
    actual=[];best=[]
    for rid in methods(tag,s):
        spec=L["selection"][rid]
        for step in sorted({2,200,spec["best"],spec["last"]}):actual.append(f"{rid}@{step}")
        best.append(f"{rid}@{spec['best']}")
    others=["LU"]+[hard(i) for i in SEEDS]+[pc(m,i) for m in ("T20","eps6") for i in IDS]
    return actual+others,best+others
def bench_key(ident):return ident.split("@")[0]
def infer(tag,s,x):
    keys=groups(tag)[s];a,k=candidate(x,s);F=loads(x,keys);G=graph(a,k)
    actual,chosen=roster(tag,s)
    b,A,K=matrix(a,k=k);Dg=1/K.diagonal()
    lu=splu(K.tocsc());U=lu.solve(F[:,a["free"]].T.copy()).T
    data={"LU":recover(a,k,F,U)[0]}
    for rid in methods(tag,s):
        spec=L["selection"][rid]
        for step in sorted({2,200,spec["best"],spec["last"]}):
            yh=predict(G,weights4(rid,step),F,a,k)
            data[rid+"@"+str(step)]=yh
            if rid.startswith("0aP_130_") and step==spec["best"]:
                data[hard(rid.split("_")[-1])]=recover(a,k,F,yh[0])[0]
    it=np.zeros((len(actual),len(keys)),np.int32);res=np.zeros_like(it,float);ok=np.ones_like(it,bool)
    for seed in IDS:
        if seed:
            rid=netid(seed);start=data[rid+"@"+str(L["selection"][rid]["best"])][0]
        else:start=U*0
        for mode in ("T20","eps6"):
            label=pc(mode,seed);ii=actual.index(label);Y=[]
            for j,f in enumerate(F[:,a["free"]]):
                v,count,e,passed,_=pcg.pcg(K,Dg,f,start[j],*( (1.e-12,20) if mode=="T20" else (1.e-6,2000)))
                it[ii,j]=count;res[ii,j]=e;ok[ii,j]=passed or mode=="T20";Y.append(v)
            data[label]=recover(a,k,F,np.stack(Y))[0]
    return dict(tag=np.array(tag),s=np.array(s),models=np.array(actual),keys=np.array(keys),
                forces=np.array([hashlib.sha256(r.tobytes()).hexdigest() for r in F]),it=it,res=res,ok=ok,
                **{q:np.stack([data[m][j] for m in actual]) for j,q in enumerate(Q)})
def residual_match(stored,measured):
    # Match the independent bar-end residual to the sparse PCG run (03/pcg.py).
    # A close numerical value must also give the same stopping decision.
    return (np.isfinite(stored) & np.isfinite(measured) & (stored>=0) & (measured>=0)
            & (np.abs(stored-measured)<1.e-9) & ((stored<=1.e-6)==(measured<=1.e-6)))
def check(tag,s,x,r,*,for_scoring=False):
    keys=groups(tag)[s];models=roster(tag,s)[0];a,k=candidate(x,s)
    need(str(r["tag"])==tag and str(r["s"])==s,"wrong state")
    need(list(r["keys"])==keys and list(r["models"])==models,"wrong key")
    F=loads(x,keys)
    need([hashlib.sha256(v.tobytes()).hexdigest() for v in F]==list(r["forces"]),"force key")
    axes=(len(models),len(keys))
    for q,n in zip(Q,[len(a["free"]),len(k),len(a["fixed"])]):
        need(r[q].shape==axes+(n,),"missing row")
        need(np.isfinite(r[q]).all(),"nonfinite")
    for field in ("it","ok","res"):need(r[field].shape==axes,"missing status")
    need(r["ok"].dtype==np.bool_,"status type")
    consistent=np.ones(axes,dtype=bool)
    den=np.maximum(norm(F[:,a["free"]],axis=1),1.e-12)
    for i,m in enumerate(models):
        if "_eps6_" not in m:continue
        _,imbalance=recover(a,k,F,r["u"][i])
        measured=norm(imbalance,axis=1)/den
        stored=r["res"][i]
        consistent[i]=residual_match(stored,measured)&(r["ok"][i]==(stored<=1.e-6))
    if for_scoring:return consistent
    need(consistent.all(),"residual")
    return True
def receipt(path,stamp):
    need(path.exists() and stamp.exists(),"interrupted")
    need(sha(path)==read(stamp)["sha256"],"digest")
def prod(tag):
    start=now();x=unpack("inputs/"+tag+".npz")
    out=[]
    for s in groups(tag):
        p=file(f"predictions/{tag}/{s}.npz");stamp=p.with_suffix(".json")
        if not stamp.exists():
            result=infer(tag,s,x);check(tag,s,x,result)
            putz(p,result);save(stamp,dict(tag=tag,state=s,sha256=sha(p),input=digest("inputs/"+tag+".npz"),lock=digest("lock.json")))
            del result
        receipt(p,stamp);out.append(str(p.relative_to(O)))
    save("logs/predict/"+tag+".json",dict(wall=now()-start,peak=memory(),files=out))
    return tag
def devcheck():
    replay()
    tag="dev_F1_S2_01";v=Library("dev");x=v.inputs(tag);s="H";r=infer(tag,s,x)
    p=file("dev/mock.npz");j=p.with_suffix(".json")
    putz(p,r);save(j,dict(sha256=sha(p)));receipt(p,j);r=unpack(p);check(tag,s,x,r)
    T=target(v.targets(tag),groups(tag)[s]);i=list(r["models"]).index("LU")
    err=max(rel(r[q][i],T[t],t).max() for t,q in enumerate(Q))
    need(err<1e-10,"dev LU")
    failures=[]
    for code,fn in [("wrong key",lambda:check(tag,s,x,dict(r,keys=r["keys"][::-1]))),
                    ("missing row",lambda:check(tag,s,x,dict(r,u=r["u"][:,:-1]))),
                    ("interrupted",lambda:receipt(p,j.with_suffix(".absent"))),
                    ("nonfinite",lambda:check(tag,s,x,dict(r,N=np.full_like(r["N"],np.nan)))),
                    ("wrong state",lambda:check(tag,s,x,dict(r,s="M1")))]:
        try:fn()
        except ValueError as e:need(str(e)==code,code);failures.append(code)
        else:raise AssertionError(code)
    save("dev/guards.json",dict(normal=err,rejected=failures,lock=digest("lock.json")));print(err,failures)
if __name__=="__main__":devcheck()
