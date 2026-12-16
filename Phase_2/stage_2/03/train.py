"""Seed-paired nonlinear structural gate with an exactly linear load branch. CPU FP64."""
from ops import *
from functools import lru_cache
import traceback, datetime
BATCH=16
CAP=10000
STEP=100
PATIENCE=10
LR=.001
LAMBDA={"1a":.01,"1b":.01}
ARMS=[("0a","H","130"),("0a","P","130"),("0b","H","130"),("0b","P","130")]+[
 (a,"P",n) for a in ("0a","0b") for n in ("25","50","100")]+[
 ("0a","P",n) for n in ("small87","mixed87")]+[(a,"P",n) for a in ("1a","1b") for n in ("25","130")]
SEEDS=[11,29,47]
def jobs():
    return [dict(arm=a,regime=r,size=n,seed=seed,id=f"{a}{r}_{n}_{seed}") for a,r,n in ARMS for seed in SEEDS]
def views():
    t=Library("train"); tags=read("cache/tags.json")
    v={str(n):list(Library("train",n=n).tags) for n in [25,50,100,130]}
    v["small87"]=list(Library("train",small=True).tags)
    v["mixed87"]=[k for k in t.tags if t.items[k]["rank"]<=87]
    v["select12"]=list(Library("dev",small=True).tags)
    v["select18"]=[k for k in Library("dev").tags if cohort(k)=="ID"]
    need(set(v["25"])<set(v["50"])<set(v["100"])<set(v["130"]),"nested")
    need(len(v["mixed87"])==len(v["small87"])==87 and len(v["select18"])==18 and len(v["select12"])==12,"sizes")
    need(len({t.split("_")[1]+"_"+t.split("_")[2] for t in v["25"]})==9,"cells")
    return {k:[tags.index(t) for t in vs] for k,vs in v.items()}
def order(seed,idx,steps):
    # Matching parent permutations. H uses the same healthy slots as P at all overlapping positions.
    rng=np.random.default_rng(seed)
    n=len(idx);cycles=int(np.ceil(BATCH*steps/(n*50)))
    p=np.argsort(rng.random((cycles,50,n)),axis=2)
    slots=np.argsort(rng.random((cycles,n,50)),axis=2)
    # Each parent sees all 50 slots exactly once per cycle.
    s=np.take_along_axis(slots.transpose(0,2,1),p,axis=2)
    base=np.asarray(idx)[p]*50
    h=np.where(s<38,s,rng.integers(0,38,size=s.shape))
    return np.stack([(base+q).ravel()[:steps*BATCH].reshape(steps,BATCH) for q in (h,s)]).astype("int32")
def loadstats():
    return {p.stem:np.load(p,mmap_mode="r") for p in (R/"cache").glob("*.npy")}
def ids(I):
    return (I//50)*7+np.maximum(0,1+(I%50-38)//2)
def items(A,I):
    return A["z"][I],A["g"][ids(I)]
def quadratic(A,I,j,name,x):
    # value_i=(c_i' M c_i -2 b_i' c_i + c0_i)/den_i
    m=A[name+"m"][j];b=A[name+"b"][I];d=A[name+"d"][I]
    v=np.einsum("bij,bj->bi",m,x)
    val=(((v-2*b)*x).sum(1)+A[name+"c"][I])*d
    return val,(v-b)*(2*d[:,None])
def gradients(W,A,I,arm):
    j=ids(I);z,g=items(A,I);h,y,t=encode(W,z,g)
    X=[h@w for w in W[2:]]; direct=arm=="0a"
    dx=[np.zeros_like(x) for x in X];loss=0.;pen=0.
    for i,q in enumerate("UNT" if direct else "UVR"):
        n=i if direct else 0
        l,grad=quadratic(A,I,j,q,X[n])
        dx[n]+=grad/(3*len(I));loss+=l.mean()/3
    if arm in LAMBDA:
        l,grad=quadratic(A,I,j,"A" if arm=="1a" else "E",X[0])
        pen=l.mean();dx[0]+=grad*(LAMBDA[arm]/len(I));loss+=LAMBDA[arm]*pen
    dh=sum(d@w.T for w,d in zip(W[2:],dx))
    return loss,pen,[z.T@(dh*(1+t)),g.T@(dh*y*(1-t*t))]+[h.T@v for v in dx]
class Adam:
    def __init__(self,W):
        self.W=W;self.i=0
        self.m=[np.zeros_like(w) for w in W];self.v=[v.copy() for v in self.m]
    def step(self,A,I,arm):
        l,p,grad=gradients(self.W,A,I,arm)
        self.i+=1
        alpha=LR/(1-.9**self.i);beta=1/np.sqrt(1-.999**self.i)
        for w,m,v,d in zip(self.W,self.m,self.v,grad):
            m*=.9;m+=.1*d;v*=.999;v+=.001*d*d
            w-=alpha*m/(np.sqrt(v)*beta+1e-8)
        return l,p,np.sqrt(sum((d*d).sum() for d in grad))
def validate(W,A,idx):
    # 30 distinct synthetic combinations for each parent, no additional vote for direct C06.
    I=(np.array(idx)[:,None]*50+np.arange(8,38)).ravel()
    z,g=items(A,I);h=encode(W,z,g)[0];out=[]
    for i,q in enumerate("UNT" if len(W)>3 else "UVR"):
        X=h@W[2+i if len(W)>3 else 2]
        M=A[q+"m"][np.asarray(idx)*7]
        v=X.reshape(len(idx),30,-1)@M
        a=(((v.reshape(X.shape)-2*A[q+"b"][I])*X).sum(1)+A[q+"c"][I])*A[q+"d"][I]
        need(a.min()>-1e-9 and np.isfinite(a).all(),"validation")
        out.append(np.sqrt(np.maximum(a,0)).reshape(len(idx),30).mean(1))
    return np.stack(out,axis=1)
def probe():
    A=loadstats();v=views();lib=Library("train");t=lib.tags[0];x=lib.inputs(t);y=lib.targets(t)
    G=graph(x,state(x,"H"));o=order(11,v["130"],105)
    result=[];checks=[]
    for arm,r in (("0a","H"),("0a","P"),("0b","H"),("0b","P"),("1a","P"),("1b","P")):
        W=init(11,G,arm!="0a");opt=Adam(W);idx=0 if r=="H" else 1
        I=np.array([13,39,44] if idx else [13,0,4])
        l,p,grad=gradients(W,A,I,arm)
        # Independent raw-array path, endpoint recovery, loss and centered optimizer gradient.
        ls=[]
        for i in I:
            key=S[i];s=key.split("__")[0];k=state(x,s);F=loads(x,[key]);Y=target(y,[key])
            P=predict(graph(x,k),W,F,x,k)
            L=np.mean([rel(a,b,j)**2 for j,(a,b) in enumerate(zip(P,Y))])
            _,res=recover(x,k,F,P[0]);ff=F[:,x["free"]]
            if arm=="1a": L+=LAMBDA[arm]*(norm(res)/norm(ff))**2
            if arm=="1b": L+=LAMBDA[arm]*.5*np.sum(P[0]*(res-ff))/(norm(ff)**2*np.ptp(x["xyz_m"],0)[:2].max()/np.mean(x["E_Pa"]*x["area_m2"]))
            ls.append(L)
        rng=np.random.default_rng(41)
        direction=[rng.normal(size=w.shape) for w in W]
        dg=sum((a*b).sum() for a,b in zip(grad,direction))
        fd=[gradients([w+h*d for w,d in zip(W,direction)],A,I,arm)[0] for h in (1e-7,-1e-7)]
        err=abs((fd[0]-fd[1])/2e-7-dg)/max(abs(dg),1e-10)
        e=abs(l-np.mean(ls))/max(abs(l),1.e-12)
        need(e<1e-11 and err<1e-5,(arm,e,err))
        checks.append(dict(arm=arm,regime=r,objective_relative=e,weight_direction_relative=err))
        for ids_ in o[idx,:5]: opt.step(A,ids_,arm)
        timings=[]
        for ids_ in o[idx,5:]:
            start=now();opt.step(A,ids_,arm);timings.append(now()-start)
        start=now();validate(W,A,v["select18"]);dt=now()-start
        result.append(dict(arm=arm,regime=r,warmup=5,steps=100,step_ms=1000*np.mean(timings),
                      p95_ms=1000*np.quantile(timings,.95),validation_ms=1000*dt,peak_MiB=memory(),count=sum(w.size for w in W)))
    table("probe.csv",result);table("algebra.csv",checks);print(result,flush=True)
def lock():
    need(not (R/"plan.json").exists(),"already locked")
    v=views();orders={}
    for seed in SEEDS:
        for n in ("25","50","100","130","small87","mixed87"):
            p=f"orders/{n}_{seed}.npy"
            np.save(make(p),order(seed,v[n],CAP));orders[p]=sha(p)
    config=dict(time=datetime.datetime.now().astimezone().isoformat(),schedule=51,training=len(jobs()),
       Arm2="reuse 130 0bP per seed, no additional optimizer",primary="0bP 100 -> 130",jobs=jobs(),
       validation="arithmetic mean of relative L2 over u,N,R, 30 H combinations, equal parents; earliest strict minimum",
       selection="small87 and mixed87 use select12, all others select18; S4/S5 excluded",
       batch=BATCH,cap=CAP,validate_every=STEP,patience=PATIENCE,common="last checkpoint shared by all runs",
       truncated="at cap and final validation below previous validation or best at cap",
       loss="mean squared relative u,N,R totals; P covers 38 healthy plus 12 MG, H uses only 38 healthy",
       penalty=LAMBDA,optimizer=dict(name="Adam",lr=LR,beta=[.9,.999],eps=1e-8,clip=None),
       precision="float64",width=WIDTH,views=v,orders=orders,slots=S,floors=FLOOR,thresholds=TAU,
       pcg=dict(steps=[0,2,5,10,20],tolerances=[.01,.0001,.000001],maxiter=2000,precision="FP64",
                preconditioner="Jacobi",scope="all 30 dev H C06,W+X and 12 paired slots",
                tangent="all 30 dev, first upper chord at d=0, M/G C06, applied increment 0.10 for strength",
                timing="paired CPU, separate tolerance restarts; 20 warm repeats per scale, first F1 C06"),
       boot=dict(n=2000,seed=2403,strata="family x scale, paired parent clusters"),
       versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,threads=1,
                     device="i7-12700H CPU",workers=3),
       code={p:sha(p) for p in ["ops.py","train.py","prepare.py","protocol.md","probe.csv","algebra.csv","cache/tags.json"]},
       inputs={p.name:sha(p) for p in (R/"cache").glob("*.npy")})
    dump("plan.json",config);print(config["time"],sha("plan.json"))
def runone(job,A,G,plan):
    rid=job["id"];arm=job["arm"];n=job["size"];seed=job["seed"]
    path="runs/"+rid+"/"
    if (R/path/"done.json").exists():return
    begin=now();cpu=time.process_time()
    v=plan["views"];idx=v["select12" if n.endswith("87") else "select18"]
    p=f"orders/{n}_{seed}.npy";need(sha(p)==plan["orders"][p],p)
    o=np.load(R/p)[int(job["regime"]=="P")]
    W=init(seed,G,arm!="0a");opt=Adam(W)
    need(np.isin(o//50,v[n]).all() and (job["regime"]=="P" or (o%50<38).all()),rid)
    history=[];weights=[];best=np.inf;beststep=0;stats=[];train_s=val_s=0.
    start=now()
    for it,I in enumerate(o,1):
        stats.append(opt.step(A,I,arm))
        if it%STEP:continue
        train_s+=now()-start;start=now()
        values=validate(W,A,idx);score=values.mean()
        val_s+=now()-start
        if score<best:best=score;beststep=it
        a=np.array(stats);need(np.isfinite(a).all(),rid)
        history.append(dict(step=it,objective=a[:,0].mean(),raw_penalty=a[:,1].mean(),grad_norm=a[:,2].mean(),
                    E=score,u=values[:,0].mean(),N=values[:,1].mean(),R=values[:,2].mean(),beststep=beststep))
        weights.append([w.copy() for w in W]);stats=[]
        if it-beststep>=PATIENCE*STEP:break
        start=now()
    table(path+"history.csv",history)
    np.savez(make(path+"weights.npz"),**{f"w{j}":np.stack(vs) for j,vs in enumerate(zip(*weights))})
    np.savez(make(path+"optimizer.npz"),step=it,**{f"m{i}":m for i,m in enumerate(opt.m)},**{f"v{i}":m for i,m in enumerate(opt.v)})
    seen=o[:it].ravel()
    result=dict(**job,plan=sha("plan.json"),step=it,beststep=beststep,E=best,
        truncated=it==CAP and (beststep==CAP or score<history[-2]["E"]),parents=len(np.unique(seen//50)),
        samples=len(seen),healthy=int((seen%50<38).sum()),damaged=int((seen%50>=38).sum()),
        states=len(np.unique(ids(seen))),unique_cases=len(np.unique(seen)),selection=len(idx),
        train_s=train_s,validation_s=val_s,cpu_s=time.process_time()-cpu,wall_s=now()-begin,peak_MiB=memory(),
        weights_sha=sha(path+"weights.npz"),order=p)
    dump(path+"done.json",result)
    print(rid,it,beststep,round(best,6),round(result["wall_s"],2),flush=True)
def worker(seed,phase):
    plan=read("plan.json")
    need(all(sha(k)==h for k,h in plan["code"].items()),"training code")
    need(all(sha("cache/"+k)==h for k,h in plan["inputs"].items()),"cache")
    A=loadstats();lib=Library("train");x=lib.inputs(lib.tags[0]);G=graph(x,state(x,"H"))
    for job in plan["jobs"]:
        if job["seed"]==seed and job["arm"].startswith(phase):
            try:runone(job,A,G,plan)
            except Exception:
                make("failures/"+job["id"]+".log").write_text(traceback.format_exc(),encoding="utf8")
                raise
if __name__=="__main__":
    if sys.argv[1]=="probe":probe()
    elif sys.argv[1]=="lock":lock()
    else:worker(int(sys.argv[1]),sys.argv[2])
