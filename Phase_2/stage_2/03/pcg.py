"""CPU FP64, Jacobi. Each requested tolerance is a new run. No reference label enters a solve."""
from metrics import *
import traceback
STEPS=(0,2,5,10,20)
TOLS=(1.e-2,1.e-4,1.e-6)
SEEDS=(11,29,47)
def init_u(x,k,F,W):
    t=now()
    if W is None:return np.zeros(len(x["free"])),0.,now()-t
    G=graph(x,k,False);tg=now()
    h=encode(W,code(G,F[None]),G["g"])[0]
    u=((h@W[2])@G["U"].T)[0]
    return u,tg-t,now()-tg

def pcg(K,D,b,u0,tol,limit=2000):
    u=u0.copy()
    den=max(norm(b),1.e-12)
    if not b.any():return np.zeros_like(u),0,0.,True,0.
    r=b-K@u; relr=norm(r)/den
    if relr<=tol:return u,0,relr,True,0.
    z=D*r;p=z.copy();rz=r@z;low=np.inf
    for it in range(1,limit+1):
        Ap=K@p;curv=p@Ap
        if not (np.isfinite(curv) and curv>0 and rz>0):raise ArithmeticError(("pKp",it,curv,rz))
        low=min(low,curv)
        a=rz/curv;u+=a*p;r-=a*Ap
        relr=norm(b-K@u)/den
        if relr<=tol:return u,it,relr,True,low
        z=D*r;new=r@z;p=z+(new/rz)*p;rz=new
    return u,limit,relr,False,low

def solve(x,s,F,W,criterion,ready=None):
    start=now()
    if ready is None:
        k=state(x,s);K=matrix(x,k=k)[2];d=K.diagonal()
        need(np.all(d>0),"Jacobi");Dg=1/d
    else:k,K,Dg=ready
    b=F[x["free"]];ta=now()
    u,g,net=init_u(x,k,F,W);ti=now()
    if isinstance(criterion,int):
        out,it,r,passed,low=pcg(K,Dg,b,u,1e-12,criterion)
        status="early" if passed else "fixed"
    else:
        out,it,r,passed,low=pcg(K,Dg,b,u,criterion)
        status="converged" if passed else "limit"
    tc=now();Y,err=recover(x,k,F[None],out[None]);end=now()
    check=norm(err)/max(norm(b),1.e-12)
    need(abs(check-r)<1.e-9 and np.isfinite(r),"endpoint")
    return Y,dict(it=it,residual=r,pKp_min=low if it else None,status=status,
            assembly_s=ta-start,graph_s=g,init_s=net,transfer_s=0.,iteration_s=tc-ti,
            recovery_s=end-tc,total_s=end-start)
def fixture():
    K=sp.diags([1.,2.],format="csr");d=np.ones(2);u=np.zeros(2)
    a,b=map(lambda x:pcg(K,d,x,u,1e-12,1),np.eye(2))
    c=pcg(K,d,np.ones(2),u,1e-12,1)
    need(np.allclose(a[0]+b[0],[1,.5]) and np.allclose(c[0],[2/3]*2) and not c[3],"additivity")
    need(pcg(K,d,np.zeros(2),np.ones(2),1e-6)[1]==0 and pcg(K,d,np.ones(2),np.array([1.,.5]),1e-6)[1]==0,"early")
    try:pcg(-K,d,np.ones(2),u,1e-6)
    except ArithmeticError:pass
    else:raise AssertionError("curvature")
    dump("pcg_controls.json",dict(separate=a[0]+b[0],together=c[0],zero=True,early=True,curvature_rejected=True))
def labels(tol):
    return ("T"+str(tol)) if isinstance(tol,int) else "eps"+str(int(-np.log10(tol)))

def pair_indices(keys,mode,status):
    """One graph, method, seed and stopping rule. Match the full load suffix, not row order."""
    pos={k:i for i,k in enumerate(keys)}
    need(len(keys)==len(pos)==len(status) and set(keys)=={HD,H[2],*D},"PCG pair keys")
    di=np.array([pos[k] for k in D])
    hi=np.array([pos["H__"+k.split("__",1)[1]] for k in D])
    if mode in {labels(t) for t in TOLS}:
        ok=np.asarray(status)=="converged"
        return hi,di,ok[hi]&ok[di]
    need(mode in {labels(t) for t in STEPS},"PCG mode")
    return hi,di,None

def paired_increment(keys,mode,cost,P,Y):
    hi,di,eligible=pair_indices(keys,mode,[r["status"] for r in cost])
    delta=increment(take(P,hi),take(P,di),take(Y,hi),take(Y,di),eligible=eligible)
    return {i:{k:v[j] for k,v in delta.items()} for j,i in enumerate(di)}

def rescore_pairs(records,*,verify=False):
    """Rebuild tolerance wins from raw errors and both statuses, even with legacy CSV flags."""
    groups={}
    for r in records:
        key=(r["tag"],r["method"],str(r["seed"]),r["mode"])
        groups.setdefault(key,[]).append(r)
    for group,rs in groups.items():
        _,di,eligible=pair_indices([r["key"] for r in rs],group[-1],[r["status"] for r in rs])
        if eligible is None:continue
        for i,ok in zip(di,eligible):
            r=rs[i]
            for q in Q:
                den=float(r["delta_"+q])
                strong=den>float(r["tau_"+q])
                win=bool(ok and strong and float(r["error_"+q])<den)
                need(str(r["strong_"+q])==str(strong),"PCG strength")
                if verify:
                    need(str(r["win_"+q])==str(win),f"PCG win {group} {r['key']} {q}")
                else:
                    r["win_"+q]=str(win)

def run():
    fixture();lib=Library("dev");start=now()
    arms={0:None,**{s:weights(f"0bP_130_{s}") for s in SEEDS}}
    for ix,t in enumerate(lib.tags):
        path="pcg/"+t+".csv"
        if (R/path).exists() and len(rows(path))==448:continue
        t0=now();x=lib.inputs(t);t1=now();y=lib.targets(t)
        keys=cases(t);F=loads(x,keys);Y=target(y,keys)
        data=[]
        for mode in (*STEPS,*TOLS):
            saved={a:[] for a in arms};cost={a:[] for a in arms}
            for i,key in enumerate(keys):
                for seed in np.roll(list(arms),(ix+i)%4):
                    pred,timing=solve(x,key.split("__")[0],F[i],arms[seed],mode)
                    saved[seed].append(pred);cost[seed].append(timing)
            for seed in arms:
                P=flat(saved[seed])
                delta=paired_increment(keys,labels(mode),cost[seed],P,Y)
                for i,key in enumerate(keys):
                    meta=dict(tag=t,scale=t.split("_")[2],key=key,seed=seed,method="Classic" if seed==0 else "Arm2",mode=labels(mode))
                    score=metrics(x,state(x,key.split("__")[0]),F[i:i+1],take(Y,[i]),take(P,[i]))
                    row=dict(**meta,**cost[seed][i],**{k:v[0] for k,v in score.items()})
                    if i in delta:row.update(delta[i])
                    data.append(row)
        need(len(data)==448,t)
        rescore_pairs(data,verify=True)
        table(path,data)
        with make("logs/iteration.jsonl").open("a") as f:f.write(json.dumps(dict(tag=t,wall_s=now()-t0,read_s=t1-t0))+"\n")
        print(t,round(now()-t0,2),round(now()-start,2),flush=True)
def speed():
    lib=Library("dev");ws={0:None,**{s:weights(f"0bP_130_{s}") for s in SEEDS}}
    for i in range(1,6):
        t=f"dev_F1_S{i}_01";path="timing/"+t+".csv"
        if (R/path).exists() and len(rows(path))==20*4*8:continue
        data=[];x=lib.inputs(t);F=loads(x,[HD])[0]
        for m in (*STEPS,*TOLS):
            for rep in range(-1,20):
                for seed in np.roll(list(ws),rep%4):
                    _,stats=solve(x,"H",F,ws[seed],m)
                    if rep>=0:data.append(dict(tag=t,rep=rep,mode=labels(m),seed=seed,**stats))
        table(path,data);print("20 repeats",t,flush=True)
if __name__=="__main__":
    begin=now()
    name=sys.argv[1]
    try:
        if name=="run":run()
        elif name=="speed":speed()
        else:raise ValueError(name)
    except Exception:
        make("failures/pcg_"+name+".txt").write_text(traceback.format_exc(),encoding="utf8");raise
    dump("logs/pcg_"+name+".json",dict(wall_s=now()-begin,peak_MiB=memory()))
