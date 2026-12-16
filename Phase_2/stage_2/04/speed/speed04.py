"""S2-S5 development throughput, FP64. No path to evaluation or training selections."""
from pathlib import Path
import sys, os, json, time, traceback, subprocess, csv, platform
from collections import defaultdict
from time import perf_counter as now
entry=now()
D=Path(__file__).resolve().parent
sys.path.insert(0,str(D.parents[1]/"03"))
from metrics import weights
from ops import (Library,loads,HD,H,state,graph,encode,code,predict,matrix,geom,incidence,
                 target,recover,rel,norm,sp,splu,np,scipy,psutil,need,sha,read,dump,rows,table)
from pcg import pcg
TAGS=tuple(f"dev_F1_S{i}_01" for i in (2,3,4,5))
GPU=("gpu0a","gpu0b")
CPU=("LU","Classic","Arm2")
WEIGHT={"gpu0a":"0aP_130_11","gpu0b":"0bP_130_11","Arm2":"0bP_130_11"}
TOL=1.e-6
REPS=20
PARTS=("assembly","factor","graph","structure_transfer","force_transfer","init","solve","recovery","output_transfer")

def start_process(method):
    global torch, cuda
    cuda=method in GPU
    info=dict(method=method,precision="FP64",numpy=np.__version__,scipy=scipy.__version__,
              python=platform.python_version(),threads=1,start=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              loader_s=now()-entry)
    if cuda:
        t=now()
        import torch
        torch.set_num_threads(1)
        info.update(torch=torch.__version__,torch_import_s=now()-t)
        t=now();torch.cuda.init();torch.cuda.synchronize()
        info.update(cuda_init_s=now()-t,device=torch.cuda.get_device_name(),cuda=torch.version.cuda,
                    fp64_mixed_precision=False)
    W=wg=None
    if method in WEIGHT:
        rid=WEIGHT[method];t=now()
        W=weights(rid)
        info.update(weight_read_s=now()-t,model=rid,beststep=read(f"runs/{rid}/done.json")["beststep"],
                    weights_sha=sha(f"runs/{rid}/weights.npz"))
        if cuda:
            t=now();wg=[transfer(a) for a in W];torch.cuda.synchronize()
            info["weights_transfer_s"]=now()-t
    return info,W,wg

def transfer(x):
    return torch.from_numpy(np.ascontiguousarray(x)).to("cuda")

def stamp():
    if cuda:torch.cuda.synchronize()
    return now()

def setup(method,x):
    """Called once outside cached timing, or inside each cold call."""
    info={k:0. for k in PARTS}
    t=stamp();k=state(x,"H");g={}
    if not cuda:
        b,A,K=matrix(x,k=k)
        g.update(b=b,A=A,K=K);t1=now()
        if method=="LU":g["lu"]=splu(K.tocsc())
        else:g["inv"]=1./K.diagonal()
        t2=now();info.update(assembly=t1-t,factor=t2-t1);t=t2
    if method in WEIGHT:
        direct=method=="gpu0a"
        G=graph(x,k,direct)
        if method=="gpu0b":
            _,i,j,_,e,_,c=geom(x)
            G.update(i=i,j=j,e=e,k=k,Bc=incidence(x)[:,c].toarray())
        t1=now();info["graph"]=t1-t
        if cuda:
            G={q:transfer(a) for q,a in G.items()}
            info["structure_transfer"]=stamp()-t1
        g["G"]=G
    g["k"]=k
    return g,info

def gpu_call(method,x,F,W,cache,V=None):
    """Measure output and, separately, full prediction plus reverse force derivative."""
    with torch.set_grad_enabled(V is not None):
        t0=stamp()
        if cache is None:g,info=setup(method,x)
        else:g=cache;info={k:0. for k in PARTS}
        G=g["G"];t=stamp()
        force=transfer(F)
        if V is not None:
            force.requires_grad_(True);v=[transfer(q) for q in V]
        t1=stamp();info["force_transfer"]=t1-t
        n=len(force);f=G["free"];c=G["fixed"]
        mask=torch.zeros_like(force).index_copy(1,f,force.index_select(1,f))
        z=(G["pool"].T@mask.reshape(n,-1,3)).reshape(n,-1)
        h=(1+torch.tanh(G["g"]@W[1]))*(z@W[0]);u=(h@W[2])@G["U"].T
        if method=="gpu0a":
            N=(h@W[3])@G["N"].T;R=(h@W[4])@G["T"].T-force.index_select(1,c)
            t2=t3=stamp()
        else:
            t2=stamp()
            full=torch.zeros_like(force).index_copy(1,f,u).reshape(n,-1,3)
            du=full.index_select(1,G["j"])-full.index_select(1,G["i"])
            N=G["k"]*(du*G["e"]).sum(dim=-1)
            R=N@G["Bc"]-force.index_select(1,c)
            t3=stamp()
        info.update(solve=t2-t1,recovery=t3-t2)
        out=[u,N,R];grad=None
        if V is not None:
            adj,=torch.autograd.grad(out,force,grad_outputs=v,retain_graph=False,create_graph=False)
        t4=stamp()
        vals=[q.detach().cpu().numpy() for q in out]
        if V is not None:grad=adj.detach().cpu().numpy()
        end=stamp();info["output_transfer"]=end-t4
        info.update(forward=end-t0,reverse=t4-t3)
    return vals,grad,info

def adjoint_rhs(x,k,B,V):
    # Seeded cotangents on free u, tension-positive N and constrained R.
    f=x["free"];c=x["fixed"]
    b=V[1]+(B[:,c]@V[2].T).T
    return V[0]+(B[:,f].T@(b*k).T).T

def net_adjoint(x,k,W,G,V):
    if len(W)==5:
        a=sum((v@G[mat])@w.T for v,mat,w in zip(V,("U","N","T"),W[2:]))
    else:
        rhs=adjoint_rhs(x,k,incidence(x),V)
        a=(rhs@G["U"])@W[2].T
    dz=(a*(1+np.tanh(G["g"]@W[1])))@W[0].T
    grad=(G["pool"]@dz.reshape(len(dz),-1,3)).reshape(len(dz),-1)
    grad[:,x["fixed"]]=-V[2]
    return grad

def scalar_solve(g,rhs,u0):
    it=[];res=[];bad=0;v=np.empty_like(rhs)
    for i in range(len(rhs)):
        v[i],step,r,ok,_=pcg(g["K"],g["inv"],rhs[i],u0[i],TOL,limit=2000)
        it.append(step);res.append(r);bad+=int(not ok)
    return v,it,res,bad

def iter_solve(g,rhs,u0):
    # Independent search directions and convergence, not a shared Krylov subspace.
    if len(rhs)==1:return scalar_solve(g,rhs,u0)
    def dot(a,b):return np.einsum("ij,ij->j",a,b)
    K=g["K"];D=g["inv"][:,None]
    x=u0.T.copy();b=rhs.T.copy();n=len(rhs)
    den=np.maximum(np.sqrt(dot(b,b)),1.e-12)
    x[:,~np.any(b,axis=0)]=0.
    r=b-K@x;res=np.sqrt(dot(r,r))/den
    active=res>TOL;steps=np.zeros(n,dtype=int)
    z=D*r;p=z.copy();rz=dot(r,z)
    for step in range(1,2001):
        if not active.any():break
        Ap=K@p
        curv=dot(p,Ap)
        if not np.all(np.isfinite(curv[active])&(curv[active]>0)&(rz[active]>0)):
            raise ArithmeticError(("PCG curvature",step))
        alpha=np.divide(rz,curv,out=np.zeros(n),where=active)
        x+=alpha*p;r-=alpha*Ap
        rr=b-K@x;res=np.sqrt(dot(rr,rr))/den
        steps[active]=step
        active&=res>TOL
        z=D*r;new=dot(z,r)
        p=z+np.divide(new,rz,out=np.zeros(n),where=active)*p;rz=new
    need(np.isfinite(res).all(),"nonfinite PCG")
    return x.T,steps.tolist(),res.tolist(),int(active.sum())

def block_validation():
    """S5, 30 combinations. Compare the same operators with the original scalar driver."""
    info,W,_=start_process("Arm2");dev=Library("dev")
    tag=TAGS[-1];x=dev.inputs(tag);F=loads(x,H[8:]);rhs=F[:,x["free"]]
    g,_=setup("Arm2",x);G=g["G"]
    h=encode(W,code(G,F),G["g"])[0]
    warm=(h@W[2])@G["U"].T
    records=[]
    for method,b,u0 in [("Classic",rhs,np.zeros_like(rhs)),("Arm2",rhs,warm),
            ("FE_adjoint",adjoint_rhs(x,g["k"],g["b"],cotangent(x,len(rhs))),np.zeros_like(rhs))]:
        start=now();u,it,res,bad=scalar_solve(g,b,u0);t=now()
        v,jt,res2,bad2=iter_solve(g,b,u0);stop=now()
        need(max(res+res2)<=TOL and bad==bad2==0,method+" trial residual")
        if method!="FE_adjoint":
            Y=recover(x,g["k"],F,u)[0];A=recover(x,g["k"],F,v)[0]
        else:Y=[u];A=[v]
        for i,slot in enumerate(H[8:]):
            rec=dict(tag=tag,method=method,slot=slot,scalar_steps=it[i],parallel_steps=jt[i],
                     scalar_residual=res[i],parallel_residual=res2[i],scalar_all_ms=1000*(t-start),
                     parallel_all_ms=1000*(stop-t))
            for j,(p,y) in enumerate(zip(A,Y)):
                rec["distance_"+"uNR"[j]]=float(rel(p,y,j)[i])
            records.append(rec)
        print(method,"s",t-start,stop-t,"max step difference",max(abs(np.asarray(it)-jt)),
              "distance",[max(rel(p,y,j)) for j,(p,y) in enumerate(zip(A,Y))])
    r0=rhs[:3].copy();r0[0]=0.
    guess=warm[:3].copy()
    guess[1]=splu(g["K"].tocsc()).solve(r0[1])
    v,jt,res,bad=iter_solve(g,r0,guess)
    need(jt[0]==jt[1]==0 and not v[0].any() and 0<jt[2] and bad==0,"zero or early")
    table(D/"block_check.csv",records)

def cpu_call(method,x,F,W,cache,V):
    """Reverse reference is the implicit FE adjoint, never the derivative of truncated PCG."""
    start=now()
    if cache is None:g,info=setup(method,x)
    else:g=cache;info={k:0. for k in PARTS}
    f=x["free"];c=x["fixed"]
    if method=="LU":
        t=now();U=g["lu"].solve(F[:,f].T.copy()).T
        it=[0]*len(F);res=[];bad=0
    else:
        t=now()
        rhs=F[:,f]
        if method=="Classic":u0=np.zeros_like(rhs)
        else:
            G=g["G"]
            h=encode(W,code(G,F),G["g"])[0]
            u0=(h@W[2])@G["U"].T
        t1=now();info["init"]=t1-t;t=t1
        U,it,res,bad=iter_solve(g,rhs,u0)
    t2=now();info["solve"]=t2-t
    pred,err=recover(x,g["k"],F,U)
    t3=now();info["recovery"]=t3-t2
    # Include assembly of the three-channel adjoint load and constrained external force.
    rhs=adjoint_rhs(x,g["k"],g["b"],V)
    if method=="LU":
        grad=g["lu"].solve(rhs.T.copy(),trans="T").T
        gn=0;gmax=0.;gsteps=0
    else:
        grad,git,gres,gn=iter_solve(g,rhs,np.zeros_like(rhs))
        gmax=max(gres);gsteps=sum(git)
    full=np.zeros_like(F);full[:,f]=grad;full[:,c]=-V[2]
    end=now()
    info.update(forward=t3-start,reverse=end-t3,forward_backward=end-start,
        failure_rhs=bad,adjoint_failure_rhs=gn,max_adjoint_residual=gmax,adjoint_steps=gsteps)
    truth=norm(err,axis=1)/np.maximum(norm(F[:,f],axis=1),1e-12)
    if res:need(np.max(np.abs(np.asarray(res)-truth))<1.e-9,"endpoint/true residual")
    return pred,full,info,it

def reference(method,x,F,W,V):
    k=state(x,"H")
    B,A,K=matrix(x,k=k);f=x["free"];c=x["fixed"]
    if method in GPU:
        G=graph(x,k,method=="gpu0a")
        Y=predict(G,W,F,x,k);grad=net_adjoint(x,k,W,G,V)
    else:
        lu=splu(K.tocsc())
        U=lu.solve(F[:,f].T.copy()).T
        Y=recover(x,k,F,U)[0];grad=np.zeros_like(F)
        grad[:,f]=lu.solve(adjoint_rhs(x,k,B,V).T.copy(),trans="T").T
        grad[:,c]=-V[2]
    reciprocity=np.einsum("ij,ij->i",F,grad)
    expected=sum(np.einsum("ij,ij->i",a,b) for a,b in zip(Y,V))
    err=norm(expected-reciprocity)/max(norm(expected),1e-12)
    need(err<1e-9,(method,"reference dot",err))
    return K,Y,grad

def sample(method,x,F,V,W,wg,cache):
    if cuda:
        torch.cuda.reset_peak_memory_stats()
        pred,_,info=gpu_call(method,x,F,wg,cache)
        info["cuda_forward_peak_MiB"]=torch.cuda.max_memory_allocated()/2**20
        second,grad,fb=gpu_call(method,x,F,wg,cache,V)
        err=max(float(np.max(rel(a,b,i))) for i,(a,b) in enumerate(zip(pred,second)))
        need(err<=1e-10,("forward and AD outputs",err))
        info.update(forward_backward=fb["forward"],reverse=fb["reverse"],failure_rhs=0,
             adjoint_failure_rhs=0,max_adjoint_residual=None,adjoint_steps=None,
             cuda_alloc_MiB=torch.cuda.max_memory_allocated()/2**20,
             cuda_reserved_MiB=torch.cuda.max_memory_reserved()/2**20)
        it=[0]*len(F)
    else:
        pred,grad,info,it=cpu_call(method,x,F,W,cache,V)
        info.update(cuda_forward_peak_MiB=0.,cuda_alloc_MiB=0.,cuda_reserved_MiB=0.)
    info["rss_peak_MiB"]=psutil.Process().memory_info().peak_wset/2**20
    return pred,grad,info,it

def validate(x,F,P,T,grad,ref,it,method):
    K,Y,dY=ref;f=x["free"]
    pred_check=[rel(p,y,j) for j,(p,y) in enumerate(zip(P,Y))]
    cpu_match=np.max(pred_check,axis=0)
    grad_check=norm(grad-dY,axis=1)/np.maximum(norm(dY,axis=1),1e-12)
    drift=max(cpu_match.max(),grad_check.max())
    if method in GPU:need(drift<=1.e-10,(method,"GPU differs from CPU",drift))
    eq=norm((K@P[0].T).T-F[:,f],axis=1)/np.maximum(norm(F[:,f],axis=1),1e-12)
    err=np.array([rel(p,y,j) for j,(p,y) in enumerate(zip(P,T))])
    need(np.isfinite(np.r_[err.ravel(),eq,grad_check,cpu_match]).all(),"nonfinite")
    r=dict(E=err.mean(),u_rel=err[0].mean(),N_rel=err[1].mean(),R_rel=err[2].mean(),max_response=err.max(),
           max_residual=eq.max(),max_compare=cpu_match.max(),max_vjp_compare=grad_check.max(),
           solver_iterations=sum(it),max_iteration=max(it))
    each=[dict(u_rel=err[0,i],N_rel=err[1,i],R_rel=err[2,i],residual=eq[i],compare=cpu_match[i],
               vjp_compare=grad_check[i],iterations=it[i]) for i in range(len(F))]
    return r,each

def cotangent(x,n):
    rng=np.random.default_rng(29004+n+len(x["free"]))
    return [rng.standard_normal((n,m))*scale/np.sqrt(m) for m,scale in
            zip([len(x["free"]),len(x["length_m"]),len(x["fixed"])],[1e3,1e-3,1e-3])]

def worker(method,probe=False):
    directory=D/("pilot" if probe else "runs")/method
    directory.mkdir(exist_ok=True,parents=True)
    tags=TAGS[-1:] if probe else TAGS
    def complete(tag):
        p=directory/(tag+".csv")
        q=directory/(tag+"_accuracy.csv")
        return p.exists() and len(rows(p))==(8 if probe else 84) and q.exists() and len(rows(q))==62
    if all(complete(tag) for tag in tags):
        print("reuse",method,flush=True);return
    lib=Library("dev")
    info,W,wg=start_process(method)
    info.update(script_sha=sha(Path(__file__).resolve()),tol=TOL,reps=1 if probe else REPS)
    if not (directory/"runtime.json").exists():dump(directory/"runtime.json",info)
    else:
        need(read(directory/"runtime.json").get("script_sha")==info["script_sha"],"mixed measurement script")
        with (directory/"resume.jsonl").open("a",encoding="utf8") as f:f.write(json.dumps(info)+"\n")
    for tag in tags:
        dest=directory/(tag+".csv")
        if complete(tag):
            print("reuse",method,tag,flush=True);continue
        t0=now();detail=[];acc=[]
        x=lib.inputs(tag)
        for n in (1,30):
            slots=[HD] if n==1 else H[8:]
            F=loads(x,slots)
            V=cotangent(x,n)
            ref=reference(method,x,F,W,V)
            for cached in [False,True]:
                cache=None;prep_s=0.
                if cached:
                    t=stamp();cache,_=setup(method,x);prep_s=stamp()-t
                for rep in range(-1,1 if probe else REPS):
                    meta=dict(tag=tag,n=n,method=method,seed=11 if method in WEIGHT else 0,cached=cached,rep=rep)
                    P,grad,times,it=sample(method,x,F,V,W,wg,cache)
                    if rep==-1:T=target(lib.targets(tag),slots)
                    score,each=validate(x,F,P,T,grad,ref,it,method)
                    detail.append(dict(**meta,cache_setup=prep_s if rep==-1 else 0.,**times,**score))
                    if rep==0:
                        for k,row in zip(slots,each):acc.append(dict(**meta,slot=k,**row))
        table(directory/(tag+"_accuracy.csv"),acc);table(dest,detail)
        print(method,tag,"wall",round(now()-t0,2),"max cpu diff",max(r["max_compare"] for r in detail),
              "adjoint diff",max(r["max_vjp_compare"] for r in detail),"failed RHS",sum(r["failure_rhs"] for r in detail),flush=True)

def summary():
    combined=[];detail=[];scores=[]
    for method in CPU+GPU:
        base=D/"runs"/method
        for t in TAGS:
            lines=rows(base/(t+".csv"))
            record=rows(base/(t+"_accuracy.csv"))
            need(len(lines)==len({(r["n"],r["cached"],r["rep"]) for r in lines})==84,"timing records")
            need(len(record)==len({(r["n"],r["cached"],r["slot"]) for r in record})==62,"accuracy records")
            detail+=lines;scores+=record
    # Reuse development archive I/O from the matching CPU benchmark.
    source=D.parents[1]/"03"/"io.csv"
    io=[r for r in rows(source) if r["tag"] in TAGS]
    need(len(io)==84,"IO")
    table(D/"input_io.csv",io)
    by=defaultdict(list)
    for r in detail:by[r["method"],r["tag"],r["n"],r["cached"]].append(r)
    need(len(by)==80,"summary coverage")
    for (method,tag,n,cached),rs in by.items():
        cold,=[r for r in rs if r["rep"]=="-1"]
        data=[r for r in rs if int(r["rep"])>=0]
        need(len(data)==20,"repetition denominator")
        def vs(key):return np.array([float(r[key]) for r in data])
        io_ms=1e3*np.mean([float(r["read_sha_unpack_s"]) for r in io if r["tag"]==tag and int(r["rep"])>=0])
        rec=dict(tag=tag,n=n,method=method,seed=rs[0]["seed"],cached=cached,reps=len(data),
             total_rhs=int(n)*len(data),total_ms=1e3*np.mean(vs("forward")),median_ms=1e3*np.median(vs("forward")),
             sum_forward_s=np.sum(vs("forward")),sum_fb_s=np.sum(vs("forward_backward")),
             p95_ms=1e3*np.quantile(vs("forward"),.95),
             **{q+"_ms":1e3*np.mean(vs(q)) for q in PARTS+("reverse","forward_backward")},
             io_ms=io_ms,including_io_ms=io_ms+1e3*np.mean(vs("forward")),
             first_ms=1000*float(cold["forward"]),first_fb_ms=1000*float(cold["forward_backward"]),
             cache_setup_ms=1000*float(cold["cache_setup"]),
             solver_steps_per_rhs=np.mean(vs("solver_iterations"))/int(n),failed_rhs=int(vs("failure_rhs").sum()),
             adjoint_failed_rhs=int(vs("adjoint_failure_rhs").sum()),
             **{q:np.mean(vs(q)) for q in ("u_rel","N_rel","R_rel","E")},
             **{q:np.max(vs(q)) for q in ("max_response","max_residual","max_compare","max_vjp_compare","cuda_forward_peak_MiB",
                "rss_peak_MiB","cuda_alloc_MiB","cuda_reserved_MiB")})
        rec["max_adjoint_residual"]=max(vs("max_adjoint_residual")) if method in CPU else None
        rec["transfer_ms"]=sum(rec[k+"_ms"] for k in ("structure_transfer","force_transfer","output_transfer"))
        combined.append(rec)
    table(D/"summary.csv",combined);table(D/"timing.csv",detail);table(D/"accuracy.csv",scores)
    print("rows",len(combined),"records",len(detail),"rhs per first measured run",len(scores),
          "forward failures",sum(q["failed_rhs"] for q in combined),
          "adjoint failures",sum(q["adjoint_failed_rhs"] for q in combined))
    print("GPU",max(q["max_compare"] for q in combined if q["method"] in GPU),
          max(q["max_vjp_compare"] for q in combined if q["method"] in GPU))
    print("LU",max(q["max_response"] for q in combined if q["method"]=="LU"))
    print("iterative",max(q["max_residual"] for q in combined if q["method"] in ("Classic","Arm2")))

def execute(group):
    for method in group:
        if all((D/"runs"/method/(tag+".csv")).exists() and
               len(rows(D/"runs"/method/(tag+".csv")))==84 for tag in TAGS):
            print("reuse",method,flush=True);continue
        t=now()
        subprocess.run([sys.executable,"-B","-u",str(Path(__file__).resolve()),"worker",method],cwd=D,check=True)
        with (D/"executions.jsonl").open("a",encoding="utf8") as f:
            f.write(json.dumps(dict(method=method,wall_s=now()-t,stamp=time.strftime("%Y-%m-%dT%H:%M:%S%z")))+"\n")

if __name__=="__main__":
    try:
        cmd=sys.argv[1] if len(sys.argv)>1 else "summary"
        if cmd=="summary":summary()
        elif cmd=="block":block_validation()
        elif cmd in ("pilot","worker"):
            need(sys.argv[2] in CPU+GPU,"method")
            worker(sys.argv[2],probe=cmd=="pilot")
        elif cmd=="cpu":execute(CPU)
        elif cmd=="gpu":execute(GPU)
        elif cmd=="all":execute(CPU+GPU);summary()
        else:raise ValueError("summary | cpu | gpu | all | pilot METHOD")
    except Exception:
        with (D/"exceptions.log").open("a",encoding="utf8") as f:
            f.write(str(sys.argv[1:])+"\n"+traceback.format_exc()+"\n")
        raise
