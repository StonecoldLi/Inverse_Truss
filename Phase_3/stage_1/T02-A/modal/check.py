"""T02-A numerical modal spot check. Run python -I -B check.py. See protocol.md."""
import csv, json, io, os, sys, platform, time, hashlib
from pathlib import Path
from datetime import datetime
from itertools import chain

for env in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[env] = "1"
os.environ["MKL_DYNAMIC"]="FALSE"
sys.dont_write_bytecode = True
clock = time.perf_counter
start = clock()
def stamp(): return datetime.now().astimezone().isoformat(timespec="milliseconds")
began = stamp()
import numpy as np
import scipy
from scipy.linalg import eigh, cholesky, solve_triangular, subspace_angles
from scipy.optimize import linear_sum_assignment
import psutil, threadpoolctl

D=Path(__file__).resolve().parent
ROOT=D.parents[3]
tag="dev_C2_S1_01"
NPZ=ROOT/("Phase_2/stage_2/05/nominal/"+tag+".npz")
ALLOW={NPZ,NPZ.parent/"manifest.json",D.parent/"selection.csv",D.parent/"layout.csv",
       D/"check.py",D/"protocol.md"}
REG="4aea63d809a10597afd1abd204bffcb80d167c7c1c707e7caac88aedf63ea7f2"
PIN="bc169eccb0970527ca28501efda3fce62f2ef9a9a53a9e434afc1b78ad71d672"
n=6
first=np.arange(n)
inputs={}; events=[]; bad=[]; strict=[]; timing=[]; shapes=[]; results=[]
physical=[]; derivatives=[]; probes=[]; corr=[]; controls=[]; clusters=[]
archive={}; stats={}; run={}
outputs={"states.csv","modes.csv","derivatives.csv","controls.csv","timing.csv","witness.csv",
         "visible.csv","failures.csv","relative_flags.csv","access.csv","run.json","results.csv",
         "subspaces.csv","checks.npz","mac.csv","manifest.csv"}
def watch(event,args):
    if event!="open" or not isinstance(args[0],(str,bytes,os.PathLike)): return
    path=Path(os.path.abspath(os.fsdecode(args[0])))
    if not path.is_relative_to(ROOT): return
    write=bool(args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_APPEND|os.O_TRUNC))
    ok=(path in ALLOW and not write) or (path.parent==D and path.name in outputs)
    if path.name not in ("manifest.csv","access.csv") or path.parent!=D:
        events.append((stamp(),path.relative_to(ROOT).as_posix(),str(args[1]),int(write),int(ok)))
    if not ok: raise PermissionError(path)
sys.addaudithook(watch)

def need(cond,what):
    if not cond: raise ValueError(what)
def sha(data): return hashlib.sha256(data).hexdigest()
def read(p):
    raw=p.read_bytes()
    inputs[p.relative_to(ROOT).as_posix()]=sha(raw)
    return raw
def read_csv(p): return list(csv.DictReader(read(p).decode("utf-8-sig").splitlines()))
def dump(file,fields,rows):
    with (D/file).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f); w.writerow(fields.split()); w.writerows(rows)
def check(test,key,cond,value=""):
    a=stats.setdefault(test,[0,0])
    a[1]+=1; a[0]+=int(cond)
    if not cond: bad.append((test,key,value))
def elapsed(t): return (clock()-t)*1e3
def threads():
    np.eye(3)@np.eye(3)
    pools=threadpoolctl.threadpool_info()
    need(pools and all(p["num_threads"]==1 for p in pools),"native thread count")
    return pools
def l2(x):return np.linalg.norm(x)
def normal(z):
    mag=np.linalg.norm(z,axis=0)
    need(np.min(mag)>1e-14,"invisible column")
    return z/mag
def gap(f):return np.diff(f)/f[1:]
def groups(f):
    ret=[]; i=0
    for j,g in enumerate(gap(f)):
        if g>=.001:
            if j>i and i<n:ret.append(np.arange(i,j+1))
            i=j+1
    if i<n and len(f)>i+1:ret.append(np.arange(i,len(f)))
    return ret
def match(a,b):
    c=a.T@b
    mac=c*c
    row,col=linear_sum_assignment(-mac)
    assert np.array_equal(row,np.arange(len(row)))
    sg=np.where(c[row,col]<0.,-1.,1.)
    high=mac[row,col]
    rest=mac.copy();rest[row,col]=-np.inf
    return col,sg,high,high-rest.max(axis=1),mac

def prepare():
    global free, index, xyz, link, b, k, mass, members, roles, panel, nodes, K0, left, right, axes
    need(sha(read(D/"protocol.md"))==REG,"preregistration")
    read(D/"check.py")
    panel=read_csv(D.parent/"selection.csv")
    layout=read_csv(D.parent/"layout.csv")
    need(len(panel)==len(set(t["member"] for t in panel))==9 and len(layout)==72,"sample sizes")
    manifest=json.loads(read(NPZ.parent/"manifest.json"))
    raw=read(NPZ)
    need(sha(raw)==PIN==manifest[tag]["sha"],"fixture")
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        need(str(z["tag"])==tag and str(z["units"])=="m,N,kg,Pa","units")
        free=z["free"]; fixed=z["fixed"]
        members=z["member_ids"].astype(str).tolist()
        roles=z["member_role"].astype(str).tolist()
        xyz=z["xyz_m"];link=z["connectivity"]
        node_ids=z["node_ids"].astype(str)
        E=z["E_Pa"];A=z["area_m2"];rho=z["density_kg_m3"]
        joint=z["ball_mass_kg"]+z["other_mass_kg"]
        recorded=z["length_m"]
    need(len(free)==260 and len(xyz)==98 and len(members)==len(set(members))==336,"model size")
    need(np.array_equal(np.sort(np.r_[free,fixed]),np.arange(294)),"boundary")
    need(all(roles[members.index(t["member"])]==t["role"] for t in panel),"class")
    need(sorted([sum(t["role"]==r for t in panel) for r in set(roles)])==[3,3,3],"class count")
    zz=np.array([int(t["dof"]) for t in layout])
    index=np.array([int(t["free_row"]) for t in layout])
    nodes=np.array([t["node"] for t in layout])
    need(np.array_equal(np.sort(zz),np.sort(free[free%3==2])) and np.array_equal(free[index],zz),"Z rows")
    need(np.array_equal(node_ids[zz//3],nodes),"node names")
    need(np.array_equal(np.diff([int(t["rank"]) for t in layout]),np.ones(71)),"order")
    i,j=link.T
    x=xyz[j]-xyz[i]; length=np.linalg.norm(x,axis=1)
    need(np.max(np.abs(length-recorded))<1e-12,"geometry")
    dirs=x/length[:,None]
    dof=(3*link[:,:,None]+np.arange(3)).reshape((-1,6))
    B=np.zeros((336,294)); B[np.arange(336)[:,None],dof]=np.c_[-dirs,dirs]
    b=B[:,free]
    k=E*A/length
    K0=b.T@(k[:,None]*b)
    K0=.5*(K0+K0.T)
    m=rho*A*length
    total=float(m.sum()+joint.sum())
    base=np.diag(joint)
    for p,q,r in zip(i,j,m):
        base[p,p]+=r/3; base[q,q]+=r/3
        base[p,q]+=r/6; base[q,p]+=r/6
    full=np.kron(base,np.eye(3))
    mass=full[np.ix_(free,free)]
    rig=np.tile(np.eye(3),(len(xyz),1))
    moved=np.diag(rig.T@full@rig)
    for v,r in enumerate(moved):
        check("translation_mass","XYZ"[v],abs(r-total)<=1e-12*total,r-total)
    run.update(total_mass_kg=total,rigid_mass_kg=moved.tolist(),free=len(free),sample=[t["member"] for t in panel])
    # Independent perturbation stiffness blocks, reassembled in global coordinates.
    axes=np.concatenate((-dirs,dirs),axis=1)
    left=np.repeat(dof,6,axis=1).ravel()
    right=np.tile(dof,(1,6)).ravel()
    archive.update(K0=K0,mass=mass,free=free,zrows=index,nodes=nodes)
def reassemble(r,d):
    scale=k.copy();scale[r]*=1-d
    mat=np.zeros((294,294))
    blocks=scale[:,None,None]*axes[:,:,None]*axes[:,None,:]
    np.add.at(mat,(left,right),blocks.ravel())
    return mat[np.ix_(free,free)]
def solve(K):
    lam,u=eigh(K,mass,driver="gvd",check_finite=True)
    need(lam[0]>0,"nonpositive eigenvalue")
    return lam,np.sqrt(lam)/(2*np.pi),u,normal(u[index,:8])
def alternate(K):
    L=cholesky(mass,lower=True)
    x=solve_triangular(L,K,lower=True)
    val,z=np.linalg.eigh(solve_triangular(L,x.T,lower=True))
    u=solve_triangular(L.T,z[:,:8])
    return np.sqrt(val)/(2*np.pi),normal(u[index])
def cluster_check(f0,f1,v0,v1,key):
    excluded=set()
    for ids in groups(f0)+groups(f1):
        if int(ids[0]) in excluded:continue
        excluded.update(int(j) for j in ids)
        angle=float(max(subspace_angles(v0[:,ids],v1[:,ids]))) if max(ids)<8 else "outside_witness"
        clusters.append((key,int(ids[0]+1),int(ids[-1]+1),angle))
        check("cluster_branch",key,False,"individual modes not evaluated")
    return excluded
def synthetic(vis):
    perm=np.array([7,3,1,0,4,6,2,5]); sign=np.array([-1,1,1,-1,1,-1,-1,1])
    other=vis[:,perm]*sign
    q,s,_,_,_=match(vis,other)
    err=l2(other[:,q]*s-vis)
    left=vis[:,:2];rot=.71
    rotated=left@np.array([[np.cos(rot),np.sin(rot)],[-np.sin(rot),np.cos(rot)]])
    tiny=max(subspace_angles(left,rotated))
    large=max(subspace_angles(left,vis[:,[0,2]]))
    fixture=np.array([1.,2.,2.,3.,4.,5.,5.0001,6.])
    detected=[a.tolist() for a in groups(fixture)]
    for t,ok,value in (("shuffle_sign",err<1e-12,err),
          ("cluster_detection",detected==[[1,2],[5,6]],str(detected)),
          ("cluster_rotation",tiny<1e-12,tiny),("cluster_mismatch",large>1e-3,large)):
        controls.append((t,int(ok),value))
        check("controls",t,ok,value)

def baseline_solution(K):
    lam,f,u,Y=solve(K)
    ref=Y*np.sign(Y[np.argmax(np.abs(Y),axis=0),np.arange(8)])
    return ref,(lam,f,u,Y)
def verify(K,ref,key,solution,H,rod,d):
    lam,f,U,Y=solution
    t=clock()
    q,sg,mac,margin,mat=match(ref,Y)
    tpair=elapsed(t)
    guard=cluster_check(H,f,ref,Y,key)
    order=np.argsort(q)
    signs=sg[order]
    if not guard:
        check("first_six",key,set(q[:6])==set(first),str(q))
    V=U[:,:8]*signs
    W=Y*signs
    f2,y2=alternate(K)
    qq,ss,alt,_,_=match(W,y2)
    basegap=gap(f)
    reldiff=np.abs(f2[qq]-f[:8])/f[:8]
    Mv=mass@V; Kv=K@V
    err=np.linalg.norm(Kv-Mv*lam[:8],axis=0)/(np.linalg.norm(Kv,axis=0)+np.linalg.norm(Mv*lam[:8],axis=0))
    ortho=np.max(np.abs(V.T@Mv-np.eye(8)))
    check("mass_orthogonality",key,ortho<=1e-9,ortho)
    archive[key+"_Hz"]=f[:9]
    archive[key+"_mass_normalized"]=V
    archive[key+"_observable"]=W
    for a in range(8):
        corr.append((key,a+1,*mat[a]))
        probes.append((key,a+1,f[a],f[a+1],basegap[a],int(basegap[a]<.001),err[a],reldiff[a],alt[a]))
    for j in range(n):
        keyj=key+"/"+str(j+1)
        check("spectrum",keyj,err[j]<=1e-9 and reldiff[j]<=1e-8,[err[j],reldiff[j]])
        if j in guard: continue
        a=order[j]; orient=float(ref[:,a]@W[:,j])
        ok=mac[a]>=.5 and margin[a]>.05 and orient>0
        check("pairing",keyj,ok,[mac[a],margin[a],orient])
        check("independent_MAC",keyj,alt[j]>=1-1e-9,alt[j])
        if d:check("frequency_nonincrease",keyj,f[j]-H[j]<=1e-8,f[j]-H[j])
        physical.append((key,rod,d,j+1,f[j],a+1,H[a],f[j]-H[a],mac[a],margin[a],signs[j],orient,
                         np.linalg.norm(V[index,j]),l2(W[:,j]-ref[:,a]),err[j],alt[j],reldiff[j],
                         min(basegap[max(0,j-1):j+1]),int(mac[a]<.99)))
        for rank,(node,value,mv) in enumerate(zip(nodes,W[:,j],V[index,j]),1):
            shapes.append((key,j+1,rank,node,value,mv))
    return V,W,guard,tpair
def analytic(sol,V,W,r,skip):
    lam,f,B,_=sol
    up=np.zeros((len(index),n)); fp=np.zeros(n)
    coupling=b[r]@B
    for j in range(n):
        if j in skip:continue
        den=lam[j]-lam
        den[j]=1
        column=-k[r]*(b[r]@V[:,j])*coupling
        column[j]=0.
        raw=(B@(column/den))[index]
        y=W[:,j]
        up[:,j]=(raw-y*(y@raw))/l2(V[index,j])
        fp[j]=-k[r]*(b[r]@V[:,j])**2/(8*np.pi**2*f[j])
    return fp,up
def finite(sol,V,W,r,d,skip,key):
    lam,f,_,_=sol
    trial={}
    steps=[.001,.0005]
    moves=[.0005,.001,.002] if d==0 else [-.001,-.0005,.0005,.001]
    for s in moves:
        K=reassemble(r,d+s)
        l2_,f2,U2,Y2=solve(K)
        q,sg,mac,margin,_=match(W,Y2)
        k2=key+"/"+str(s)
        if groups(f2):skip.update(cluster_check(f,f2,W,Y2,k2))
        check("perturbation_MAC",k2,np.min(mac[:n])>=.99,np.min(mac[:n]))
        R=U2[:,q[:n]]*sg[:n]
        Z=Y2[:,q[:n]]*sg[:n]
        dot=(V[:,:n]*(mass@R)).sum(axis=0)
        dlam=-s*k[r]*(b[r]@V[:,:n])*(b[r]@R)/dot
        projected=dlam/(4*np.pi**2*(f2[q[:n]]+f[:n]))
        trial[s]=(f2[q[:n]]-f[:n],projected,Z-W[:,:n])
        archive[k2+"_Hz"]=f2[q[:n]]
        archive[k2+"_y"]=Z
        archive[k2+"_projected"]=projected
    def fd(h):
        return [(4*a-b)/(2*h) if d==0 else (a-b)/(2*h)
                 for a,b in zip(trial[h],trial[2*h if d==0 else -h])]
    return [fd(h) for h in steps]
def tangent_checks(key,rod,d,fp,up,W,fd,skip):
    archive[key+"_df"]=fp; archive[key+"_dy"]=up
    coarse,fine=fd
    for j in range(n):
        if j in skip: continue
        where=key+"/"+str(j+1)
        orth=abs(up[:,j]@W[:,j])
        check("derivative_direction",where,orth<=1e-9 and fp[j]<=0.,[orth,fp[j]])
        item=[key,rod,d,j+1,fp[j],l2(up[:,j]),orth]
        for i,(name,expected,floor) in enumerate((("df",fp[j],1e-7),("proj",fp[j],1e-10),
                                                   ("dy",up[:,j],1e-7))):
            y=coarse[i][...,j]; z=fine[i][...,j]
            ec=l2(y-expected); ef=l2(z-expected)
            size=l2(expected)
            denom=max(1e-30,size)
            rc,rf=ec/denom,ef/denom
            passed=(ef<=1.e-5*size+floor and ef<=max(.8*ec,1e-7*size+floor))
            rel=(rf<=1.e-5 and rf<=max(.8*rc,1e-7))
            if not rel:strict.append((name,where,size,ec,ef,rc,rf,int(passed)))
            check(name,where,passed,[ec,ef,size])
            item.extend((float(y) if i<2 else l2(y),float(z) if i<2 else l2(z),ec,ef,rc,rf,int(passed),int(rel)))
        derivatives.append(item)
def summary_times():
    primary=np.array([r[3:7] for r in timing if r[2]>0])
    def stats_ms(t):
        return dict(median_ms=float(np.median(t)),p95_ms=float(np.percentile(t,95)),
                    projected_672_median_s=float(.672*np.median(t)),projected_672_p95_s=float(.672*np.percentile(t,95)))
    run["cost"]={key:stats_ms(values) for key,values in zip(
        ("solve","pair","derivative","FD","solve_pair","solve_pair_derivative"),
        list(primary.T)+[primary[:,:2].sum(axis=1),primary[:,:3].sum(axis=1)])}
def main():
    t=clock()
    run.update(start=began,pid=os.getpid(),python=sys.version,executable=sys.executable,platform=sys.platform,
               hardware=platform.processor(),scipy=scipy.__version__,numpy=np.__version__,psutil=psutil.__version__,
               threadpoolctl=threadpoolctl.__version__,command=sys.orig_argv if hasattr(sys,"orig_argv") else
               [sys.executable,"-I","-B",str(D/"check.py")],inputs=inputs,before=threads())
    t=clock();prepare();run["prep_ms"]=elapsed(t)
    t=clock();ref,base=baseline_solution(K0);run["healthy_ms"]=elapsed(t)
    synthetic(ref)
    V0,W0,guard0,tpair0=verify(K0,ref,"H",base,base[1],"",0.)
    run["healthy_pair_ms"]=tpair0
    for pick in panel:
        rod=pick["member"]
        r=members.index(rod)
        prev=base[1][:n]
        for d in (0.,.1,.25):
            key="m%s_d%02d"%(rod,round(100*d))
            if not d:
                sol=base
                V,W,skip=V0,W0,set(guard0)
                tsolve=tpair=0.
            else:
                t=clock()
                K=K0-d*k[r]*np.outer(b[r],b[r])
                sol=solve(K)
                tsolve=elapsed(t)
                V,W,skip,tpair=verify(K,ref,key,sol,base[1],rod,d)
                check("ordered_monotonic",key,np.max(sol[1][:n]-prev)<=1e-8,np.max(sol[1][:n]-prev))
                prev=sol[1][:n]
            t=clock()
            fp,up=analytic(sol,V,W,r,skip)
            tgrad=elapsed(t)
            t=clock()
            fd=finite(sol,V,W,r,d,skip,key)
            tfd=elapsed(t)
            tangent_checks(key,rod,d,fp,up,W,fd,skip)
            timing.append((key,rod,d,tsolve,tpair,tgrad,tfd,4 if d else 3))
    summary_times()
    check("counts","main",len(physical)==114 and len(derivatives)==162 and len(shapes)==8208,
          [len(physical),len(derivatives),len(shapes)])
    run.update(after=threads(),spectra=len(physical),gradients=len(derivatives),perturbed_solves=sum(v[-1] for v in timing),
               relative_flags=len(strict),cluster_reports=len(clusters))

def publish():
    dump("states.csv","key member d order Hz H_order H_Hz delta_Hz MAC MAC_margin raw_sign oriented_dot raw_norm delta_shape eigen_resid independent_MAC independent_Hz_relative_error min_gap below_0.99",physical)
    dump("modes.csv","key order rank node oriented_unit_Z mass_normalized_Z",shapes)
    dump("mac.csv","key H_order MAC_1 MAC_2 MAC_3 MAC_4 MAC_5 MAC_6 MAC_7 MAC_8",corr)
    dump("witness.csv","key order Hz next_Hz gap cluster eigen_resid independent_Hz_relative_error independent_MAC",probes)
    dump("timing.csv","key member d solve_ms pair_ms tangent_ms FD_ms FD_solves",timing)
    dump("controls.csv","test passed value",controls)
    dump("subspaces.csv","key start_order end_order max_visible_angle_rad",clusters)
    cols="key member d order df_Hz dy_norm abs_dot_y_dy "
    cols+=" ".join(k+"_"+j for k in ("df","proj","dy") for j in
                   "coarse fine abs_error_coarse abs_error_fine rel_error_coarse rel_error_fine pass strict".split())
    dump("derivatives.csv",cols,derivatives)
    dump("relative_flags.csv","test key norm abs_error_coarse abs_error_fine rel_error_coarse rel_error_fine pass_with_floor",strict)
    dump("failures.csv","test key detail",bad)
    dump("results.csv","test passed n failed",[(k,v[0],v[1],v[1]-v[0]) for k,v in stats.items()])
    np.savez_compressed(D/"checks.npz",**archive)
    peak=psutil.Process().memory_info()
    run.update(end=stamp(),peak_working_set_B=getattr(peak,"peak_wset",None),seconds=clock()-start,
               cpu_s=time.process_time(),failures=len(bad))
    (D/"run.json").write_text(json.dumps(run,indent=2,ensure_ascii=False),encoding="utf-8")
    core=sorted(outputs-{"access.csv","manifest.csv","visible.csv"})+["protocol.md","check.py"]
    inventory=[(nm,sha((D/nm).read_bytes())) for nm in core]
    dump("access.csv","time path mode write allowed",events)
    inventory.append(("access.csv",sha((D/"access.csv").read_bytes())))
    dump("manifest.csv","file sha256",inventory)
if __name__=="__main__":
    try:
        main()
    except Exception as e:
        bad.append(("runtime","exception",repr(e)))
        raise
    finally:
        publish()
        print(len(physical),"modes",len(derivatives),"derivatives",len(strict),"strict rechecks",len(bad),"primary failures")
    if bad: sys.exit(1)

