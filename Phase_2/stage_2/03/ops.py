"""FP64 fields in SI. No label/force enters the graph operator or gate construction."""
from pathlib import Path
import sys,os
for key in ["OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"]:
    os.environ[key]="1"
import numpy as np, scipy, scipy.sparse as sp
from scipy.sparse.linalg import splu
import csv, json, time, hashlib, psutil, platform
from time import perf_counter as now
from numpy.linalg import norm
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/"02"/"learning"))
from reader import Library,guard
guard()
Q="uNR"
B=("D","Lr","W+X","W-X","W+Y","W-Y","S_half","S_full")
C=[f"C{i:02d}" for i in range(1,31)]
H=["H__basis__"+b for b in B]+["H__reconstructed_combo__"+c for c in C]
ST=["H"]+[m+str(i) for m in "MG" for i in (1,2,3)]
D=[s+"__"+b for s in ST[1:] for b in ("direct_combo__C06","basis__W+X")]
S=H+D
HD="H__direct_combo__C06"
KEYS=S+[HD]
FLOOR=np.array([1.e-12,1.e-6,1.])
TAU=np.array([1.e-6,10.,1.])
def need(cond,why):
    if not cond: raise ValueError(why)
def make(p):
    p=R/p;p.parent.mkdir(parents=True,exist_ok=True);return p
def read(p):return json.loads((R/p).read_bytes())
def sha(p):return hashlib.sha256((R/p).read_bytes()).hexdigest()
def dump(p,obj):
    p=make(p);t=p.with_suffix(p.suffix+".tmp")
    t.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2,default=lambda a:a.tolist()),encoding="utf8")
    t.replace(p)
def rows(p):
    with (R/p).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def table(p,rs):
    rs=list(rs);need(len(rs)>0,str(p))
    with make(p).open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rs for k in r)))
        w.writeheader();w.writerows(rs)
def memory():return psutil.Process().memory_info().peak_wset/2**20
def combos():
    a=np.array([[float(r[k]) for k in B] for r in rows(R.parents[1]/"configs"/"combos.csv")])
    extra=np.eye(8)[2:]*np.array([.5]*4+[.35]*2)[:,None];extra[:,0]=1
    return np.vstack((a,extra))
def cohort(t):
    return "ID" if t.split("_")[2] in ("S1","S2","S3") else t.split("_")[2]
def target(y,keys):
    return [np.stack([y[k+"_"+q] for k in keys]) for q in Q]
def loads(x,keys):
    return np.stack([x[k+"_F"].ravel() for k in keys])
def state(x,s):
    return x[s+"__E"]*x[s+"__A"]/x["length_m"]
def geom(x):
    p=x["xyz_m"];i,j=x["connectivity"].T
    dp=p[j]-p[i];l=norm(dp,axis=1);e=dp/l[:,None]
    need(np.allclose(l,x["length_m"],atol=1e-12,rtol=0),"length")
    return p,i,j,l,e,x["free"],x["fixed"]
def incidence(x):
    p,i,j,l,e,f,c=geom(x)
    idx=np.column_stack((3*i[:,None]+np.arange(3),3*j[:,None]+np.arange(3)))
    return sp.csr_matrix((np.column_stack((-e,e)).ravel(),idx.ravel(),np.arange(len(i)+1)*6),shape=(len(i),3*len(p)))
def matrix(x,s="H",k=None):
    b=incidence(x);k=state(x,s) if k is None else k
    A=(b.T@sp.diags(k)@b).tocsr();f=x["free"]
    return b,A,A[f][:,f].tocsr()
def recover(x,k,F,u):
    # Independent bar-end implementation, F and u are row batches.
    p,i,j,l,e,f,c=geom(x)
    full=np.zeros_like(F);full[:,f]=u
    a=full.reshape(len(u),-1,3)
    n=np.einsum("bmk,mk->bm",a[:,j]-a[:,i],e)*k
    v=n[:,:,None]*e
    internal=np.zeros((len(p),len(u),3))
    np.add.at(internal,i,-v.transpose(1,0,2));np.add.at(internal,j,v.transpose(1,0,2))
    d=internal.transpose(1,0,2).reshape(F.shape)-F
    return [u,n,d[:,c]],d[:,f]
def direct(x,k,F):
    st=now();b,A,K=matrix(x,k=k);t1=now()
    lu=splu(K.tocsc());t2=now()
    u=lu.solve(F[:,x["free"]].T.copy()).T;t3=now()
    Y,r=recover(x,k,F,u)
    return Y,r,lu,dict(assembly=t1-st,factor=t2-t1,solve=t3-t2,recover=now()-t3)
def block(m):
    # Independent position features for each component.
    return np.einsum("ij,ab->iajb",m,np.eye(3)).reshape(3*len(m),-1)
def graph(x,k,heads=True):
    p,i,j,l,e,f,c=geom(x);n=len(p);m=len(i)
    span=np.ptp(p,axis=0);L=max(span[:2])
    a,b=((2*p[:,:2]-p[:,:2].max(0)-p[:,:2].min(0))/span[:2]).T
    top=np.zeros(n);top[np.unique(x["connectivity"][x["member_role"]=="upper_chord"])]=1
    h=2*top-1;ta=top>0
    depth=p[ta,2].mean()-p[~ta,2].mean()
    support=np.zeros(3*n);support[c]=1;support=support.reshape(n,3)
    sx,sy,sz=support.sum(0)
    kind=np.array([sz==4,sx==1,sz>4 and sx>1],float)
    degree=np.bincount(np.r_[i,j],minlength=n)
    # Relative effective material, not a target or a damage ID.
    d=1-k/state(x,"H");w=np.bincount(np.r_[i,j],weights=np.r_[d,d],minlength=n)
    strength=(1+.025*w)
    da=(a[i]+a[j])/2;db=(b[i]+b[j])/2
    EA=(x["E_Pa"]*x["area_m2"]).mean()
    P=2000*n
    # Four geometry-only attention queries, then one-hop messages. No dependence on F.
    logits=2.5*np.stack([a+b,a-b,-a+b,-a-b],1)
    att=np.exp(logits);att/=att.sum(1,keepdims=True)
    msg=np.zeros_like(att)
    np.add.at(msg,i,att[j]*(1-d[:,None]));np.add.at(msg,j,att[i]*(1-d[:,None]))
    pool=np.column_stack((np.ones(n),a,b,h,a*b,(a*a+b*b)-.75,att,msg/degree[:,None]))
    # Structure gate includes support layout and curvature, localized changes through moments.
    g=np.r_[1.,kind,span[1]/span[0]-1,L/45-1,depth/L*15-1,np.ptp(p[ta,2])/L*6,
            EA/6e8-1,l.mean()/3-1,degree.mean()/8-1,sz/np.sqrt(n),sx/np.sqrt(n),
            (support[:,2]@(a*a-b*b))/sz, np.sqrt(n)/20-1,
            .02*d@da,.02*d@db,.02*d@(da*db),.02*d@(e[:,2]**2)]
    # Node and edge dictionaries are fixed geometry, shared by all arms.
    d2=np.minimum.reduce([(a-q)**2+(b-r)**2 for q in (-1,1) for r in (-1,1)])
    corner=np.exp(-4*d2)
    phi=np.column_stack((np.ones(n),a,b,a*b,a*a,b*b,a*a*b,a*b*b,a*a*b*b,
                         h,h*a,h*b,h*a*b,h*a*a,h*b*b,corner,corner*a,corner*b))
    scale=P*L/EA*(.12*kind[0]+.016*(1-kind[0]))
    U=block(phi*strength[:,None])[f]*scale
    ans=dict(g=g,pool=pool/P,free=f,fixed=c,U=U)
    if heads:
        kinde=x["member_role"]
        web=~np.isin(kinde,["upper_chord","lower_chord"])
        orient=(abs(e[:,0])>abs(e[:,1])).astype(float)
        edge=np.column_stack((np.ones(m),da,db,da*db,da**2,db**2,da**2*db**2,
                       .5*(corner[i]+corner[j]),(degree[i]+degree[j])/16,
                       np.maximum(support[i,2],support[j,2])))
        axis=np.column_stack([((kinde==q)&(orient==o)).astype(float)
                            for q in ("upper_chord","lower_chord") for o in (0,1)]+
                            [web,web*np.sign(e[:,0]*e[:,2]),web*np.sign(e[:,1]*e[:,2]),web*np.sign(e[:,0]*e[:,1])])
        N=np.einsum("ij,ik->ijk",axis,edge).reshape(m,-1)*(1-d[:,None])*P*.10
        cornerXY=np.isclose(abs(a),1)*np.isclose(abs(b),1)
        reaction=np.column_stack((np.ones(n),a,b,a*b,a*a,b*b,a*b*b,a*a*b,cornerXY,cornerXY*a,cornerXY*b,cornerXY*a*b))
        T=block(reaction)[c]*(P/np.maximum(1,support.sum(0)[c%3,None]))
        ans.update(N=N,T=T)
    return ans
def code(G,F):
    z=np.zeros_like(F);z[:,G["free"]]=F[:,G["free"]]
    return (G["pool"].T@z.reshape(len(z),-1,3)).reshape(len(z),-1)
WIDTH=48
def init(seed,G,recovered):
    rng=np.random.default_rng(seed)
    W=[rng.normal(0,.18,(G["pool"].shape[1]*3,WIDTH)),rng.normal(0,.28,(len(G["g"]),WIDTH))]
    for name in (["U"] if recovered else ["U","N","T"]):
        W.append(rng.normal(0,.004,(WIDTH,G[name].shape[1])))
    return W
def encode(W,z,g):
    gate=np.tanh(g@W[1]);y=z@W[0]
    return (1+gate)*y,y,gate
def predict(G,W,F,x,k,same=False):
    h=encode(W,code(G,F),G["g"])[0]
    u=(h@W[2])@G["U"].T
    if len(W)==3 or same:return recover(x,k,F,u)[0]
    return [u,(h@W[3])@G["N"].T,(h@W[4])@G["T"].T-F[:,G["fixed"]]]
def rel(a,b,j):
    return norm(a-b,axis=-1)/np.maximum(norm(b,axis=-1),FLOOR[j])
def cases(t):
    return [HD,"H__basis__W+X"]+D
