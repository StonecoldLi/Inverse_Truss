"""03 static H. No FE solve, target or response-based normalization in prediction."""
import os,sys,csv,io,json,hashlib,time,platform
for var in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
from pathlib import Path
from itertools import product
from collections import Counter,defaultdict
from time import perf_counter as now
import numpy as np
from numpy.linalg import norm
import scipy,scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra
import psutil
R=Path(__file__).resolve().parent
S=R.parent; OLD=S.parent/'stage_2/03'
sys.path[:0]=[str(S/'02'),str(OLD),str(S/'00')]
from view02 import View
import ops as o
import train as legacy
sys.path.insert(0,str(S/'00'))
from metrics import metric
assert __debug__ and legacy.BATCH==16 and legacy.LR==.001
A=('B00','B01','B10','B11')
seeds=(11,29,47); Q='uNR'; H=4; width=64; K=16
train=View('train');select=View('select');dev=View('dev')
tr=list(train.tags);dv=list(dev.tags);sel=list(select.tags)
keys=list(train.keys(tr[0]));evalkeys=list(dev.keys(dv[0]))
basic=keys[:8];templates=keys[8:38];inner=['S350','S650','W200','W400']
sample=['dev_F1_S%d_01'%s for s in (1,3,5)]
def rows(p):
    with (R/p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def read(p):return json.loads((R/p).read_bytes())
def sha(p):return hashlib.sha256((R/p).read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def save(p,b):
    p=R/p;p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        if p.read_bytes()!=b:raise ValueError('different existing file '+str(p))
        return
    tmp=p.with_suffix(p.suffix+'.part')
    with tmp.open('xb') as f:f.write(b)
    tmp.rename(p)
def dump(p,d):save(p,json.dumps(d,ensure_ascii=False,allow_nan=False,indent=2,default=lambda a:a.tolist()).encode('utf8'))
def table(p,rs):
    rs=list(rs);assert rs
    b=io.StringIO(newline='')
    w=csv.DictWriter(b,fieldnames=list(dict.fromkeys(k for r in rs for k in r)))
    w.writeheader();w.writerows(rs);save(p,b.getvalue().encode('utf-8-sig'))
def pack(p,**data):
    b=io.BytesIO();np.savez(b,**data);save(p,b.getvalue())
def load(p):
    with np.load(R/p,allow_pickle=False) as z:return dict(z)
def check(a,b,why,tol=1e-10,floor=1e-12):
    v=norm(a-b)/max(norm(b),floor)
    assert v<=tol,(why,v)
    return float(v)
def meta(t):
    _,family,scale,_=t.split('_')
    return dict(tag=t,family=family,scale=scale,cohort='ID' if t in sel else 'large' if t in dv else 'train')
def graph(x):
    k=x['E_Pa']*x['area_m2']/x['length_m']
    return o.graph(dict(x,H__E=x['E_Pa'],H__A=x['area_m2']),k)
def distance(x,source):
    n=len(x['xyz_m']);i,j=x['connectivity'].T
    D=sp.csr_matrix((np.ones(len(i)),(i,j)),shape=(n,n))
    if len(source)==0:return np.full(n,np.inf)
    return dijkstra(D,directed=False,indices=source,min_only=True,unweighted=True)
def sources(x,f):
    a=x['free']
    return np.unique(a[f[a]!=0]//3)
def reach(x,f):
    d=distance(x,sources(x,f))
    return [d[x['free']//3],d[x['connectivity']].min(1),d[x['fixed']//3]]
def gate(W,g):
    # Four independently learned graph gates. The same scalar acts on the four
    # channels of a bank at all nodes; it commutes with that bank's linear map.
    h=np.tanh((g@W[5]).reshape(-1,H,K))
    return 1+.5*h,h
def init(seed,G,local):
    W=o.init(seed,G,False)
    if local:
        rng=np.random.default_rng(np.random.SeedSequence([3103,103,seed]))
        W.append(rng.normal(0,.08,(len(G['g']),H*K)))
        W.extend(rng.normal(0,.002,K) for _ in Q)
    return W
def features(x,F,gates=None,trace=None):
    """16 vector+scalar banks. Only free node forces seed these block-sparse updates.
    No stiffness matrix iteration or equilibrium target. F shape [loads,3*nodes].
    Optional explicit gates for the unfactored audit path.
    """
    xyz=x['xyz_m'];n=len(xyz);m=len(F)
    i,j=x['connectivity'].T
    l=x['length_m'];e=(xyz[j]-xyz[i])/l[:,None]
    k=x['E_Pa']*x['area_m2']/l
    scale=k.mean();ratio=k/scale
    mask=np.zeros(n*3);mask[x['fixed']]=1
    support=mask.reshape(n,3)
    pos=2*(xyz-xyz.min(0))/np.maximum(np.ptp(xyz,axis=0),1e-9)-1
    a,b,z=pos.T
    top=np.zeros(n);top[np.unique(x['connectivity'][x['member_role']=='upper_chord'])]=1
    Z=np.zeros_like(F);Z[:,x['free']]=F[:,x['free']]
    Z=Z.reshape(m,n,3)
    # Fixed direction kernels vary by bank. Opposite edge traversal changes
    # the sign of odd projections, retaining endpoint reversal invariance.
    deg=np.bincount(np.r_[i,j],minlength=n)
    dg=np.sqrt(deg[i]*deg[j])
    eye=np.eye(3);ee=e[:,:,None]*e[:,None,:]
    U=[];N=[];T=[]
    for c in range(K):
        mode=c%4;g=c//4
        s=(1.,.6,-.35,.25)[mode]
        axis=np.array([[0,0,1],[1,0,0],[0,1,0],[0,0,1.]])[g]
        factor=(1+(.0,.25,-.25,.35)[mode]*z+.12*(a*a+b*b-1)*g/3+.15*(top-.5)*g)
        h=np.empty((n,4,m))
        h[:,:3,:]=(Z*factor[None,:,None]).transpose(1,2,0)
        h[:,3,:]=(Z@axis).T*factor[:,None]
        # local anisotropic linear node update and one-hop edge kernel
        w=(ratio**(0,.5,1,-.5)[g])/dg
        block=np.empty((len(i),4,4))
        block[:,:3,:3]=((1.,.2,.45,-.1)[mode]*eye+
                          (0.,1.7,-1.2,2.)[mode]*ee)
        block[:,3,3]=(.65,.85,-.6,.55)[mode]
        block[:,3,:3]=e*(.1+.15*g)
        block[:,:3,3]=e*(.15+.14*mode)
        block*=w[:,None,None]
        rev=block.copy();rev[:,3,:3]*=-1;rev[:,:3,3]*=-1
        diagonal=np.ones((n,4))*s
        diagonal[:,:3]*=(1-.4*support)
        diagonal[:,3]+=.08*z
        edge=np.concatenate((block,rev))
        ii=4*np.r_[j,i][:,None]+np.arange(4);jj=4*np.r_[i,j][:,None]+np.arange(4)
        M=sp.coo_matrix((edge.ravel(),(np.repeat(ii,4,axis=1).ravel(),np.tile(jj,(1,4)).ravel())),shape=(4*n,4*n)).tocsr()
        M.eliminate_zeros()
        for layer in range(H):
            h=(M@h.reshape(4*n,m)).reshape(n,4,m)+diagonal[:,:,None]*h
            h*=.68
            if gates is not None:h*=gates[layer,c]
            if trace is not None:
                trace[layer]=np.maximum(trace[layer],abs(h).max((1,2)))
        v=h[:,:3].transpose(2,0,1)
        U.append((v*(1+.25*z[:,None])).reshape(m,-1)[:,x['free']]*(4/scale))
        T.append((v*(-1-.2*support)).reshape(m,-1)[:,x['fixed']])
        edge_head=np.einsum('emd,md->em',v[:,j]-v[:,i],e)
        edge_head+=(h[i,3]+h[j,3]).T*(.06*g)*(e[:,2]**2+.15)
        N.append(edge_head*ratio)
    return [np.stack(a,axis=2) for a in (U,N,T)]
def prediction(x,G,F,W,local=True,global_on=True,features0=None,explicit=False):
    if global_on:
        h=o.encode(W,o.code(G,F),G['g'])[0]
        pred=[(h@w)@G[q].T for q,w in zip('UNT',W[2:5])]
    else:pred=[np.zeros((len(F),len(G[q]))) for q in 'UNT']
    if local and len(W)>5:
        a=gate(W,G['g'])[0][0]
        L=features(x,F,a if explicit else None) if features0 is None else features0
        for q in range(3):pred[q]+=L[q]@(W[6+q]*(1 if explicit else a.prod(0)))
    pred[2]-=F[:,x['fixed']]
    return pred
def legacy_half(t):
    assert t in dv
    from reader import Library
    old=Library('dev')
    x=old.inputs(t)
    path=old.folder/t/'main_y.npz'
    assert sha(path)==old.items[t]['labels_sha']
    with np.load(path,allow_pickle=False) as z:n=z['H__basis__S_half_N']
    return x['H__basis__S_half_F'].ravel(),n,x


