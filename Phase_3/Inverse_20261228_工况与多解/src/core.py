"""Pinned trusses in SI units. Working definitions and deterministic record utilities."""
import math,hashlib,csv,json,sys,os,time
from pathlib import Path
from types import SimpleNamespace as NS
from collections import Counter
import numpy as np
from scipy.sparse import csr_matrix,diags
from scipy.sparse.linalg import splu
from scipy.stats import beta
from scipy.special import ndtr,ndtri,logsumexp
if not __debug__:raise RuntimeError('Assertions are required. Do not run with -O.')
ROOT=Path(__file__).resolve().parents[1]
D=Path(os.getenv('P3_OUT',ROOT)).resolve()
R=D/'run';K=D/'核查';T=D/'结果';L=ROOT/'plans';N=ROOT.parent/'Inverse_20261226';OLD=ROOT.parent/'Chapter4_精编与复核_20261227'
for p in [R,K,T]:p.mkdir(exist_ok=True,parents=True)
allg=[*range(25,55),*range(100,110)]
anchors=[25,35,45,100]
def fam(g):return 'cyl' if g<35 else 'sphere' if g<45 else 'flat' if g<55 else 'truss'
def read(p):return Path(p).read_text(encoding='utf-8-sig')
def J(p):return json.loads(read(p))
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for s in iter(lambda:f.read(1<<20),b''):h.update(s)
 return h.hexdigest()
def dum(p,x):
 Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=1,allow_nan=False,default=lambda z:z.tolist() if hasattr(z,'tolist') else str(z)),encoding='utf8')
def rows(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def tab(p,data):
 seq=list(data);assert seq,p
 with Path(p).open('w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in seq for k in r)));w.writeheader();w.writerows(seq)
def pick(x,**kw):
 a=[i for i in x if all(str(i[k])==str(y) for k,y in kw.items())];assert len(a)==1,(kw,len(a));return a[0]
def rng(*seed):return np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261228,*seed])))
def cp(h,n,tail=.025):
 assert 0<=h<=n and n>0 and 0<tail<.5
 return 0. if h==0 else float(beta.ppf(tail,h,n-h+1)),1. if h==n else float(beta.isf(tail,h+1,n-h))
def metric(fa,hits,nh,nd,items):
 tail=.05/(2*items);lo,hi=cp(hits,nd,tail);alo,ahi=cp(fa,nh,tail)
 return dict(nh=nh,fa=int(fa),alpha=fa/nh,alo=alo,ahi=ahi,nd=nd,hits=int(hits),R3=hits/nd,lo=lo,hi=hi,joint=int(lo>=.80 and ahi<=.05),M=items)
def npz(p):
 with np.load(p,allow_pickle=False) as h:return NS(**dict(h))
def store(p,**data):
 with Path(p).open('xb') as f:np.savez_compressed(f,**data)
 return digest(p)
def integrity(base):
 return {p.relative_to(base).as_posix():digest(p) for p in sorted(base.rglob('*')) if p.is_file()}
def checkdir(base,seal):
 assert integrity(base)==seal,('integrity',str(base))
def weight(role):
 _,i,n=np.unique(role,return_inverse=True,return_counts=True)
 assert len(n)==3
 return 1/(3*n[i.ravel()])
def base_model(g):
 p=ROOT/f'input/G{g}.npz'
 assert digest(p)==J(ROOT/'input/hashes.json')[str(g)]
 return npz(p)
def prepare(M):
 x,c,free=M.x,M.c,M.free
 m=M.m=len(c);n=M.n=len(x)
 a=x[c[:,1]]-x[c[:,0]];M.L=np.linalg.norm(a,axis=1);a/=M.L[:,None]
 M.Bfull=csr_matrix((np.c_[-a,a].ravel(),(3*c[:,:,None]+np.arange(3)).ravel(),np.arange(0,6*m+1,6)),shape=(m,x.size))
 B=M.B=M.Bfull[:,free].tocsr();M.fixed=np.setdiff1d(np.arange(x.size),free)
 k=M.k=M.E*M.A/M.L
 M.K=(B.T@diags(k)@B).tocsc();lu=M.lu=splu(M.K)
 M.w=weight(M.role);M.z=np.flatnonzero(free%3==2)
 M.nodes=free[M.z]//3
 M.xyz=np.searchsorted(free,3*M.nodes[:,None]+np.arange(3))
 assert np.array_equal(free[M.xyz],3*M.nodes[:,None]+np.arange(3))
 M.top=np.unique(c[M.role=='upper_chord'])
 M.Nsite=len(M.z)
 M.V=np.ascontiguousarray(lu.solve(B.T.toarray(order='F')))
 M.rho=k*np.asarray(B.multiply(M.V.T).sum(axis=1)).ravel()
 assert (M.rho>0).all() and (M.rho<=1+1e-9).all() and abs(M.rho.sum()-len(free))<1e-6
 return M
def model(g):
 x=base_model(g);x.g=int(g);x.family=fam(g);return prepare(x)
def forces(M,idx,fkN):
 F=np.zeros((len(M.free),len(idx)));F[M.z[idx],np.arange(len(idx))]=-1000*np.asarray(fkN)
 return F
def direct(M,F,ix=(),d=(),thermal=None,support=None):
 k=M.k.copy()
 if len(ix):k[np.asarray(ix,dtype=int)]*=1-np.asarray(d)
 t=np.zeros((M.m,F.shape[1])) if thermal is None else thermal
 if support is not None:
  t=t-M.Bfull[:,M.fixed]@support
 B=M.B;U=splu((B.T@diags(k)@B).tocsc()).solve(F+B.T@(k[:,None]*t))
 return U,k[:,None]*(B@U-t)
def findrows(M,station,axes):
 if axes=='XYZ':return M.xyz[station].reshape(-1)
 if axes=='Z':return M.z[station]
 if isinstance(axes,str):return M.xyz[station,['XYZ'.index(k) for k in axes]]
 return M.xyz[station,np.asarray(axes)]
def stage(g,sub='vertical'):
 path=R/sub/f'G{g}.npz'
 if not path.exists() and sub=='vertical':
  from nominal import one
  return one(g)
 return npz(path)
def cap(M,P):return np.minimum(M.limit,P)
def fullT(M,site,loads,P,axes,sig,r=4,values=None):
 # M.V and M.N1 include *all* free DOFs and point loads per kN respectively.
 ii=findrows(M,np.array(site),axes)
 H=M.V[ii]*1e6*np.sqrt(r/2)/sig
 v=cap(M,P)[loads]if values is None else np.asarray(values)
 assert (v>0).all()and (v<=cap(M,P)[loads]+1.e-10).all()
 J=M.N1[loads]*v[:,None]
 return (J[:,None,:]*H[None,:,:]).reshape(-1,len(M.c)).T.copy()
def fixed_input(M,site,loads,P,axes='XYZ'):
 v=cap(M,P)[loads];loadpoints=M.nodes[loads];F=forces(M,loads,v)
 return dict(g=int(M.g),P_kN=P,load_nodes1=(loadpoints+1).tolist(),down_kN=v.tolist(),stations1=(M.nodes[site]+1).tolist(),axes=axes)
def indices(M,z):return (np.searchsorted(M.nodes,np.asarray(z['stations1'])-1),np.searchsorted(M.nodes,np.asarray(z['load_nodes1'])-1))


def rule_file(name,writing=False):
 # Each independent rerun stores its own calibrated outputs. Examples otherwise read the distributed frozen rules.
 if name not in ('C3_rules.json','C4_rules.json','geometry_rules.json','EB_rules.json','EC_rules.json','ED_rules.json'):raise ValueError('Unexpected rule file.')
 local=D/'input'/name
 if writing:
  local.parent.mkdir(parents=True,exist_ok=True)
  return local
 return local if local.is_file()else ROOT/'input'/name

