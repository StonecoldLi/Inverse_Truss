"""Valid numerical upper bounds for the list-three task, under a prescribed load and sensor menu.
No outcome data enter. Optimization locates useful affine bounds. Each individual support is valid
even if optimization is stopped early. All nonnegative slope and intercept inequalities checked.
"""
from core import *
from functools import lru_cache
def bestq(D,a):
 # For q in [0,.05] maximize Phi(Phi^-1(q)+D)-a*q, read the D=0 limit separately.
 z0=ndtri(.05)
 if not a:return ndtr(z0+D)
 z=np.minimum(z0,-np.log(a)/np.maximum(D,1e-18)-D/2)
 value=ndtr(z+D)-a*ndtr(z)
 return np.where(D<=0,.05*max(1-a,0),np.maximum(0,value))
@lru_cache(maxsize=2048)
def hull(code,n,lam,grid,bins,levels):
 # D = (d/.175)/(1-rho d) sqrt(e), monotonically increasing in each argument.
 rho=code/levels
 e=np.r_[0.,np.geomspace(.000001,512.,grid)]
 d=.10+.15*np.arange(1,bins+1)/bins
 a=lam*3*n
 s=(d/.175)/(1-d*rho)
 # At each interval left endpoint bound the whole interval by its right endpoint.
 y=np.r_[bestq(np.sqrt(e[1:,None])*s[None],a).mean(1),1.]+1.e-12
 # Least concave majorant of {e,y}. Upper envelope of staircase via lower envelope of affine supports.
 ids=[]
 for j in range(len(e)):
  while len(ids)>1:
   h,i=ids[-2:]
   if (y[i]-y[h])*(e[j]-e[i])>(y[j]-y[i])*(e[i]-e[h]):break
   ids.pop()
  ids.append(j)
 b=np.maximum(0,np.r_[np.diff(y[ids])/np.diff(e[ids]),0.])
 c=np.max(y[None,:]-b[:,None]*e[None,:],axis=1)+1.e-12
 assert np.all(b>=0) and c[-1]>=1. and np.min((b[:,None]*e+c[:,None])-y)>-1.e-10
 return e[ids],b,c
class Power:
 def __init__(self,m,lam,grid=168,bins=32,levels=10):
  self.lam=lam; self.w=m.w
  n=np.rint(1/(3*self.w)).astype(int);assert np.max(abs(self.w-1/(3*n)))<1e-12
  code=np.ceil(levels*m.rho).astype(int)
  assert code.max()<=levels+1 and code.min()>=0
  self.parts=[]
  for k in np.unique(np.c_[code,n],axis=0):
   ix=np.flatnonzero((code==k[0])&(n==k[1]))
   self.parts.append((ix,*hull(int(k[0]),int(k[1]),lam,grid,bins,levels)))
 def tangent(self,x):
  b=np.zeros_like(self.w);a=np.zeros_like(b)
  for ix,e,v,u in self.parts:
   j=np.searchsorted(e,x[ix],side='right')-1
   b[ix]=v[j];a[ix]=u[j]
  return self.w@a+.15*self.lam,b*self.w
def inputs(m,P,sigma,r,axes='XYZ',eta=0.):
 V2=(m.V[m.xyz]**2).sum(1) if axes=='XYZ' else m.V[m.z]**2
 A=np.ascontiguousarray(V2*((.175e6/sigma)**2*r/(2*(1+(r-1)*eta))))
 B=np.ascontiguousarray((m.N1*cap(m,P)[:,None])**2)
 return A,B
def top(n,x):return np.argpartition(x,-n)[-n:]
def topv(p,a):
 if p==len(a):return a.sum(0)
 return np.partition(a,-p,axis=0)[-p:].sum(0)
def loadonly(U,k,H,it=15):
 # U rows give the squared distances of each possible trial at .175 (before the rho factor).
 # Common k distinct loading points, or common p distinct stations in the dual problem.
 x=U.mean(0)*k
 best=1.;arg=0
 for t in range(it):
  C,b=H.tangent(x)
  h=U@b
  j=top(k,h);ub=C+h[j].sum()
  if ub<best:best=ub;arg=t
  a=U[j].sum(0)
  if (a-x)@b<1.e-6:break
  # diminishing steps in a feasible fractional design. Not used for formal optimality.
  x=x+2./(t+4)*(a-x);x=np.maximum(0,x)
 return dict(upper=min(1.,best+1.e-7),iteration=arg)
def joint(A,B,p,k,H,it=25):
 # Outer relaxations. At most p stations per loading, or k loadings per station.
 x=A.mean(0)*p*B.mean(0)*k
 best=1.;arg=-1
 for t in range(it):
  C,b=H.tangent(x)
  s=B@(A*b).T
  order=np.argpartition(s,-p,axis=1)[:,-p:]
  sp=np.take_along_axis(s,order,axis=1).sum(1)
  ids=top(k,sp)
  order2=np.argpartition(s,-k,axis=0)[-k:]
  sq=np.take_along_axis(s,order2,axis=0).sum(0)
  ix=top(p,sq)
  if sp[ids].sum()<sq[ix].sum():
   ub=C+sp[ids].sum()
   v=(B[ids]*A[order[ids]].sum(1)).sum(0)
  else:
   ub=C+sq[ix].sum()
   v=(A[ix]*B[order2[:,ix]].sum(0)).sum(0)
  assert abs(ub-C-v@b)<1e-7
  if ub<best:best=ub;arg=t
  x=np.maximum(0,x+2./(t+4)*(v-x))
 return dict(upper=min(1.,best+1.e-7),iteration=arg)
def compute(m,A,B,p,k,method='load',H=None,it=20):
 if method=='load':U=B*topv(p,A)
 if method=='sensor':U=A*topv(k,B)
 cand=[]
 for h in H:
  if method=='both':v=joint(A,B,p,k,h,it)
  else:v=loadonly(U,k if method=='load' else p,h,it)
  cand.append(dict(mode=method,lam=h.lam,**v))
 return min(cand,key=lambda z:z['upper'])
def fixed(m,A,B,p,k,H):
 x=A.sum(0)*B.sum(0)
 return min(min(1,a+x@b+1e-7) for a,b in (h.tangent(x)for h in H))
def fast(m):
 return [Power(m,l)for l in [.035,.16,.48]]
def dense(m):
 return [Power(m,l,360,96,20) for l in [.008,.024,.055,.105,.18,.32,.65]]
def run(gs,tag):
 data=[]
 for g in gs:
  m=stage(g);t0=time.perf_counter()
  H=fast(m);n=len(m.z)
  for P in [2.5,10.,50.,80.]:
   for axes in ['Z','XYZ']:
    A,B=inputs(m,P,1.25,4,axes)
    U=B*A.sum(0)
    for sd in [1.25,5.,10.,50.]:
     best=min([dict(**loadonly(U*(1.25/sd)**2,4,h,14),lam=h.lam)for h in H],key=lambda z:z['upper'])
     data.append(dict(g=g,family=fam(g),P=P,axes=axes,sigma=sd,r=4,n=n,k=4,**best,excluded=int(best['upper']<.8)))
  tab(T/(tag+'.csv'),data)
  print(g,n,' '.join('%.3f'%x['upper'] for x in data[-32:] if x['axes']=='XYZ' and x['sigma'] in (1.25,5.0)),'time',round(time.perf_counter()-t0,2),flush=True)
if __name__=='__main__':run(allg if len(sys.argv)==1 else list(map(int,sys.argv[1:])), 'envelope' if len(sys.argv)==1 else 'envelope_trial')

