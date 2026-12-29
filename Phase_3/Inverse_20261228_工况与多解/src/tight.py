"""Refine the NP power inequality, sharing q between all severities. See plans/A2.md."""
from envelope import *
import itertools
from functools import lru_cache
def capq(t,rho,n,lam,bins):
 # sqrt(e) at *upper* endpoints, e from inputs
 d=.1+.15*np.arange(1,bins+1)/bins
 F=t[:,None]*(d/.175/(1-rho*d))[None,:]
 a=lam*3*n
 z0=np.full(len(t),ndtri(.05))
 if a==0:return ndtr(z0[:,None]+F).mean(1)
 low=np.full(len(t),-18.);high=z0.copy()
 # A maximizing q is in [Phi(low),Phi(high)], with low=-inf if left endpoint unchanged
 for _ in range(23):
  z=(low+high)/2
  pos=np.exp(np.minimum(300,(-z[:,None]-.5*F)*F)).mean(1)>a
  low[pos]=z[pos];high[~pos]=z[~pos]
 # If Phi(low) underflows, using 0 for that tiny cost is conservative.
 lhs=ndtr(low);lhs[low<=-18.]=0
 val=ndtr(high[:,None]+F).mean(1)-a*lhs
 return np.maximum(0,val)+1e-10
def support(e,y):
 ids=[]
 for j in range(len(e)):
  while len(ids)>1:
   a,b=ids[-2:]
   if (y[b]-y[a])*(e[j]-e[b])>(y[j]-y[b])*(e[b]-e[a]):break
   ids.pop()
  ids.append(j)
 b=np.maximum(0,np.r_[np.diff(y[ids])/np.diff(e[ids]),0.])
 c=np.max(y[None,:]-b[:,None]*e,axis=1)+1e-10
 assert np.min(b[:,None]*e+c[:,None]-y)>=-1e-10
 assert (b>=0).all() and c[-1]>=1.
 return e[ids],b,c
@lru_cache(maxsize=3000)
def gridpower(code,n,lam,grid,bins,levels):
 t=np.linspace(0,13,grid+1)
 y=np.r_[capq(t[1:],code/levels,n,lam,bins),1.+2e-10]
 return y,support(t**2,y)
class Tight(Power):
 def __init__(self,m,lam,grid=260,bins=64,levels=10):
  self.lam=lam;self.w=m.w;self.params=grid,bins,levels
  n=np.rint(1/(3*self.w)).astype(int)
  assert np.max(abs(self.w-1/(3*n)))<1.e-12
  code=np.ceil(levels*m.rho).astype(int);self.parts=[];self.tab=[]
  for k in np.unique(np.c_[code,n],axis=0):
   ix=np.flatnonzero((code==k[0])&(n==k[1]))
   y,(e,b,c)=gridpower(int(k[0]),int(k[1]),lam,grid,bins,levels)
   self.tab.append((ix,y*self.w[ix[0]]));self.parts.append((ix,e,b,c))
 def lines(self,x):
  b=np.zeros_like(self.w);a=np.zeros_like(b)
  for ix,e,v,u in self.parts:
   j=np.searchsorted(e,x[ix],side='right')-1
   b[ix]=v[j];a[ix]=u[j]
  return self.w*a,self.w*b
 def bound(self,X):
  grid=self.params[0]
  i=np.minimum(grid,np.floor(np.sqrt(X)*(grid/13))).astype(np.int32)
  z=np.full(len(i),.15*self.lam+1e-7)
  for ix,y in self.tab:z+=y[i[:,ix]].sum(1)
  return np.minimum(1.,z)
def enumerate_g100(P,sd,axes,p,suffix=''):
 g=100;m=stage(g);A,B=inputs(m,P,sd,4,axes)
 ls=np.array(list(itertools.combinations(range(len(A)),4)));ss=np.array(list(itertools.combinations(range(len(A)),p)))
 print('enum',P,sd,axes,p,len(ls),len(ss))
 hs=[Tight(m,l,520,112,24)for l in [.026,.053,.094,.15,.23,.35,.5,.68]]
 U=A[ss].sum(1);V=B[ls].sum(1)
 report=[];fx=R/'enum';fx.mkdir(exist_ok=True)
 for j,u in enumerate(U):
  mat=u*V
  sig=np.sqrt(mat)/(1-.175*m.rho)[None,:]
  estimate=(ndtr(sig-2.95)@m.w)
  bd=np.stack([h.bound(mat) for h in hs])
  lim=bd.min(0);la=bd.argmin(0)
  for k in range(len(ls)):
   report.append((j,k,estimate[k],lim[k],hs[la[k]].lam))
 a=np.asarray(report)
 tag=f"enum_G100_P{P:g}_s{sd:g}_{axes}_p{p}"+suffix
 np.savez_compressed(fx/(tag+'.npz'),results=a,loads=m.nodes[ls]+1,stations=m.nodes[ss]+1)
 k=a[:,3].argmax()
 print(tag,'max estimated',a[:,2].max(),'max upper',a[k],(a[:,3]>=.80).sum(),'remain')
 dump=dict(tag=tag,layouts=len(a),remaining=int((a[:,3]>=.8).sum()),max_upper=a[k,3],max_proxy=a[:,2].max(),load_nodes1=m.nodes[ls[int(a[k,1])]]+1,stations1=m.nodes[ss[int(a[k,0])]]+1,params=hs[0].params)
 dum(T/(tag+'.json'),dump)
if __name__=='__main__' and sys.argv[1]=='enum':
 for p in [1,2]:enumerate_g100(10,1.25,'XYZ',p)
 enumerate_g100(10,5.,'XYZ',17)

