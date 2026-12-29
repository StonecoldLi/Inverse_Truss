"""Saturating design objective, greedy and exchange algorithms. All indices internal are 0 based."""
from core import *
from envelope import inputs
def scaled(m):
 X=m.x[m.nodes]
 return (X-X.min(0))/np.maximum(np.ptp(X,axis=0),1.e-5)
def spread(m,k=4):
 # Uniform x, then central y among upper nodes. Tie break by node id.
 X=scaled(m);pool=np.flatnonzero(np.isin(m.nodes,m.top))
 sel=[]
 for x in (np.arange(k)+.5)/k:
  a=(X[pool,0]-x)**2+(X[pool,1]-.5)**2
  if len(sel):a[np.isin(pool,sel)]=np.inf
  if not np.isfinite(a).any():return far(m)[:k]
  sel.append(pool[a.argmin()])
 return np.array(sel)
def far(m):
 X=scaled(m);L=[]
 d=-((X-.5)**2).sum(1)
 for _ in range(len(X)):
  i=d.argmax();L.append(i);v=((X-X[i])**2).sum(1)
  d=v if len(L)==1 else np.minimum(v,d)
  d[L]=-np.inf
 return np.array(L)
def objective(x,w):return 1.-w@(1./(x+1))
def gains(T,x,w):
 # Exact gain under f(z)=z/(1+z)
 h=x+1;v=w/h
 if len(T)==1:return np.atleast_1d(v.sum()-v@(1/(T[0]+h)))
 return v.sum()-(1/(T+h))@v
def greedy(T,w,p,seed=()):
 # Lazy greedy. Monotonic decreasing gains allow reuse of stale upper bounds.
 z=np.zeros_like(w);left=np.arange(len(T))
 if len(seed):
  z+=T[list(seed)].sum(0);left=np.setdiff1d(left,seed)
 order=list(seed);upper=np.full(len(T),np.inf)
 while len(order)<p:
  if p-len(order)==1 and len(left)==1:order.append(left[0]);break
  left=left[np.argsort(-upper[left],kind='stable')]
  pos=0;batch=min(16,len(left)) if np.isfinite(upper[left[0]]) else min(len(left),256)
  best=-np.inf;idx=None
  while pos<len(left) and upper[left[pos]]>best+1.e-14:
   ii=left[pos:pos+batch]
   u=gains(T[ii],z,w)
   upper[ii]=u
   j=u.argmax()
   if u[j]>best:best=u[j];idx=ii[j]
   pos+=batch;batch=min(256,batch*2)
  order.append(idx);left=left[left!=idx];z+=T[idx]
 return np.array(order)
def swaps(T,w,idx,steps=5,drop=5):
 idx=idx.copy()
 if len(idx)==len(T):return idx
 total=T[idx].sum(0)
 for _ in range(steps):
  others=np.setdiff1d(np.arange(len(T)),idx)
  cost=(1/(1+np.maximum(0,total-T[idx])))@w - w@(1/(1+total))
  best=1.e-11;hit=None
  for j in np.argsort(cost)[:drop]:
   z=np.maximum(total-T[idx[j]],0)
   a=gains(T[others],z,w)-cost[j]
   b=a.argmax()
   if a[b]>best:best=a[b];hit=(j,others[b])
  if hit is None:break
  j,u=hit;total=np.maximum(0,total+(T[u]-T[idx[j]]));idx[j]=u
 return idx
def numc(m):return 2*np.log(len(m.w)/.10)
class Design:
 def __init__(self,m,P,sigma,axes,r=4,k=4):
  self.m=m;self.w=m.w;self.k=k
  self.A,self.B=inputs(m,P,sigma,r,axes)
  self.A/=(1-.175*m.rho)**2*numc(m)
  self.n=len(self.A);self.h=len(m.w)
  self.P=P;self.sd=sigma;self.axes=axes;self.r=r
 def energy(self,s,l):return self.A[s].sum(0)*self.B[l].sum(0)
 def asdict(self,s,l):
  return dict(**fixed_input(self.m,s,l,self.P,self.axes),sigma=self.sd,r=self.r,k=len(l),p=len(s),n=self.n,scalar_reads=2*self.r*len(s)*len(self.axes)*len(l))
 def stations(self,l,p=None,scale=1.,nswap=0):
  if p is None:p=self.n
  if p==self.n and nswap>0:return np.arange(p)
  T=self.A*(self.B[l].sum(0)/scale)
  s=greedy(T,self.w,p)
  return swaps(T,self.w,s,nswap) if nswap else s
 def loads(self,site=None,scale=1.,start=None,steps=6):
  A=self.A.sum(0) if site is None else self.A[site].sum(0)
  T=self.B*(A/scale)
  if start is None:start=greedy(T,self.w,self.k)
  return swaps(T,self.w,start,steps,self.k)
 def improve(self,l,p,scale=1.,it=3,stat=4):
  s=self.stations(l,p,scale,stat)
  for t in range(it):
   ll=self.loads(s,scale,l)
   if set(ll)==set(l):break
   l=ll;ss=self.stations(l,p,scale,stat)
   if objective(self.energy(ss,l)/scale,self.w)>=objective(self.energy(s,l)/scale,self.w):s=ss
   else:s=swaps(self.A*(self.B[l].sum(0)/scale),self.w,s,stat)
  return s,l
 def starts(self):
  out=[]
  for scale in [1.,.24,4.,.06]:
   l=self.loads(scale=scale)
   if not any(set(l)==set(old) for old in out):out.append(l)
  return out
def parse(d):
 m=stage(d['g']);s,l=indices(m,d);P=d['P_kN'];axes=d['axes'];sig=d['sigma'];r=d['r']
 base=fixed_input(m,s,l,P,axes)
 if d.get('adjusted',False):
  x=np.asarray(d['down_kN']);assert x.shape==(len(l),)and (x>0).all() and (x<=base['down_kN']).all()
  base['down_kN']=d['down_kN']
 assert base=={k:d[k] for k in ('g','P_kN','axes','load_nodes1','stations1','down_kN')}
 assert len(set(s))==len(s) and len(set(l))==len(l)
 return m,s,l,P,axes,sig,r
def templ(d):return fullT(*parse(d),values=d['down_kN'])

