"""Refine the coefficient for a binary load or station with high leverage.
The condition with no nuisance may itself rule out designs, irrespective of the procedure used for inference.
"""
from grid_cut import *
def prep(a):
 group=np.c_[np.ceil(a.levels*a.m.rho),np.rint(1./(3*a.m.w))].astype(int)
 tabx=np.zeros((len(a.m.w),a.grid+1));groups=[]
 for c,k in np.unique(group,axis=0):
  ids=np.flatnonzero((group[:,0]==c)&(group[:,1]==k))
  y,h=gridpower(c,k,a.lam,a.grid,a.bins,a.levels)
  tabx[ids]=np.minimum(1.,y+2.e-9)
  groups.append((ids,c,k))
 a.power=tabx;a.groups=groups
 a.tt=np.linspace(0.,13.,a.grid+1)**2
 # Lookup of sup_t(psi(t)-q*t^2) over upper rectangles. The best interval at q shrinks as q rises.
 qv=np.geomspace(1.e-8,50.,2048);a.q=qv
 vals=np.empty((len(tabx),len(qv)))
 for ids,c,k in groups:
  values=np.max(tabx[ids[0]][None,:]-qv[:,None]*a.tt[None,:],axis=1)
  vals[ids]=np.minimum(1.,values+2.e-9)
  vals[ids,0]=1.
 a.vals=vals
def better(a,X,r,gg,z):
 q=X*a.s[r][None];f=lift(q)
 i,j=np.nonzero((q>1.)&(z[None]>1.e-10))
 w=q[i,j];c=.5*(z[j]*gg[j])/w
 loc=np.maximum(0,np.searchsorted(a.q,c)-1)
 alt=np.maximum(1.,2.+2.*(a.vals[j,loc]-1.)/z[j])
 f[i,j]=np.minimum(f[i,j],alt+1.e-10)
 return f
def choice(a,P,Q,allow):
 idx=a.m0;j=a.J;ix=np.arange(idx)
 u=(P@a.U).reshape(idx,j);v=(Q@a.V).reshape(idx,j)
 h=a.hh*(1.-.5*(u[:,:,None]+v[:,None,:]));h=h.reshape(idx,-1)
 row=np.argpartition(h,-allow,axis=1)[:,-allow:]
 best=np.ones(idx);r0=np.zeros(idx,int);s0=r0.copy();z0=np.zeros(idx)
 bestA=np.zeros_like(a.X);bestB=bestA.copy()
 for h0 in row.T:
  r,s=h0//j,h0%j;z=a.H[ix,r+s]
  gg=a.s[r]*a.s[s]
  x=better(a,a.X,r,gg,z);y=better(a,a.Y,s,gg,z)
  value=1.-z*(1.-.5*(P@x+Q@y));ok=value<best
  best[ok]=value[ok];r0[ok]=r[ok];s0[ok]=s[ok];z0[ok]=z[ok]
  bestA[:,ok]=x[:,ok];bestB[:,ok]=y[:,ok]
 w=.5*z0*a.m.w
 return r0,s0,z0, a.m.w@best+.15*a.lam,np.r_[bestA@w,bestB@w,1-z0@a.m.w+.15*a.lam]
def stronger(a,p,steps=200,allow=2,save=False,stop_at=.799,verbose=False):
 prep(a)
 n=a.n;k=a.k
 P=np.full(n,p/n);Q=np.full(n,k/n)
 hist=[];best=2.;lb=-1.;mix=np.zeros(2*n+1)
 for it in range(steps):
  r,s,z,low,v=choice(a,P,Q,allow)
  assert abs(np.r_[P,Q,1]@v-low)<1.e-9
  lb=max(lb,low)
  wt=2./(it+2.);mix+=wt*(v-mix)
  x,y,upper=assign(mix,n,k,p)
  if save:hist.append((r.astype(np.int16),s.astype(np.int16),z))
  if upper<best:
   b=it;best=upper;bm=mix.copy()
  if verbose and (it%100==0 or it==steps-1):print('iter',it,round(low,7),round(best,7),flush=True)
  if best<stop_at or not save and it>50 and lb>.803:break
  P*=1.-wt;Q*=1.-wt;P[x]+=wt;Q[y]+=wt
 return NS(upper=best+1.e-7,relax=lb,b=b,hist=hist[:b+1],coef=bm)
def run():
 out=[];t=time.perf_counter()
 for g,lam,pp in [(25,.145,[26,27,28]),(35,.21,[12,13]),(45,.13,[8,9])]:
  a=init(g,lam,grid=960,bins=128,levels=40,step=.2,low=-6.4,high=1.4)
  for p in pp:
   z=stronger(a,p,240)
   v=dict(g=g,p=p,k=a.k,r=a.r,lam=lam,upper=z.upper,inner=z.relax,iter=z.b)
   print(v,round(time.perf_counter()-t,1),flush=True)
   out.append(v);tab(K/'B24_非线性截断预试.csv',out)
if __name__=='__main__':run()
