"""Numerical upper bounds under allowed loading/measurement roles. Nominal no-nuisance group only.
Tangent plus clipping is applied to each binary variable before taking a maximum-weight assignment.
Proof and independent coefficient checks in corresponding notes.
"""
from tight import *
from scipy.optimize import linear_sum_assignment
def lift(a):
 v=np.maximum(a,1.)
 return np.minimum(a,1.)+(1.-1./v)
def height(m,lam,grid,bins,levels,s):
 # A family of one-dimensional bounds min(1,1-h+h*gamma*t), t unscaled by rho.
 # Power tabulated to RIGHT endpoints; enforce planes at the LEFT endpoints.
 code=np.ceil(levels*m.rho).astype(int);n=np.rint(1./(3*m.w)).astype(int)
 H=np.zeros((len(m.w),2*len(s)-1));xx=np.arange(grid+1)*13./grid
 gamma=np.sqrt(np.r_[s*s[0],s[-1]*s[1:]])
 for c,g in np.unique(np.c_[code,n],axis=0):
  ids=np.where((code==c)&(n==g))[0]
  y=gridpower(int(c),int(g),lam,grid,bins,levels)[0]
  y=np.minimum(y+2.e-9,1.)
  part=1.-np.outer(gamma,xx)
  u=np.min(np.where(part>1.e-13,(1.-y)/np.maximum(1.e-13,part),1.),axis=1)
  u=np.maximum(0.,u-1.e-9)
  assert np.min(1.-u[:,None]*part-y)>-1.e-12
  H[ids]=u
 return H
def init(g,lam,k=8,r=8,eta=0.,grid=500,bins=96,levels=24,step=.30,low=-6.,high=2.4):
 m=stage(g);A,B=inputs(m,9.95,1.25,r,'XYZ',eta)
 a=A.sum(0);b=B.sum(0);r0=np.sqrt(a*b);n,m0=A.shape
 def norm(x,y):
  return np.divide(x,y,out=np.zeros_like(x),where=y>0)*r0
 X,Y=norm(A,a),norm(B,b)
 s=np.exp(np.arange(low,high+.0001,step))
 H=height(m,lam,grid,bins,levels,s);J=len(s)
 hh=H[:,np.arange(J)[:,None]+np.arange(J)]
 U=lift(X[:,:,None]*s[None,None,:]).reshape(n,-1).copy()
 V=lift(Y[:,:,None]*s[None,None,:]).reshape(n,-1).copy()
 return NS(**locals())
def prefer(a,P,Q):
 e=a.m0;j=a.J;ix=np.arange(e)
 u=(P@a.U).reshape(e,j);v=(Q@a.V).reshape(e,j)
 h=a.hh*(1.-.5*(u[:,:,None]+v[:,None,:]))
 idx=h.reshape(e,-1).argmax(1)
 r,s=idx//j,idx%j
 z=np.where(h[ix,r,s]>0.,a.H[ix,r+s],0.)
 return r,s,z,1.-np.maximum(0.,h[ix,r,s])@a.m.w+.15*a.lam
def coeff(a,r,s,z):
 v=.5*a.m.w*z
 rows=(lift(a.X*a.s[r][None])*v[None]).sum(1)
 cols=(lift(a.Y*a.s[s][None])*v[None]).sum(1)
 return np.r_[rows,cols,1.-z@a.m.w+.15*a.lam]
def assign(v,n,k,p):
 cost=np.empty((k+p,n));cost[:p]=v[:n];cost[p:]=v[n:2*n]
 r,j=linear_sum_assignment(cost,maximize=True)
 assert len(np.unique(j))==k+p
 return j[:p],j[p:],v[-1]+cost[r,j].sum()
def solve(a,p,steps=120,save=False,verbose=0):
 n=a.n;k=a.k
 P=np.full(n,p/n);Q=np.full(n,k/n)
 hist=[];best=2.;lb=-1.;mix=np.zeros(2*n+1)
 for it in range(steps):
  r,s,z,low=prefer(a,P,Q);v=coeff(a,r,s,z)
  ck=abs(np.r_[P,Q,1]@v-low);assert ck<1.e-9,ck
  lb=max(lb,low)
  wt=2./(it+2.)
  mix+=wt*(v-mix)
  x,y,upper=assign(mix,n,k,p)
  if save:hist.append((r.astype(np.int16),s.astype(np.int16),z))
  if upper<best:
   b=it;best=upper;bm=mix.copy()
  if it in [0,10,30,100,200,300,500,1000,steps-1] and verbose:print('iter',it,round(lb,7),round(best,7),flush=True)
  if best-lb<.0006 or (not save and it>=25 and (best<.793 or lb>.81)):break
  P*=1.-wt;Q*=1.-wt;P[x]+=wt;Q[y]+=wt
 assert best>=lb-1.e-9
 return NS(upper=best+1.e-7,relax=lb,b=b,hist=hist[:b+1],coef=bm)
def run():
 data=[];t=time.time()
 for g,pp in [(25,[15,20,25,30,35,40]),(35,[10,12,15,17]),(45,[7,8,9,10])]:
  for lam in [.15,.08,.23]:
   a=init(g,lam)
   for p in pp:
    z=solve(a,p)
    print(g,p,lam,round(z.upper,6),round(z.relax,6),z.b,round(time.time()-t,1),flush=True)
    data.append(dict(g=g,k=a.k,p=p,lam=lam,upper=z.upper,relax=z.relax,best_iter=z.b))
    tab(K/'B24_截断界预试.csv',data)
if __name__=='__main__':run()
