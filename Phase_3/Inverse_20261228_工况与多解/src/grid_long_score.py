"""Long loading menus: exact block elimination of per-load forces and up to four shared parameters.
The scorer receives standardized means and independent records only. Works with either CPU or CUDA.
"""
from grid_gate import diagnose
from nested import *
class LongScore:
 def __init__(self,z):
  self.z=z;self.cache={};q=z.q;h=z.h;d=z.k
  mat=z.A.reshape(q,h,d);ix=np.arange(q);assert np.all(z.tau[:q]==.05)
  F=self.f=mat[ix,:,ix]*.05;self.F=tt(F)
  self.v=tt(z.V.T);self.N=tt(z.N0)
  self.A=1+(F*F).sum(1)
  self.a=tt(1./self.A)
  self.U0=F@z.V.T
  self.E=tt((z.V*z.V).sum(1)[:,None]-(self.U0.T**2)/self.A)
  self.l=tt(.10/(1-.10*z.M.rho));self.u=tt(.25/(1-.25*z.M.rho));self.lw=tt(np.log(z.m.w))
 def prepare(self,k):
  z=self.z;h=z.h;q=z.q
  thermal,j=divmod(int(k),z.nz+1)
  where=([q,q+1,z.k-1] if thermal else [])+([q+1+j] if j else [])
  if not where:return None
  cols=len(where)
  C=(z.A[:,where]*z.tau[where]).reshape(q,h,cols)
  w=np.einsum('qh,qhk->qk',self.f,C)
  # Eliminate independent load changes, Factor the remaining system.
  D=C-self.f[:,:,None]*(w/self.A[:,None])[:,None,:]
  P=np.eye(cols)+C.reshape(-1,cols).T@D.reshape(-1,cols)
  L0=np.linalg.cholesky(P);W=np.linalg.inv(L0)
  err=abs(W@P@W.T-np.eye(cols)).max();assert err<1.e-7
  Z=(z.V@D.transpose(0,1,2)).transpose(1,0,2)@W.T
  return NS(where=where,X=tt(C.reshape(-1,cols)),w=tt(w),pinv=tt(W.T@W),Z=tt(Z),
      J=tt((z.Jx[:,:,where]*z.tau[where]).reshape(-1,cols).T))
 def solve_group(self,Y,b,k):
  if k not in self.cache:self.cache[k]=self.prepare(k)
  f=self.cache[k];z=self.z;q=z.q;h=z.h;m=z.M.m;n=len(Y)
  y=tt(Y);aux=tt(b/z.tau)
  y1=y.reshape(n,q,h)
  t=(y1*self.F).sum(2)+aux[:,:q]
  v=t*self.a
  if f is not None:
   u=(y@f.X+aux[:,f.where]-v@f.w)@f.pinv
   v=(t-u@f.w.T)*self.a
   y1=y1-(u@f.X.T).reshape(n,q,h)
  W=y1-self.F*v[:,:,None]
  N=self.N*(1.+.0005*v[:,None,:])
  if f is not None:N+=(u@f.J).reshape(n,m,q)
  proj=(W.reshape(-1,h)@self.v).reshape(n,q,m)
  B=(N*proj.transpose(1,2)).sum(2)
  del proj
  G=((N*N)*self.E).sum(2)
  if f is not None:
   U=N.transpose(0,1)@f.Z
   G-=torch.square(U).sum(2).T
  del N
  seq,_=dynevidence(G,B,self.l,self.u,self.lw)
  log,idx=torch.topk(seq,4,sorted=True);log=npy(log);idx=npy(idx)
  assert np.isfinite(log).all()
  v=np.max(((log[:,:3]-log[:,1:])>1.e-8)*np.arange(1,4),axis=1)
  ids=np.where(np.arange(3)<v[:,None],idx[:,:3]+1,0).astype(np.int16)
  return logsumexp(log[:,:3],axis=1),ids
 def solve(self,y,b):
  force,temp,s=diagnose(self.z,b)
  code=s+(self.z.nz+1)*temp
  score=np.empty(len(y));ids=np.empty((len(y),3),np.int16)
  for k in np.unique(code):
   ix=np.flatnonzero(code==k)
   score[ix],ids[ix]=self.solve_group(y[ix],b[ix],k)
  return dict(score=score,ids=ids,flags=np.column_stack([force,temp,s]).astype(np.uint8))
def observations(z,v,pop,part,batch):
 # Identical independent standard normal streams to conditions.obs. The fitted parameters do not enter.
 q,h,g=z.q,z.h,z.d['g'];idx=np.arange(q)
 noises=[rng(933,pop,g,part,j) for j in range(q)];record=rng(934,pop,g,part)
 A=z.A.reshape(q,h,-1);base=A[idx,:,idx]
 common=A[0,:,q:-1];trend=A[:,:,-1]
 assert np.max(abs(A[:,:,q:-1]-common))<1.e-9
 for j in range(0,len(v.d),batch):
  ix=slice(j,j+batch);phi=v.phi[ix];n=len(phi)
  aux=phi+record.standard_normal((n,z.k))*z.tau
  raw=np.empty((q,n,h))
  for ell,u in enumerate(noises):raw[ell]=u.standard_normal((n,z.noise_width))[:,:h]
  raw=raw.transpose(1,0,2)
  raw+=base*phi[:,:q,None]
  raw+=(phi[:,q:-1]@common.T)[:,None,:]
  raw+=trend*phi[:,-1,None,None]
  if part==2:
   i=v.i[ix];d=v.d[ix]
   c=d/(1-z.M.rho[i]*d)
   N=z.N0[i]*(1.+phi[:,:q]*.01)
   N+=np.einsum('iqk,ik->iq',z.Jx[i,:,q:],phi[:,q:])
   raw+=(N*c[:,None])[:,:,None]*z.V[i,None,:]
  yield raw.copy().reshape(n,q*h),aux
