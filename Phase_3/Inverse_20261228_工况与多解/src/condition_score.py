"""Eliminate condition variables, score candidates, then jointly refit condition variables on the reported rod."""
from core import *
import torch
from score import Solver,finish,npy,tt,dev
methods=('plain','project','measured','adapt','track')
def dynevidence(a,b,l,h,lw):
 # Batched analytic coefficient-uniform integral, now with a different pattern on each trial.
 a=a.clamp(min=0);w=h-l;s=a.sqrt()
 m=(b/a.clamp(min=1.e-300)).clip(l,h)
 peak=m*(b-.5*a*m)
 u=(b-a*m).abs()*((m==l)|(m==h));v=u/(math.sqrt(2)*s.clamp(min=1e-150))
 sw=s*w
 edge=torch.special.erfcx(v)-torch.exp(-w*u-.5*sw**2)*torch.special.erfcx(v+sw/math.sqrt(2))
 mid=torch.erf(s*(m-l)/math.sqrt(2))+torch.erf(s*(h-m)/math.sqrt(2))
 mass=math.sqrt(math.pi/2)*torch.where(u>0,edge,mid)/sw.clamp(min=1.e-150)
 z=(h+l)*.5-m;g=w*(.5*math.sqrt(.6))
 def val(x):return torch.exp(x*((b-a*m)-.5*a*x))
 quad=(4/9)*val(z)+(5/18)*(val(z-g)+val(z+g))
 mass=torch.where(sw<1.e-3,quad,mass)
 return peak+torch.log(mass)+lw,m
def dynamic(B,A,low,hi,weight,r):
 logs,mc=dynevidence(A,B,low,hi,weight)
 z,ix=torch.topk(logs,4,sorted=True)
 z=npy(z);ii=npy(ix);assert np.isfinite(z).all()
 o=finish(z,ii)
 c=npy(torch.gather(mc,1,ix[:,:1])).ravel()
 c=np.where((o['lead']>0)&(npy(torch.gather(A,1,ix[:,:1])).ravel()>0),c,0.)
 o.update(dhat=c/(1+r[ii[:,0]]*c),prob=np.exp(z[:,:3]-npy(torch.logsumexp(logs,1))[:,None]))
 return o
class Profile:
 def __init__(self,z,mode):
  self.mode=mode;self.q=q=z.q;self.m=m=len(z.m.w);self.tau=z.tau;self.r=z.m.rho
  self.aux=mode in ('measured','adapt','track')
  self.adapt=mode in ('adapt','track')
  self.k=k=(z.k if mode=='track'else z.k-1) if mode!='plain'else 0
  # A times one auxiliary error SD, then optional independent measurements of those parameters.
  A=z.A[:,:k]*z.tau[:k]
  if self.aux:A=np.vstack([A,np.eye(k)])
  self.A=A;obs=len(A)
  U=np.zeros((m,q,obs))
  for j in range(q):U[:,j,j*z.h:(j+1)*z.h]=z.V
  self.U=U
  if k:
   u,s,v=np.linalg.svd(A,full_matrices=False);rank=(s>max(s)*1.e-11).sum()
   S=v[:rank].T/s[:rank];P=u[:,:rank]
   self.pinv=S@P.T;self.SE=np.linalg.norm(S,axis=1)*z.tau[:k]
   self.S=S;self.cond=s[0]/s[rank-1]
   self.rank=int(rank)
   U0=U-(U@P)@P.T
  else:
   self.rank=0;self.cond=1.;self.pinv=np.zeros((0,obs));U0=U
  self.N=z.N0;self.M=z.Jx[:,:,:k]*z.tau[:k]
  TT=(U0*z.N0[:,:,None]).sum(1)
  self.QTT=TT
  self.gain=np.linalg.norm(TT,axis=1)/np.maximum(1e-12,np.linalg.norm(z.T0,axis=1))
  assert self.gain.max()<1.000001
  if not self.adapt:self.solver=Solver(TT,self.r,z.m.w)
  else:
   self.t0=tt(z.N0);self.mat=tt(self.M.reshape(m*q,k))
   self.ut=tt(U0.reshape(m*q,obs))
   self.gram=tt(U0@U0.transpose(0,2,1))
   self.l=tt(.1/(1-.1*self.r));self.h=tt(.25/(1-.25*self.r));self.lw=tt(np.log(z.m.w))
   assert self.rank==self.k
   V=np.einsum('mqn,nk->mqk',U,A)
   W=np.concatenate((self.M,V),axis=1)@self.S
   self.R=W;self.RRT=W@W.transpose(0,2,1)
   self.D=np.sum(z.V*z.V,axis=1)
 def input(self,y,aux):
  return np.concatenate([y,aux[:,:self.k]/self.tau[:self.k]],axis=1) if self.aux else y
 def solve(self,y,aux):
  X=self.input(y,aux)
  b=X@self.pinv.T
  # Projected templates already incorporate projection of the observations.
  if not self.adapt:o=self.solver.solve(X,1)
  else:
   f=tt(b)@self.mat.T;N=f.view(len(y),self.m,self.q)+self.t0
   H=(tt(X)@self.ut.T).view_as(N)
   B=(H*N).sum(2)
   A=(N*(N.transpose(0,1)@self.gram).transpose(0,1)).sum(2)
   o=dynamic(B,A,self.l,self.h,self.lw,self.r)
  return o,b
 def refit(self,X,b,o,alarm,rounds=2,return_index=False):
  # Condition on first detected rod. Solve joint least squares for fixed c using rank-2q updates.
  assert self.adapt
  ix=np.flatnonzero(alarm&(o['lead']>0)&(o['dhat']>0))
  beta=b.copy();dhat=o['dhat'].copy()
  if not len(ix):return beta,dhat
  j=o['lead'][ix]-1;d=dhat[ix];rho=self.r[j];c=d/(1-rho*d)
  q=self.q;n=len(j)
  r=X[ix]-b[ix]@self.A.T
  f=np.einsum('bqo,bo->bq',self.U[j],r)
  n0=self.N[j]+np.einsum('bqk,bk->bq',self.M[j],b[ix])
  D=self.D[j,None];G=self.RRT[j]
  for t in range(rounds+1):
   a=c[:,None]
   # delta=S w, w=R.T (I+L RR.T)^-1 [c f-c² D n0 ; -c n0].
   L=np.zeros((n,2*q,2*q))
   ind=np.arange(q)
   L[:,ind,ind]=a*a*D;L[:,ind,ind+q]=a;L[:,ind+q,ind]=a
   rhs=np.hstack((a*f-a*a*D*n0,-a*n0))
   sol=np.linalg.solve(np.eye(2*q)[None]+L@G,rhs[:,:,None])[:,:,0]
   w=np.einsum('bij,bi->bj',self.R[j],sol)
   beta[ix]=b[ix]+w@self.S.T
   if t<rounds:
    M1=n0+np.einsum('bij,bj->bi',self.R[j,:q],w)
    t1=f-np.einsum('bij,bj->bi',self.R[j,q:],w)
    c=np.clip((M1*t1).sum(1)/np.maximum(1.e-15,D[:,0]*(M1**2).sum(1)),.10/(1-.10*rho),.25/(1-.25*rho))
  dhat[ix]=c/(1+c*rho)
  return beta,dhat

