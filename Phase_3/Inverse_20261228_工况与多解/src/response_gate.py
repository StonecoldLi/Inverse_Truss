"""Use force records, displacements and nuisance records to decide a sparse support and temperature submodel.
Only the original observations, never a case label, are used to select that submodel.
"""
import numpy as np
from types import SimpleNamespace as NS
from weak import configure,filtered

class Gate:
 def __init__(self,z):
  self.z=z;h=z.q
  A=np.vstack((z.A*z.tau,np.eye(z.k)))
  self.A=A
  self.temp=np.array([h,h+1,z.k-1])
  self.moved=np.arange(h+2,z.k-1)
  def ortho(x):return np.linalg.qr(x,mode='reduced')[0]
  C=ortho(A[:,np.r_[0:h,self.temp]])
  S=A[:,self.moved]
  Z=S-C@(C.T@S)
  self.Z=Z/np.linalg.norm(Z,axis=0)
  TT=A[:,self.temp];self.E=[]
  for j in range(z.nz+1):
   k=list(range(h))+([h+1+j]if j else [])
   F=ortho(A[:,k])
   self.E.append(ortho(TT-F@(F.T@TT)))
  self.E=np.array(self.E)
  self.pred=np.linalg.pinv(A)
  self.cap=.25/(1-.25*z.M.rho)
 def base(self,Y,B):
  return np.hstack([Y,B/self.z.tau])
 def subtract(self,X,idx,c):
  z=self.z;out=X.copy()
  iv=np.flatnonzero(c>0)
  if len(iv):
   member=idx[iv];beta=(X[iv]@self.pred.T)*z.tau
   N=z.N0[member]+np.einsum('abk,ak->ab',z.Jx[member],beta)
   w=(c[iv,None]*N)[:,:,None]*z.V[member,None,:]
   out[iv,:z.n]-=w.reshape(len(iv),z.n)
  return out
 def flags(self,X,B):
  z=self.z;d=z.d
  W=X@self.Z;Q=np.abs(W)
  if 'guard'in d:
   agree=np.sign(W)*B[:,self.moved]/z.tau[self.moved]
   Q[agree<d['guard']]=0.
  s=Q.max(1);idx=Q.argmax(1)
  P=np.where(s>d['cut_Z'],idx+1,0)
  t=np.zeros(len(P))
  for k in np.unique(P):
   sub=P==k
   t[sub]=np.linalg.norm(X[sub]@self.E[k],axis=1)
  f=np.max(abs(B[:,:z.q]/z.tau[:z.q]),axis=1)
  temp=t>d['cut_T'];load=f>d['cut_F']
  tags=np.column_stack([load,temp,P]).astype(np.uint8)
  return NS(tags=tags,code=P+temp*(z.nz+1),statistics=np.column_stack([f,t,s]))
 def single(self,y,b):
  # Direct projected templates via QR. This CPU path is also the reference for the reduced batch calculation.
  z=self.z;X=self.base(y[None],b[None]);Q=np.linalg.qr(self.A,mode='reduced')[0]
  beta=np.linalg.lstsq(self.A,X[0],rcond=None)[0]*z.tau
  N=z.N0+np.einsum('iqk,k->iq',z.Jx,beta)
  V=np.pad((N[:,:,None]*z.V[:,None,:]).reshape(z.M.m,z.n),((0,0),(0,z.k)))
  V-=V@Q@Q.T
  a=np.square(V).sum(1);v=V@X[0]
  scale=np.clip(v/np.maximum(a,1.e-30),0.,self.cap)
  improvement=scale*(2.*v-scale*a)
  j=np.argmax(improvement);ok=improvement[j]>z.d['remove']**2
  c=scale[j]if ok else 0.
  xx=self.subtract(X,np.array([j]),np.array([c]))
  ans=self.flags(xx,b[None]);ans.preliminary=(int(j)+1 if ok else None);ans.improvement=float(improvement[j])
  return ans

