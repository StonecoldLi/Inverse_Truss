"""B28. Batch implementation of response-assisted condition selection followed by the B27 damage score."""
from response_gate import Gate,filtered,np
from nested import Reduced,tt,npy,torch

class Assisted:
 def __init__(self,z):
  self.z=z;self.gate=Gate(z);self.full=Reduced(z);self.cache={}
 def preliminary(self,y,b):
  a=self.full;X=self.gate.base(y,b)
  q=tt(X);beta=q@a.pinv.T
  R=q[:,:a.n]-beta@a.A.T
  N=(beta@a.mat.T).view(len(y),a.m,a.q)+a.t0
  t=(R.reshape(-1,a.h)@a.E.T).reshape(len(y),a.q,a.m).transpose(1,2)
  v=(t*N).sum(2)
  w=(N*(N.transpose(0,1)@a.gram).transpose(0,1)).sum(2)
  scale=torch.minimum((v/w.clamp(min=1.e-30)).clamp(min=0.),a.u)
  gain=scale*(2*v-scale*w);peak,idx=gain.max(1)
  c=torch.gather(scale,1,idx[:,None]).ravel()
  select=npy(idx)
  use=npy(peak)>self.z.d['remove']**2
  X0=self.gate.subtract(X,select,np.where(use,npy(c),0.))
  ans=self.gate.flags(X0,b)
  ans.preliminary=np.where(use,select+1,0)
  ans.improvement=npy(peak)
  return ans
 def predict(self,Y,B):
  ans=self.preliminary(Y,B)
  code=ans.code
  score=np.empty(len(Y));pre=np.empty((len(Y),3),dtype=np.int16)
  for k in np.unique(code):
   sub=code==k
   if k not in self.cache:self.cache[k]=Reduced(filtered(self.z,k))
   v=self.cache[k].solve(Y[sub],B[sub])
   score[sub]=v['score'];pre[sub]=v['pre']
  return score,pre,ans.tags

