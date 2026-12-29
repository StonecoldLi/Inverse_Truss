"""Inference only. Analytic coefficient-uniform evidence as in Inverse_20261226/src/invert.py.
Source before adaptation sha256 0e6a85a83d287d8c7132eb4b53d056aa10d1e7b23c94e200b3b85b3d7b77c486
No truth argument, model labels or access to case files.
"""
import os,math
import numpy as np
import torch
from scipy.special import logsumexp,ndtri_exp,log_ndtr
torch.set_num_threads(int(os.environ.get('P3_CPU','3')))
dev=os.environ.get('P3_DEVICE','cuda' if torch.cuda.is_available() else 'cpu')
def tt(x):return torch.as_tensor(x,device=dev,dtype=torch.float64)
def npy(t):return t.detach().cpu().numpy()
def conditional(s,b,r,q,low=.1,high=.25):
 lo=low/(1-low*r);hi=high/(1-high*r);w=s>0
 loc=b/np.where(w,s*s,1);a=(lo-loc)*s;h=(hi-loc)*s
 val=np.where(a>=0,-ndtri_exp(np.logaddexp(log_ndtr(-a)+np.log1p(-q),log_ndtr(-h)+np.log(q))),
                ndtri_exp(np.logaddexp(log_ndtr(a)+np.log1p(-q),log_ndtr(h)+np.log(q))))
 c=np.where(w,loc+val/np.where(w,s,1),lo+q*(hi-lo)).clip(lo,hi)
 return c/(1+r*c)
def finish(z,idx):
 score=logsumexp(z[:,:3],axis=1)
 cut=(z[:,:3]-z[:,1:])>1.e-12
 n=np.max(cut*np.arange(1,4),axis=1)
 ids=np.where(np.arange(3)<n[:,None],idx[:,:3]+1,0)
 lead=np.where(cut[:,0],idx[:,0]+1,0)
 return dict(score=score,pre=ids.astype(np.int16),lead=lead.astype(np.int16),gap=z[:,0]-z[:,1],edgegap=z[:,2]-z[:,3])
class Solver:
 def __init__(self,T,rho,weight,low=.10,high=.25):
  self.T=tt(T);self.r=tt(rho);self.lw=tt(np.log(weight))
  self.low=low;self.high=high
  self.a=(self.T**2).sum(1);self.s=self.a.sqrt()
  self.l=low/(1-low*self.r);self.h=high/(1-high*self.r)
  self.w=self.h-self.l
  self.tiny=torch.where(self.s*self.w<1.e-3)[0]
  self.zz=(self.s==0)
  assert torch.isfinite(self.s).all() and torch.all(self.h>self.l)
 def logs(self,b):
  s,a,l,h,w=self.s,self.a,self.l,self.h,self.w
  m=(b/a.clamp(min=1.e-300)).clip(l,h)
  peak=m*(b-.5*a*m)
  u=(b-a*m).abs()*((m==l)|(m==h));v=u/(math.sqrt(2)*s.clamp(min=1e-150))
  sw=s*w
  edge=torch.special.erfcx(v)-torch.exp(-w*u-.5*sw**2)*torch.special.erfcx(v+sw/math.sqrt(2))
  middle=torch.erf(s*(m-l)/math.sqrt(2))+torch.erf(s*(h-m)/math.sqrt(2))
  mass=math.sqrt(math.pi/2)*torch.where(u>0,edge,middle)/sw.clamp(min=1.e-150)
  if len(self.tiny):
   # Gauss-Legendre on [0,1], for extremely small templates (including zero)
   ii=self.tiny
   dd=b[:,ii]-a[ii]*m[:,ii];o=0
   for z,y in ((.5,.4444444444444444),(.5-.5*math.sqrt(.6),5/18),(.5+.5*math.sqrt(.6),5/18)):
    e=l[ii]+w[ii]*z-m[:,ii]
    o=o+y*torch.exp(e*dd-.5*e**2*a[ii])
   mass[:,ii]=o
  return peak+torch.log(mass)+self.lw,m
 def solve(self,Y,detail=0):
  b=tt(Y)@self.T.T;logs,m=self.logs(b)
  z,ix=torch.topk(logs,4,sorted=True)
  z=npy(z);idx=npy(ix)
  assert np.all(np.isfinite(z))
  ans=finish(z,idx)
  if detail:
   j=ix[:,:3]
   s=npy(self.s[j]);p=npy(torch.gather(b,1,j));r=npy(self.r[j])
   mc=npy(torch.gather(m,1,j));dh=mc/(1+r*mc)
   norm=npy(torch.logsumexp(logs,1))
   ok=(ans['lead']>0)&(s[:,0]>0)
   ans.update(prob=np.exp(z[:,:3]-norm[:,None]),logBF=norm,dhat=np.where(ok,dh[:,0],0),dvals=np.where(s>0,dh,0.))
   if detail>=2:
    for q,name in ((.025,'low'),(.975,'high')):ans[name]=conditional(s,p,r,q,self.low,self.high)
  return ans
def cat(batch):
 return {k:np.concatenate([x[k]for x in batch]) for k in batch[0]}
def cut96(x):return float(np.quantile(x,.96,method='higher'))
def test(out,x,i):
 alarm=out['score']>x
 hit=alarm&(out['pre']==(i[:,None]+1)).any(1)
 return alarm,hit,alarm&(out['lead']==i+1)

