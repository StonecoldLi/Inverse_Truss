"""Isolated score worker. Only nominal parameters and released differences enter.
Linear response v(d)=T*d/(1-rho*d). All rows are paired differences whitened once.
"""
import numpy as np, math,sys,time
import torch
from scipy.special import logsumexp,ndtri_exp,log_ndtr
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'stage_3/S3-02/work/v1_1'))
from integrals import evidence
torch.set_num_threads(2)
dev='cuda' if torch.cuda.is_available() else 'cpu'
def tt(x):return torch.as_tensor(x,device=dev,dtype=torch.float64)
def npy(t):return t.detach().cpu().numpy()
def ci(s,b,r,q,low=.1,high=.25):
 # Quantile of a truncated normal in c, using survival in its upper tail.
 lo=low/(1-low*r);hi=high/(1-high*r);w=s>0
 loc=b/np.where(w,s*s,1);a=(lo-loc)*s;h=(hi-loc)*s
 val=np.where(a>=0,-ndtri_exp(np.logaddexp(log_ndtr(-a)+np.log1p(-q),log_ndtr(-h)+np.log(q))),
                ndtri_exp(np.logaddexp(log_ndtr(a)+np.log1p(-q),log_ndtr(h)+np.log(q))))
 c=np.where(w,loc+val/np.where(w,s,1),lo+q*(hi-lo)).clip(lo,hi)
 return c/(1+r*c)
class Solver:
 def __init__(self,T,rho,weight,low=.10,high=.25):
  self.T=tt(T);self.r=tt(rho);self.lw=tt(np.log(weight))
  self.low=low;self.high=high
  self.a=(self.T**2).sum(1);self.s=self.a.sqrt()
  self.l=low/(1-low*self.r);self.h=high/(1-high*self.r)
  self.w=self.h-self.l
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
  # gentle near-zero templates. Positive/negative cancellation handled by quadrature.
  small=sw<1.e-3
  if small.any():
   X,W=np.polynomial.legendre.leggauss(16)
   dd=(b-a*m)[:,small];o=0
   for z,y in zip(X,W):
    e=(l[small]+w[small]*((z+1)/2))-m[:,small]
    o=o+.5*y*torch.exp(e*dd-.5*e**2*a[small])
   mass[:,small]=o
  logs=peak+torch.log(mass)+self.lw
  if not torch.isfinite(logs).all():raise ArithmeticError('invalid B mass')
  return logs,m
 def solve(self,Y,method='B',bma=False,check=False):
  b=tt(Y)@self.T.T;logs,m=self.logs(b)
  if method=='C':
   assert self.low==.1 and self.high==.25 and not bma
   # Uniform d reweights uniform c by w/(.25-.10) * (1-rho*d)^2.
   # Over this interval and 0<=rho<=1, the ratio is in [5/6,6/5].
   # Thus B-log gaps > 0.37 from the fourth cannot affect any C top-four.
   bound=torch.topk(logs,4).values[:,3:4]-.38
   i,j=torch.where(logs>=bound)
   for h,k in zip(i.split(12000),j.split(12000)):
    lC,_,_=evidence('C',npy(self.s[k]),npy(b[h,k]),npy(self.r[k]),order=24,return_moments=False)
    logs[h,k]=tt(lC)+self.lw[k]
   logs=torch.where(logs<bound-.19,-torch.inf,logs)
  z,ix=torch.topk(logs,4,sorted=True)
  z=npy(z);idx=npy(ix);u=idx[:,:3];score=logsumexp(z[:,:3],axis=1)
  # A connected tie crossing rank 3 is dropped in its entirety.
  cut=(z[:,:3]-z[:,1:])>1.e-12
  length=np.max(cut*np.arange(1,4),axis=1)
  pre=np.where(np.arange(3)<length[:,None],u+1,0)
  leader=np.where(cut[:,0],u[:,0]+1,0)
  s=npy(self.s)[u];p=npy(torch.gather(b,1,ix[:,:3]));r=npy(self.r)[u]
  mc=npy(torch.gather(m,1,ix[:,:3]));dh=mc/(1+r*mc)
  ans=dict(score=score,pre=pre.astype(np.int32),lead=leader.astype(np.int32),dhat=np.where((leader>0)&(s[:,0]>0),dh[:,0],0),gap=z[:,0]-z[:,1],edgegap=z[:,2]-z[:,3])
  if method=='B':
   norm=torch.logsumexp(logs,1)
   ans.update(prob=np.exp(z[:,:3]-npy(norm)[:,None]),logBF=npy(norm),
    lo=ci(s[:,0],p[:,0],r[:,0],.025,self.low,self.high),hi=ci(s[:,0],p[:,0],r[:,0],.975,self.low,self.high))
   if bma:
    # E[c|rod,y] times posterior rod probability including the null (p_damage=.01)
    a=self.a;s=self.s
    lp=logs-self.lw
    num=torch.exp(self.l*(b-.5*a*self.l)-lp)-torch.exp(self.h*(b-.5*a*self.h)-lp)
    cm=(b+num/self.w)/a.clamp(min=1.e-100)
    tiny=s<.01
    if tiny.any():
     cm[:,tiny]=0
     xx,ww=np.polynomial.legendre.leggauss(24)
     for x0,w0 in zip(xx,ww):
      c=self.l[tiny]+self.w[tiny]*((x0+1)/2)
      cm[:,tiny]+=w0/2*c*torch.exp(c*(b[:,tiny]-.5*a[tiny]*c)-lp[:,tiny])
    cm=cm.clip(self.l,self.h)
    denom=torch.logaddexp(norm,torch.full_like(norm,math.log(99.)))
    ans['soft']=npy(cm*torch.exp(logs-denom[:,None]))
  if check:ans.update(logs=npy(logs),b=npy(b))
  return ans
def worker(pipe):
 try:
  while True:
   action,x=pipe.recv()
   if action=='exit':return
   if action=='new':
    if 'solver' in locals():del solver
    solver=Solver(*x);pipe.send('ready')
   elif action=='batch':
    a=time.perf_counter();res=solver.solve(*x);pipe.send((res,time.perf_counter()-a))
 except Exception:
  import traceback
  pipe.send(('exception',traceback.format_exc()))
 finally:pipe.close()
