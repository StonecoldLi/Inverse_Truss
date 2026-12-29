"""Decision bound for the maximum three-hit probability, with the area of the common alarm constrained.
Proof and family error control in plans/A10.md. No training or severity truth.
"""
from channel_bounds import menu
from channel_screen import spec
from core import *
import torch
from score import dev
from scipy.special import xlogy,rel_entr
use_cuda=dev!='cpu'
if use_cuda:from channel_cuda import dispatch
def converted(a):return torch.as_tensor(np.ascontiguousarray(a),dtype=torch.float64,device=dev)
def host(t):return t.detach().cpu().numpy()
def select():
 z=npz(R/'channels/pass_4.npz');C=z.channels;P=1+(np.diff(C//3,axis=1)>0).sum(1)
 mask=((C%3==2).all(1))|(P==2);idx=np.flatnonzero(mask)
 assert len(idx)==8839 and np.sum(P[mask]==2)==1052
 return NS(C=C[idx].astype(int),L=z.loads[idx].astype(int),P=P[idx].astype(int),UB=z.upper[idx],row=idx)
def init(m,r,ids):
 t=np.stack([spec(m,r.C[x],r.L[x])for x in ids])
 s=np.linalg.norm(t,axis=2)
 vec=t/np.maximum(s[:,:,None],1.e-170)
 bad=s<1.e-120
 if np.any(bad):vec[bad]=np.eye(16)[0]
 assert abs(np.linalg.norm(vec,axis=2)-1).max()<1.e-11
 return np.stack(np.broadcast_arrays(s,m.rho,m.w),axis=2),vec
def tangents_cpu(vals,h,bins):
 mat=vals.reshape(-1,3)
 width=.15/bins;d=.1+(np.arange(bins)+.5)*width
 mid=-8+(np.arange(h)+.5)*16/h
 out=[]
 for start in range(0,len(mat),64):
  s,r,w=mat[start:start+64].T;u=1-.25*r;a1=s/u**2
  mm=(8.+s*.25/u)*(2*r*a1/u)+a1**2
  x=s[:,None]*d/(1.-r[:,None]*d)
  e=np.exp(x[:,None,:]*(mid[None,:,None]-.5*x[:,None,:]))
  c=e.sum(2);b=(e*x[:,None,:]).sum(2)
  ok=(c>1.e-100)&(s[:,None]*.1/(1-.1*r[:,None])<=18.)
  cc=np.where(ok,c,1.)
  out.append(np.stack([np.where(ok,np.log(w[:,None]*cc/bins)-mm[:,None]*width**2/24-1.e-9,-1000.),np.where(ok,b/cc,0.)],axis=2))
 return np.vstack(out).reshape(*vals.shape[:2],h,2)
def tangents(vals,h,bins):
 if use_cuda:
  n=vals.size//3;t=torch.empty((*vals.shape[:2],h,2),device=dev,dtype=torch.float64)
  dispatch('tangent',[converted(vals),t],[n,h,bins],n*h)
  return t
 return converted(tangents_cpu(vals,h,bins))
def baseline(tab,lam):
 # E min(lambda, lower surrogate). Evaluate compact intervals only.
 h=tab.shape[2];a=tab[:,:,:,0];b=tab[:,:,:,1]
 x=-8+np.arange(h)*16/h;r=x+16/h;m=x+8/h
 l=lam[:,None,None]
 top=lambda w:np.maximum(0.,np.minimum(1.,w))
 split=np.clip(m+(np.log(l)-a)/np.maximum(b,1.e-96),x,r)
 # Quadratic completion, stable right-tail subtraction. Skip negligible values.
 ok=(a+b*(8/h)>-38.)&(b<29.)
 v=np.where(ok,a-b*m+.5*b*b,-1000.)
 c=np.where(x>b,ndtr(b-x)-ndtr(b-split),ndtr(split-b)-ndtr(x-b))
 w=np.exp(v)*np.maximum(0.,c)
 t=np.where(split>=0,ndtr(-split)-ndtr(-r),ndtr(r)-ndtr(split))
 value=w+np.maximum(0.,t)*l
 assert value.min()>=0 and np.isfinite(value).all()
 return value.sum((1,2))-1.e-8
def penalty_cpu(x,tab,lam,bound):
 n,m,k=x.shape;h=tab.shape[2]
 index=np.clip(np.floor((x+8)*(h/16)),0,h-1).astype(int)
 a=tab[np.arange(n)[:,None,None],np.arange(m)[None,:,None],index]
 u=a[:,:,:,0]+a[:,:,:,1]*(x+8-(index+.5)*(16/h))
 l=lam[:,None,None]
 v=np.where((abs(x)<8.)&(u>-38.),np.minimum(np.exp(u),l+bound[:,None,None]),0.)
 top=np.partition(v,-3,axis=1)[:,-3:]
 d=np.maximum(0.,v-l).sum(1);res=d-np.maximum(0.,top.sum(1)-3*lam[:,None])
 return np.maximum(0.,np.minimum(bound[:,None],res-1.e-10))
def penalties(z,tab,config):
 n,m,k=z.shape;h=tab.shape[2]
 if use_cuda:
  out=torch.empty((n,k),device=dev,dtype=torch.float64)
  dispatch('discount',[z,tab,config,out],[n,h,k,m],n*k)
  return out
 return converted(penalty_cpu(host(z),host(tab),*host(config).T))
def kl_lower(avg,b,n,delta):
 # One-sided lower bound for E X with X between zero and b.
 x=np.clip(avg/b,0,1);l=x*0.;r=x.copy()
 for _ in range(45):
  a=(l+r)/2;fail=(n*(rel_entr(x,a)+rel_entr(1-x,1-a))>np.log(1/delta))
  l=np.where(fail,a,l);r=np.where(fail,r,a)
 return b*l
def calc(m,z,ids,h,bins,lam,b,y,verify=False):
 vals,vec=init(m,z,ids);q=tangents(vals,h,bins);tt=host(q);a0=baseline(tt,lam)
 c=converted(np.stack([lam,b],axis=1));f=converted(vec).reshape(len(ids)*75,-1)
 acc=torch.zeros((len(ids),2),device=dev,dtype=torch.float64)
 for j in range(0,y.shape[1],4096 if use_cuda else 256):
  obs=y[:,j:j+(4096 if use_cuda else 256)]
  x=(f@obs).reshape(len(ids),75,-1)
  d=penalties(x,q,c)
  if not j and verify:
   ref=tangents_cpu(vals[:2],h,bins);diff=np.max(abs(tt[:2]-ref))
   assert diff<1.e-7,diff
   rr=penalty_cpu(host(x[:2,:,:64]),ref,lam[:2],b[:2])
   assert np.max(abs(rr-host(d[:2,:64])))<1.e-7
  acc[:,0]+=d.sum(1);acc[:,1]+=(d*d).sum(1)
 a2=host(acc)/y.shape[1]
 return a0,a2[:,0],a2[:,1]
def probe():
 m=stage(100);z=select();st=time.perf_counter()
 part=np.r_[np.flatnonzero(z.P==2)[np.argsort(-z.UB[z.P==2])[:24]],np.flatnonzero(z.P==4)[np.argsort(-z.UB[z.P==4])[:24]]]
 y=converted(rng(157).standard_normal((80000,16)).T.copy())
 for j in [.10,.13,.16,.19,.22,.25]:
  l=np.full(len(part),j);b=l*2.2
  base,mn,u=calc(m,z,part,144,64,l,b,y,True)
  r=1+.15*l-base-mn
  lb=kl_lower(mn,b,y.shape[1],.002/8839/6)
  for a in [2,4]:
   k=z.P[part]==a
   print(j,a,'base',round((r+mn)[k].max(),5),'deduction',round(mn[k].mean(),5),'max',round(r[k].max(),5),'stat',round((r+mn-lb)[k].max(),5),'max sd',round(np.sqrt(u[k]-mn[k]**2).max(),4),'time',round(time.perf_counter()-st,1),flush=True)
if __name__=='__main__':probe()
