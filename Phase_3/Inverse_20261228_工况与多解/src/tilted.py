"""Bound the cost of a common alarm using stratified design pilots and a fixed importance proposal."""
from common_upper import *
def tangents_cpu(vals,h,bins):
 mat=vals.reshape(-1,3)
 width=.15/bins;d=.1+(np.arange(bins)+.5)*width
 mid=-8+(np.arange(h)+.5)*24/h
 out=[]
 for start in range(0,len(mat),64):
  s,r,w=mat[start:start+64].T;u=1-.25*r;a1=s/u**2
  mm=(16.+s*.25/u)*(2*r*a1/u)+a1**2
  x=s[:,None]*d/(1.-r[:,None]*d)
  e=np.exp(x[:,None,:]*(mid[None,:,None]-.5*x[:,None,:]))
  c=e.sum(2);b=(e*x[:,None,:]).sum(2)
  ok=(c>1.e-100)&(s[:,None]*.1/(1-.1*r[:,None])<=32.)
  cc=np.where(ok,c,1.)
  out.append(np.stack([np.where(ok,np.log(w[:,None]*cc/bins)-mm[:,None]*width**2/24-1.e-9,-1000.),np.where(ok,b/cc,0.)],axis=2))
 return np.vstack(out).reshape(*vals.shape[:2],h,2)
def tangents(vals,h,bins):
 if use_cuda:
  n=vals.size//3;t=torch.empty((*vals.shape[:2],h,2),device=dev,dtype=torch.float64)
  dispatch('tangent16',[converted(vals),t],[n,h,bins],n*h)
  return t
 return converted(tangents_cpu(vals,h,bins))
def baseline(tab,lam):
 # E min(lambda, lower surrogate). Evaluate compact intervals only.
 h=tab.shape[2];a=tab[:,:,:,0];b=tab[:,:,:,1]
 x=-8+np.arange(h)*24/h;r=x+24/h;m=x+12/h
 l=lam[:,None,None]
 
 split=np.clip(m+(np.log(l)-a)/np.maximum(b,1.e-96),x,r)
 # Quadratic completion, stable right-tail subtraction. Skip negligible values.
 ok=(a+b*(12/h)>-38.)&(b<29.)
 v=np.where(ok,a-b*m+.5*b*b,-1000.)
 c=np.where(x>b,ndtr(b-x)-ndtr(b-split),ndtr(split-b)-ndtr(x-b))
 w=np.exp(v)*np.maximum(0.,c)
 t=np.where(split>=0,ndtr(-split)-ndtr(-r),ndtr(r)-ndtr(split))
 value=w+np.maximum(0.,t)*l
 assert value.min()>=0 and np.isfinite(value).all()
 return value.sum((1,2))-1.e-8

def penalties_cpu(x,tab,cfg):
 n,m,k=x.shape;h=tab.shape[2];lam,bound,mix,avg,sd=[q[:,None,None] for q in cfg.T]
 index=np.clip(np.floor((x+8)*(h/24)),0,h-1).astype(int)
 a=tab[np.arange(n)[:,None,None],np.arange(m)[None,:,None],index]
 u=a[:,:,:,0]+a[:,:,:,1]*(x+8-(index+.5)*(24/h))
 den=1-mix+mix*np.mean(np.exp(.5*(x**2-((x-avg)/sd)**2)),1,keepdims=True)/sd
 l=lam/den
 v=np.where((x>-8.)&(x<16.)&(u>-38.),np.minimum(np.exp(np.minimum(u,150.))/den,l+bound),0.)
 top=np.partition(v,-3,axis=1)[:,-3:]
 d=np.maximum(0.,v-l).sum(1);res=d-np.maximum(0.,top.sum(1)-3*l[:,0])
 return np.where(np.max(abs(x),axis=1)<=30.,np.maximum(0.,np.minimum(bound[:,0],res-1.e-10)),0.)
def hits_gpu(x,tab,config):
 n,m,k=x.shape;h=tab.shape[2]
 if use_cuda:
  out=torch.empty((n,k),device=dev,dtype=torch.float64)
  dispatch('tilted',[x,tab,config,out],[n,h,k,m],n*k)
  return out
 return converted(penalties_cpu(host(x),host(tab),host(config)))
def draws(size,pop,k=0,mix=.50,avg=4.5,sd=2.2,dimension=16):
 g=rng(pop,k);z=g.standard_normal((size,dimension))
 i=g.integers(0,75,size=size)
 f=(avg+math.sqrt(sd**2-1)*g.standard_normal(size))*(g.uniform(size=size)<mix)
 return NS(size=size,mix=mix,avg=avg,sd=sd,Y=converted(z.T),I=torch.as_tensor(i,device=dev,dtype=torch.long),f=converted(f))
def calc(m,z,ids,h,bins,lam,b,y,verify=False,setup=init):
 vals,vec=setup(m,z,ids);q=tangents(vals,h,bins);tt=host(q);a0=baseline(tt,lam)
 cfg=np.stack(np.broadcast_arrays(lam,b,y.mix,y.avg,y.sd),axis=1)
 c=converted(cfg);v=converted(vec)
 acc=torch.zeros((len(ids),2),device=dev,dtype=torch.float64)
 step=4096 if use_cuda else 128
 for j in range(0,y.size,step):
  sl=slice(j,j+step);o=y.Y[None,:,sl]+v[:,y.I[sl]].transpose(1,2)*y.f[sl][None,None,:]
  x=v@o;d=hits_gpu(x,q,c)
  if not j and verify:
   ref=tangents_cpu(vals[:2],h,bins);diff=np.max(abs(tt[:2]-ref))
   assert diff<1.e-7,diff
   rr=penalties_cpu(host(x[:2,:,:64]),ref,cfg[:2]);assert np.max(abs(rr-host(d[:2,:64])))<1.e-7
  acc[:,0]+=d.sum(1);acc[:,1]+=(d*d).sum(1)
 a2=host(acc)/y.size
 return a0,a2[:,0],a2[:,1]
def probe():
 m=stage(100);z=select();st=time.perf_counter()
 part=np.r_[np.flatnonzero(z.P==2)[np.argsort(-z.UB[z.P==2])[:24]],np.flatnonzero(z.P==4)[np.argsort(-z.UB[z.P==4])[:24]]]
 y=draws(120000,158)
 for j,cap in [(.13,.5),(.17,.5),(.21,.5),(.14,2.),(.21,2.),(.135,8.)]:
  l=np.full(len(part),j);b=np.full(len(part),cap)
  base,mn,u=calc(m,z,part,192,96,l,b,y,True)
  r=1+.15*l-base-mn;lb=kl_lower(mn,b,y.size,.002/8839/6)
  for a in [2,4]:
   k=z.P[part]==a
   print(j,cap,a,'base',round((r+mn)[k].max(),5),'deduction',round(mn[k].mean(),5),'max',round(r[k].max(),5),'stat',round((r+mn-lb)[k].max(),5),'max sd',round(np.sqrt(u[k]-mn[k]**2).max(),4),'time',round(time.perf_counter()-st,1),flush=True)
if __name__=='__main__':probe()
