"""Uniform bound for integral station budgets using capped contributions to an affine majorant."""
from bounds import *
from score import dev,tt,npy,torch
def clip_problem(m,A,B,H,p,k,it=50,fine=False):
 # Z has dimensions load x station x member. Limiting each term independently is conservative.
 Z=tt(B)[:,None,:]*tt(A)[None,:,:]
 assert len(A)<=130
 best=dict(upper=1.,lam=0.,iteration=-1,mode='clip')
 bestx=None
 base=A.mean(0)*B.mean(0)*p*k
 for h in H:
  x=base.copy()
  for step in range(it):
   a,b=h.lines(x)
   a=np.minimum(a,m.w);d=m.w-a
   assert min(b)>=0 and min(d)>=0
   s=npy(torch.minimum(Z*tt(b),tt(d)).sum(2))
   # Separately free station selection for each load, and conversely.
   order=np.argpartition(s,-p,axis=1)[:,-p:]
   sp=np.take_along_axis(s,order,axis=1).sum(1)
   loads=top(k,sp)
   order2=np.argpartition(s,-k,axis=0)[-k:]
   sq=np.take_along_axis(s,order2,axis=0).sum(0)
   sites=top(p,sq)
   if sp[loads].sum()<sq[sites].sum():
    val=sp[loads].sum();v=(B[loads,None,:]*A[order[loads]]).reshape(-1,len(m.w))
   else:
    val=sq[sites].sum();v=(A[sites][None,:,:]*B[order2[:,sites]]).reshape(-1,len(m.w))
   # Recompute the extremal value on the CPU at the selected pairs.
   partial=np.minimum(v*b,d)
   assert abs(partial.sum()-val)<1.e-8
   ub=val+a.sum()+h.lam*.15+1.e-7
   if ub<best['upper']:
    best=dict(upper=float(ub),lam=h.lam,iteration=step,mode='clip')
    bestx=x.copy()
   # Diminishing step using capped effective energies, only helps tighten a valid bound.
   vt=v.sum(0);sat=((v*b)>=d).sum(0)
   v1=np.where(b>1e-30,partial.sum(0)/np.maximum(b,1.e-30),vt)
   gamma=2./(step+4.)
   x=np.maximum(0,x+gamma*(v1-x))
  if best['upper']<.66 and not fine:break
 return best,bestx
def run():
 F=R/'clip';F.mkdir(exist_ok=True)
 items=[];witness={}
 for g in [25,35,45,100]:
  m=stage(g);n=len(m.z);H=hs(m);t=time.perf_counter()
  for P,sig,ax,k,r in [(50.,1.25,'XYZ',4,4),(50.,1.25,'Z',4,4),(80.,1.25,'XYZ',4,4),(10.,1.25,'XYZ',4,4),
      (10.,1.25,'XYZ',4,16),(10.,1.25,'XYZ',8,8),(10.,1.25,'XYZ',16,4)]:
   if g in (25,35) and P==10. and k==4 and r==4:continue
   A,B=inputs(m,P,sig,r,ax)
   low=0;hi=n+1
   while low+1<hi:
    p=(low+hi)//2;id=f'C{len(items)+1:03}'
    fast=basic(m,A,B,p,H,k,36)
    best=fast
    if fast['upper']>=.80:
     v,x=clip_problem(m,A,B,H,p,k,it=36)
     best=improve(fast,v)
     if best['mode']=='clip':witness[id]=x
    items.append(dict(id=id,g=g,P=P,sigma=sig,axes=ax,k=k,r=r,p=p,n=n,**best,excluded=int(best['upper']<.8)))
    if best['upper']<.8:low=p
    else:hi=p
   print(g,P,ax,k,r,'minimum at least',low+1,'sec',round(time.perf_counter()-t,1),flush=True)
   tab(T/'counts_anchor.csv',items)
   np.savez_compressed(K/'clip_witness.npz',**witness)
if __name__=='__main__':run()

