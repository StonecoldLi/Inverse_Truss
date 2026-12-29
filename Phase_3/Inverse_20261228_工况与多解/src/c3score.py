"""CUDA generation of all profiles; score3 is sufficient for a portable CPU-only inspection."""
from c3core import *
from score import torch,dev,tt,npy,cat
class Rank:
 def __init__(self,z):
  self.z=z
  if dev!='cpu':
   params=np.column_stack([z.features,z.H6,z.norm.reshape(len(z.card),36),z.cost[z.card]])
   self.params=tt(np.ascontiguousarray(params.T));self.F=tt(z.F.T.copy())
 def all(self,Y,loops):
  if dev=='cpu':return tt(score3(self.z,Y,loops)[0])
  import triple_cuda
  return triple_cuda.run(tt(Y)@self.F,self.params,loops)
 def choose(self,Y,loops,cut=None,full=False):
  z=self.z;n=len(Y)
  scores=self.all(Y,loops)
  v,win=torch.max(scores,dim=1)
  best=npy(win);value=npy(v)
  assert np.isfinite(value).all()
  plan=z.catalog[best]
  o=dict(win=best,value=value)
  if cut is not None:
   keep=scores+tt(np.asarray(cut)[z.card])[None,:]>=v[:,None]-1.e-8
   q,k=npy(torch.nonzero(keep)).T
   common=plan!=z.m
   for j in range(3):
    ok=(z.catalog[k]==plan[q,j,None]).any(1)
    np.logical_and.at(common[:,j],q,ok)
   count=np.bincount(q,minlength=n);assert np.all(count>0)
   o.update(size=count,common=common,alarm=npy(~keep[:,0]))
   if full:o.update(accepted=np.column_stack([q,k]))
  return o
 def predict(self,Y,loops,cut=None,batch=80):
  z=self.z
  if dev=='cpu':batch=2
  o=cat([self.choose(Y[j:j+batch],loops,cut)for j in range(0,len(Y),batch)])
  w,d=score3(z,Y,loops,selected=o['win'][:,None]);mag=d[:,0]
  e=actual(z,z.catalog[o['win']],mag,Y)
  assert np.max(abs(e-o['value']))<1.e-6
  o.update(d=mag,physical_error=abs(e-o['value']))
  return o
def convergence(z,n=90):
 r=rng(125,len(z.s));ids=r.integers(0,len(z.catalog),size=n);ids[:n//3]=r.integers(76,2851,size=n//3)
 I=z.catalog[ids];d=r.uniform(.1,.25,I.shape)*(I<z.m)
 y=forward(z,I,d,np.zeros((n,z.b.k)))+r.normal(size=(n,z.b.n))
 aux=r.normal(size=(n,z.b.k))*z.b.tau
 a=project3(z,y,aux);ts=time.perf_counter();M=Rank(z)
 f=None;out=[]
 for loops in [3,6,10,16]:
  st=time.perf_counter();sc=npy(M.all(a,loops))
  ix=sc.argmax(1);v=sc[np.arange(n),ix]
  # Re-evaluate every support of one row in NumPy as well as the winners.
  t0=time.perf_counter();cpu=score3(z,a[:1],loops)[0][0];error=np.max(abs(cpu-sc[0]))
  w=score3(z,a,loops,ix[:,None])[0][:,0]
  ce=np.max(abs(w-v));print(len(z.s),loops,'elapsed',round(t0-st,2),'error',error,ce,'time',round(time.perf_counter()-ts,2),flush=True)
  assert error<1.e-5 and ce<1.e-6
  if f is not None:
   diff=sc-f
   assert diff.min()>-1.e-6
   print('changed',(ix!=old).sum(),'highest score improved by',round((v-vold).max(),6),flush=True)
  f=sc;old=ix;vold=v
  out.append(dict(p=len(z.s),loops=loops,n=n,cpu_full=error,cpu_max=ce,top=ix,score=v))
 return out
if __name__=='__main__':
 for p in [3,9]:
  z=prepare3(p)
  out=convergence(z,48 if dev!='cpu'else 2)
  dum(R/f'C3_convergence{p}.json',out)
