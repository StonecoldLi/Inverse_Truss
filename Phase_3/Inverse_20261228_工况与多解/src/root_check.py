"""Additional exclusion and cross-check of separable bounds."""
from rootbound import *
def grid_bound(g):
 m=stage(g);n=len(m.nodes)
 h0=[Root(m,v,380,88,16)for v in (.15,.09,.23,.052,.32)]
 summary=[];rec=[];now=time.perf_counter()
 for base in rows(T/'B10.csv'):
  if int(base['g'])!=g:continue
  k,r=int(base['k']),int(base['r']);eta=float(base['eta'])
  A,B=inputs(m,9.95,1.25,r,'XYZ',eta)
  lo=int(base['excluded_through']);hi=n-k+1;ref=float(base['last_ub'])
  while hi>lo+1:
   p=(lo+hi)//2;best=1.;con={}
   for h in h0:
    v=separable(A,B,k,p,h,128)
    if v['upper']<=best:best=v['upper'];con=v
    if best<.796:break
   rec.append(dict(g=g,k=k,r=r,eta=eta,p=p,excluded=int(best<.8),**con))
   if best<.80:lo=p;ref=best
   else:hi=p
  result=dict(g=g,k=k,r=r,eta=eta,available=n-k,old_lower=base['necessary'],new_lower=lo+1,last_ub=ref)
  print(result,round(time.perf_counter()-now,2),flush=True);summary.append(result)
 return summary,rec
def verify():
 m=stage(100);n=len(m.nodes);data=[]
 hs=[Root(m,v)for v in (.15,.08,.245,.038,.4)]
 orig=[Tight(m,h.lam,320,80,16)for h in hs]
 for k,r in [(8,8),(16,4)]:
  for eta in (0.,.1):
   A,B=inputs(m,9.95,1.25,r,'XYZ',eta)
   d=min(separable(A,B,k,1,h)['upper']for h in hs)
   line=pick(rows(T/'B10_truss.csv'),k=k,r=r,eta=eta)
   assert d>=float(line['upper'])-1.e-8
   data.append(dict(k=k,r=r,eta=eta,p=1,enumerated=line['upper'],total=line['count'],rootbound=d,ok=True))
 g=rng(2150)
 for k,p in [(8,2),(6,4),(4,3),(4,2),(4,1)]:
  st=np.stack([g.choice(n,p+k,replace=False)for _ in range(1024)])
  A,B=inputs(m,9.95,1.25,4,'XYZ')
  e=A[st[:,k:]].sum(1)*B[st[:,:k]].sum(1)
  vals=[]
  for h,h1 in zip(hs,orig):
   t=separable(A,B,k,p,h)['upper'];d=h1.bound(e).max()
   assert t>=d-1.e-8
   vals.append((t,d))
  data.append(dict(k=k,r=4,eta=0.,p=p,enumerated='',sample=max(v for u,v in vals),total=len(e),min_gap=min(u-v for u,v in vals),ok=True))
 tab(K/'B10a_穷举与抽查.csv',data)
if __name__=='__main__':
 verify();s=[];v=[]
 for g in [25,35,45]:
  u,w=grid_bound(g);s+=u;v+=w;tab(T/'B10a.csv',s);tab(K/'B10a_逐档结果.csv',v)
