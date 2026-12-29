"""G100. Search four measured coordinates at fixed station count, with or without loading footprint constraints."""
from channel_screen import *
from score import Solver,cat,cut96,dev,torch
def pilot(m,c,l,n,level):
 T=spec(m,c,l);z=Solver(T,m.rho,m.w)
 i,d=truth(m,n,152,level)
 def fit(x):return cat([z.solve(y)for y in observe(T,m.rho,n,i if x else None,d,[152,level,x],8192)])
 H=fit(0);D0=fit(1);ok=(D0['pre']==i[:,None]+1).any(1)
 def at(q):return float((ok&(D0['score']>np.quantile(H['score'],q,method='higher'))).mean())
 return dict(r95=at(.953),r96=at(.96),any=float(ok.mean()))
def group():
 m=stage(100);z=npz(R/'channels/pass_4.npz');n=z.channels//3
 same=(n[:,:,None]==z.loads[:,None,:]).any(-1).sum(1);p=1+(np.diff(n,axis=1)>0).sum(1)
 incl=[(p0,a)for p0 in [2,3,4]for a in [0,1]]
 seq={};start=time.perf_counter();out=[];b=[]
 for p0,dis in incl:
  j=np.flatnonzero((p==p0)&(same==0 if dis else same>0))
  idx=np.unique(np.argsort(-np.c_[z.terms[j],z.upper[j]],axis=0,kind='stable')[:55].ravel())
  seq[p0,dis]=j[idx]
  b.append(dict(p=p0,disjoint=dis,number=len(j),selected=len(idx),max_upper=z.upper[j].max()))
 tab(K/'A9_方案筛选.csv',b)
 for level,size,nxt in [(1,4400,10),(2,32000,3),(3,120000,1)]:
  for k,j in seq.items():
   a=[]
   for i in j:
    h=pilot(m,z.channels[i],z.loads[i],size,level)
    item=dict(ix=int(i),p=k[0],dis=k[1],n=size,level=level,channels0=z.channels[i],nodes1=m.nodes[z.channels[i]//3]+1,
        axes=''.join('XYZ'[v%3]for v in z.channels[i]),loads1=m.nodes[z.loads[i]]+1,**h)
    a.append(item)
   keep=sorted(a,key=lambda x:-x['r95'])[:nxt]
   seq[k]=[v['ix']for v in keep]
   print(level,len(j),k,keep[0]['r95'],keep[0]['r96'],round(time.perf_counter()-start,2),flush=True)
   out+=a
  dum(R/'channels/chosen.json',out)
if __name__=='__main__':group()
