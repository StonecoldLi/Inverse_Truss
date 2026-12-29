"""Plan-level check at the largest proposed error scale only. No confirmation data."""
from nested import *
from practical_bound import info
def adapted(d,sigma=1.375):
 a=dict(d);a.update(sigma=sigma*math.sqrt(1.7),frame_sd=sigma,noise_width=9)
 return a
def compression(m,sd):
 from itertools import combinations
 x=np.array(list(combinations(range(17),8)))
 H=info(m);tables=[]
 for h in H:
  t=np.zeros((75,321))
  for i,v in h.tab:t[i]=v
  tables.append(t)
 A,B=inputs(m,9.95,sd,8,'XYZ',.1)
 V=B[x].sum(1);peak=0.;cnt=0;rem=0
 for i in range(17):
  j=np.flatnonzero((x!=i).all(1));d=V[j]*A[i]
  ids=np.minimum(320,np.floor(np.sqrt(d)*(320/13)+1.e-10)).astype('i')
  ub=np.min([t[np.arange(75),ids].sum(1)+.15*h.lam+1.e-7 for h,t in zip(H,tables)],axis=0)
  cnt+=len(ub);rem+=(ub>=.80).sum();peak=max(peak,ub.max())
 return dict(g=100,sd=sd,eta=.1,k=8,r=8,p=1,count=cnt,remaining=rem,upper=peak)
def pilot():
 st=time.perf_counter();rec=[];z0=stage(100);print(compression(z0,1.375),flush=True)
 for id0 in [1,2,3,4,6]:
  orig=pick(J(L/'B12.json')['designs'],key=f'B12_{id0:03}')
  z=setting(adapted(orig));z.noise_width=9;s=Reduced(z)
  p=dict(pop=2220,n0=36000,n2=50000);u=['clean','drift']
  cuts={sc:evaluate(z,s,p,sc,0)['score']for sc in u}
  tests={sc:(evaluate(z,s,p,sc,2),cases(z,p['n2'],p['pop'],sc,2).i)for sc in u}
  for a in [.954,.955,.956,.957,.96]:
   th=max(np.quantile(c,a,method='higher')for c in cuts.values())
   n={sc:np.mean((v['score']>th)&(v['pre']==ix[:,None]+1).any(1))for sc,(v,ix)in tests.items()}
   rec.append(dict(key=orig['key'],qt=a,threshold=th,**n))
   print(orig['key'],a,round(th,4),round(min(n.values()),5),round(time.perf_counter()-st,1),flush=True)
 tab(K/'B14_试算.csv',rec)
if __name__=='__main__':pilot()
