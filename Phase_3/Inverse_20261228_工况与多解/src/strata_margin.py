"""Larger exploratory sample for near-boundary placements. Results must not be used to certify performance."""
from strata_weights import *
def run():
 t=time.time();q=[u for u in rows(K/'B22_载序预选.csv')if int(u['p'])==4];out=[]
 p=dict(pop=2498,n0=300000,n2=690000)
 priors=[(a,b,1-a-b)for a in (.06,.07,.08) for b in (.18,.20,.22,.24)]
 for j in [0,1,2,4]:
  d=aslay(q[j]);z=station(d)
  f=Reduced(z);f.u=tt(.15/(1-.15*z.m.rho))
  for sc in ['clean','drift_4']:
   u=collect(z,f,sc,p)
   a=list(scan(z,u,priors,[.9506,.952]))
   out.extend([dict(index=j,sites=q[j]['sites'],loads=q[j]['loads'],sc=sc,pop=p['pop'],n0=p['n0'],n2=p['n2'],**r) for r in a])
   del u
   tab(K/'B22_四站边界预试.csv',out)
   print(j,sc,max(a,key=lambda r:r['low']),round(time.time()-t,1),flush=True)
if __name__=='__main__':run()
