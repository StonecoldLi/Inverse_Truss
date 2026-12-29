"""Estimate headroom for the most difficult subset. Development only, no holdout data."""
from strata_weights import *
def run():
 t=time.time();q=[u for u in rows(K/'B22_载序预选.csv')if int(u['p'])==4];out=[]
 p=dict(pop=2499,n0=480000,n2=720000)
 for j in [2,1,0,4]:
  d=aslay(q[j]);z=station(d)
  f=Reduced(z);f.u=tt(.15/(1-.15*z.m.rho))
  priors=[(a,b,1-a-b)for a in ((.07,.074,.078,.082) if j in [2,4] else (.059,.064,.069,.074)) for b in ((.125,.135,.145,.155,.165) if j in [2,4] else (.19,.2,.21,.22,.23,.24))]
  approx=[]
  for block in range(3):
   u=collect(z,f,'clean',dict(p,pop=p['pop']*100+block))
   a=list(scan(z,u,priors,[.9507]))
   approx.append(a)
   out.extend([dict(index=j,sites=q[j]['sites'],loads=q[j]['loads'],part=block,pop=p['pop']*100+block,n0=p['n0'],n2=p['n2'],**r) for r in a])
   del u
  tab(K/'B22_轻损伤余量预试.csv',out)
  prob=np.array([[[r[k] for k in ('u','l','w')] for r in table]for table in approx]).mean(0)
  g=prob.min(1).argmax()
  print(j,priors[g],prob[g],round(time.time()-t,1),flush=True)
if __name__=='__main__':run()
