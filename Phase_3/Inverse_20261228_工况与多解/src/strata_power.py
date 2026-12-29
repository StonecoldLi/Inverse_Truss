"""Development only. Power and false-alarm check. No calibration or tests reuse these streams."""
from strata_weights import *
def run():
 t=time.time();q=[u for u in rows(K/'B22_载序预选.csv')if int(u['p'])==4];out=[]
 p=dict(pop=2520,n0=430000,n2=780000)
 priors=[(a,b,1-a-b)for a in (.072,.074,.076) for b in (.133,.136,.139)]
 d=aslay(q[2]);z=station(d);f=Reduced(z);f.u=tt(.15/(1-.15*z.m.rho))
 for j,sc in enumerate(['clean','support_4','temp','drift_4','force','support','support_2','support_3','all','all_2','all_3','all_4','drift','drift_2','drift_3']+['clean']*10+['support_4']*4):
  pop=p['pop']*100+max(0,j-14)
  u=collect(z,f,sc,dict(p,pop=pop))
  a=list(scan(z,u,priors,[.95055]))
  out.extend([dict(sites=q[2]['sites'],loads=q[2]['loads'],sc=sc,part=j,pop=pop,n0=p['n0'],n2=p['n2'],**r) for r in a])
  del u
  print(j,sc,*[round(a[4][k],6) for k in ('thr','u','l','w')],round(time.time()-t,1),flush=True)
  tab(K/'B22_边界工况预试.csv',out)
if __name__=='__main__':run()
