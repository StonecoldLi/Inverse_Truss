"""B21: re-calibration with four unconstrained supports and the existing 15 auxiliary measurements.
Prospective scoring evaluates a fixed upper-end precision. Truth is used only in exploratory design and after the new actions are frozen.
"""
from support_precision import *
def varied(v,s):
 z=copy(v);assert abs(z.delta*1.e6-.8963903307153642)<1.e-12
 scale=s/(v.delta*1.e6)
 z.delta=s*1.e-6;z.A=z.A/scale;z.V=z.V/scale;z.T0=z.T0/scale
 return z
def data(f,p,sc,no,s):
 z=varied(f.z,s);t=simulate(z,p,sc,no)
 return cat([f.rank(y*(z.delta/f.z.delta),b) for y,b in obs(z,t,p['pop'],no,6144)])
def pilot():
 f=FullSupport(J(L/'B20.json')['designs'][0]);s1=f.z.delta*1e6
 p=dict(n0=140000,n1=65000,n2=120000,pop=2310)
 sels=['clean','support_4','drift_4'];v=[];t=time.perf_counter()
 settings=[(0.,0),(.02,43),(.035,44),(.05,44),(.06,44),(.08,42),(.11,40),(.14,38),(.15,33),(.20,31)]
 def sca(d,b,c):return adjusted(d['score'],d['norm'],b,c)
 cal=[data(f,p,sc,0,s1)for sc in sels]
 truth=simulate(f.z,p,'clean',2).i+1
 for j,s in enumerate(np.geomspace(.625,s1,7)):
  for sc in sels:
   a=data(f,p,sc,1,s);x=data(f,p,sc,2,s);right=(x['pre']==truth[:,None]).any(1)
   for b,c in settings:
    h=sca(a,b,c);d=sca(x,b,c)
    for q in (.9518,.9525,.9540):
     u=max(float(np.quantile(sca(k,b,c),q,method='higher'))for k in cal)
     v.append(dict(i=j,s=s,sc=sc,b=b,c=c,q=q,u=u,a=(h>u).mean(),r=((d>u)&right).mean(),possible=right.mean()))
  print(j,s,round(time.perf_counter()-t,2),flush=True)
 tab(K/'B21_规则预试.csv',v)
if __name__=='__main__':pilot()
