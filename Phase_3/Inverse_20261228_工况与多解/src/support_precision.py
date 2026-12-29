"""Unrestricted supports and independent precision of the three kinds of auxiliary measurements."""
from supports import *
from robust_batch import SixTest
from robust import adjusted
from nested import cat,Reduced,dev
def setup20(d):
 z=setting(d);z.noise_width=9
 z.tau=np.r_[np.full(8,d['force_sd']),np.full(2,d['temp_sd']),np.full(4,d['support_sd']),d['temp_sd']]
 return z
class FullSupport(SixTest):
 def __init__(self,d):
  self.z=z=setup20(d);self.gated=False;self.methods={-1:Reduced(z)}
 def data(self,p,sc,part):
  v=self.z;t=simulate(v,p,sc,part)
  output=cat([self.rank(y,b)for y,b in obs(v,t,p['pop'],part,4096)])
  return output
def designrun():
 t=time.perf_counter();base=J(L/'B19.json')['designs'][2];out=[]
 p=dict(n0=30000,n1=30000,n2=55000,pop=2300)
 for f,t0,s in [(1,1,1),(1,1,2),(1,1,4),(2,1,1),(1,2,1),(1,2,2),(2,2,2),(1,4,1),(1,4,2),(1,4,4),(2,4,4),(4,4,4)]:
  d=dict(base,force_sd=.05/f,temp_sd=.05/t0,support_sd=2./s)
  z=FullSupport(d)
  sc=['clean','support_4','drift_4']
  cal=[z.data(p,l,0)for l in sc]
  test=[(z.data(p,l,1),z.data(p,l,2))for l in sc]
  j=simulate(z.z,p,sc[0],2).i
  best=0.
  for center,boost in [(44,.05),(44,.04),(44,.06),(47,.043),(40,.07),(42,.055),(0,0.)]:
   def S(u):return adjusted(u['score'],u['norm'],boost,center)
   u=max(np.quantile(S(a),.954,method='higher')for a in cal)
   hits=[np.mean((S(a)>u)&(a['pre']==j[:,None]+1).any(1))for b,a in test]
   fp=[np.mean(S(b)>u) for b,a in test];best=max(best,min(hits))
   out.append(dict(f=f,t=t0,s=s,center=center,boost=boost,u=u,h=min(hits),fa=max(fp)))
  print(f,t0,s,round(best,5),round(time.perf_counter()-t,1),flush=True)
 tab(K/'B20_预试.csv',out)
if __name__=='__main__':designrun()
