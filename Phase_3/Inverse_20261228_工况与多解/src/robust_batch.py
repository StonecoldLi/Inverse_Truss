"""Rank G100 with at most one independently indicated support, and measure the null residual norm."""
from robust import *
from nested import *
class SixTest:
 def __init__(self,d,gated=True):
  self.z=z=setting(d);z.noise_width=9;self.gated=gated
  self.methods={j:Reduced(active_basis(z,j))for j in (range(5)if gated else [-1])}
 def rank(self,y,b):
  d=choose_support(b)if self.gated else np.full(len(b),-1)
  score=np.zeros(len(y));pre=np.zeros((len(y),3),'i2');norm=np.zeros(len(y))
  for j in np.unique(d):
   ix=np.flatnonzero(d==j);f=self.methods[j]
   res=f.solve(y[ix],b[ix])
   obs=np.hstack([y[ix],b[ix]/f.tau]);est=obs@npy(f.pinv).T
   r=obs[:,:f.n]-est@npy(f.A).T
   r2=(r*r).sum(1)+((obs[:,f.n:]-est)**2).sum(1)
   score[ix]=res['score'];pre[ix]=res['pre'];norm[ix]=r2
  return dict(score=score,pre=pre,norm=norm)
 def evaluate(self,p,sc,part,t):
  z=self.z;v=setting({**z.d,'sigma':noise_at(t)});v.noise_width=9
  x=cases(v,p['n'+str(part)],p['pop'],sc,part)
  return cat([self.rank(y*(v.delta/z.delta),b)for y,b in obs(v,x,p['pop'],part,2048)])
def interim():
 t=time.perf_counter();v=[]
 for k in [1,2,3,4]:
  z=SixTest(sensor_positions(k));p=dict(pop=2222,n0=32000,n2=40000)
  fees=['clean','drift','support']
  def trial(sc,part,t):
   q=z.evaluate(p,sc,part,t)
   if part==2:
    ii=cases(z.z,p['n2'],p['pop'],sc,2).i
    q['maybe']=(q['pre']==ii[:,None]+1).any(1)
   return NS(**q)
  base=[trial(sc,0,1.)for sc in fees];checks=[(sc,f,trial(sc,2,f))for f in [0.,.5,1.]for sc in fees]
  for c,b in [(0,0.),(40,.05),(40,.08),(44,.06),(45,.036),(48,.05),(52,.04)]:
   q=max(np.quantile(adjusted(x.score,x.norm,b,c),.954,method='higher')for x in base)
   r=[np.mean((adjusted(m.score,m.norm,b,c)>q)&m.maybe)for _,_,m in checks]
   print(k,c,b,round(q,4),np.round(r,4),round(time.perf_counter()-t,1),flush=True)
   v.append(dict(k=k,c=c,b=b,cut=q,low=min(r),**{f'{sc}{f}':rate for (sc,f,x),rate in zip(checks,r)}))
  tab(K/'B14_支座试算.csv',v)
if __name__=='__main__':interim()
