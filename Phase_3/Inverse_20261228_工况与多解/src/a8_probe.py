"""Pilot design of a weighted alarm shared across rods. Never grades a frozen rule."""
from dual_probe import *
def prepare_design(slot=0):
 m=stage(100);c=prep(m,13,slot)
 d,r,v=pattern(m,c.s,c.l)
 f=pick(J(R/'A7/dual_pilot.json'),k=13,idx=slot)
 t=np.minimum(25,d-ndtri(.866))
 t[c.x]=np.array(f['t'])
 return NS(d=d,r=r,v=v,x=c.x,s=c.s,l=c.l,m=m,t=t)
def gaussian(z,n,seed):
 a,b=np.linalg.eigh(z.r);assert a.min()>-1.e-9
 return (b*np.sqrt(a.clip(0)))@rng(109,seed,n).standard_normal((len(z.t),n))
def potency(z,t,b,e,full=True):
 # Assessment of a list and an alarm at the 10% alternatives. Reduced alarm omits all adverse directions.
 # Ranks independently satisfy monotonicity because every competing slope is <= the true slope.
 delta=z.d;r=z.r
 ii=np.arange(len(t)) if full else(np.flatnonzero(z.d<6.))
 h=e.max(1);needed=t-20/z.d
 res=[];rank=[];own=[]
 for i in ii:
  m=r[i]*z.d[i]
  f=np.where((m>=1.e-7)&(h+m>needed))[0]
  Y=e[f]+m[f,None]
  g=np.exp(np.minimum(0.,(Y-t[f,None])*z.d[f,None])).sum(0)>=1.
  a=m+b
  v=e[i]+a[i]
  comp=np.flatnonzero((a+h>=v.min())&(np.arange(len(t))!=i))
  k=np.zeros_like(v,dtype=np.int16)
  for j in comp:
   k+=e[j]+a[j]>=v
  res.append((g&(k<=2)).mean());rank.append((k>2).mean());own.append(g.mean())
 return np.asarray(res),np.asarray(rank),np.asarray(own)
def alarm(z,t,e):
 y=(e-t[:,None])*z.d[:,None]
 return (np.exp(y.clip(-100,0)).sum(0)>=1.).mean()
def design(z,e):
 t=z.t.copy();e0=gaussian(z,100000,60)
 b=-np.minimum(t,4.35)
 for k in range(5):
  out,mis,s=potency(z,t,b,e,full=True)
  print(k,'alarm',alarm(z,t,e0),'min',out.min(),int(out.argmin()+1),'maxrankmiss',mis.max(),int(mis.argmax()+1),flush=True)
  idx=out.argsort()[:12];print('weak',idx+1,out[idx].round(4),mis[idx].round(4),flush=True)
  if k==0:
   ix=z.x;print('weak t',ix+1,z.t[ix].round(3),'success',out[ix].round(5),'miss',mis[ix].round(4))
  a=np.where(z.d<4.75,.807,.847)
  step=(out-a)*4.25
  t+=np.where(z.d<5.5,np.clip(step,-.35,.22),0.)
  b=-np.minimum(t,4.35)
 return t,b
if __name__=='__main__':
 for j in [0,1]:
  z=prepare_design(j);e=gaussian(z,30000,j+1)
  print('slot',j)
  t,b=design(z,e);dum(R/f'A7/a8_pilot{j}.json',dict(t=t,b=b))
