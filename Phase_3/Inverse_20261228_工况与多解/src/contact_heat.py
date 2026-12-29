"""Development code. Use uniform signed temperature offsets and top/bottom gradient,
with static heat, unknown single-rod position and no other nuisance. No support indicator is used."""
from core import *
from contact_probe import trival
from b15 import setup
from itertools import combinations
low=np.array([.25,.15])
high=np.array([1.25,.65])
def obj(m,z,s,l):
 sd=1.375e-6*np.sqrt(2*(.10+.90/16));q=len(l);assert q==4
 rr=m.xyz[list(s)].ravel()
 nominal=direct(m,forces(m,np.asarray(l),9.95))[1]
 row=m.V[rr]/sd
 T=np.vstack([np.tile(z.U[rr,:2]/sd,(q,1)),np.diag([20.,20.])])
 left=np.vstack([np.vstack([row*a for a in nominal.T]),np.zeros((2,75))])
 right=np.vstack([np.tile(row,(q,1)),np.zeros((2,75))])
 J=z.N[:,:2]
 H,U=np.split(np.linalg.lstsq(T,np.hstack([left,right]),rcond=None)[0],2,1)
 x=left-T@H;v=right-T@U
 return NS(t=T,a=left,b=right,q=nominal,j=J,x=x,v=v,h=H,u=U,
     a2=(x*x).sum(0),ab=2*(x*v).sum(0),b2=(v*v).sum(0),jh=(H*J.T).sum(0),ju=(U*J.T).sum(0),rho=m.rho,w=m.w)
def draws(g,n,p):
 return g.uniform(low,high,(n,2))*g.choice([-1,1],(n,2)),g.normal(size=(n,12*p+2)),g.random(n)
def integrate(m,y,z,f,bins):
 t=y@m.j.T;r=z@m.x;s=z@m.v
 out=0.
 for h in range(bins):
  d=.1+.15*(h+f[:,None])/bins;c=d/(1-m.rho*d)
  det=1.+m.ju*c;v=(t-c*m.jh)/det
  cond=True
  for j in range(2):
   u=abs(y[:,j,None]-c*(m.h[j]+m.u[j]*v))
   cond=cond&(u>low[j]+1.e-10)&(u<high[j]-1.e-10)
  gain=c*(r+s*v)-.5*c*c*(m.a2+v*(m.ab+v*m.b2))
  out+=cond*np.exp(np.minimum(20.,gain-1.e-8))/det
 return out*m.w/bins
def pilot():
 m=model(100);z=setup(m);gen=rng(3180,1)
 for s in [[7,11,16],[8,10,14],[3,10,11],[3,10,16],[8,10,16],[8,11,14],[3,10,11,16]]:
  l=[9,12,15,18];b=obj(m,z,np.searchsorted(m.nodes+1,s),np.searchsorted(m.nodes+1,l))
  test=[]
  for j in range(10):test.append(np.vstack(trival(integrate(b,*draws(gen,2048,len(s)),3))))
  r,t=np.concatenate(test,axis=1);price=np.quantile(t,.95)
  print(s,price,1+.05*price-np.mean(r+np.minimum(price,t)),flush=True)
if __name__=='__main__':pilot()
