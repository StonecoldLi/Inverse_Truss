"""Auxiliary observation for G100 with the three fixed reaction-compatible loads.
Development under the known-support-count static four-settlement distribution.
"""
from contact_probe import *
from b15 import setup
def pack(m,s,l):
 z=setup(m);q=len(l);delta=1.375e-6*np.sqrt(2*(.10+.90/21))
 v=m.V[m.xyz[s]].reshape(-1,m.m)/delta
 g=z.U[m.xyz[s],2:].reshape(-1,4)/delta
 j=z.N[:,2:]
 A=np.vstack([np.tile(g,(q,1)),np.eye(4)/2.])
 t=np.vstack([geometry(m,s,l,q,21),np.zeros((4,75))])
 r=np.vstack([np.tile(v,(q,1)),np.zeros((4,75))])
 h,e=np.split(np.linalg.lstsq(A,np.hstack([t,r]),rcond=None)[0],2,1)
 x=t-A@h;u=r-A@e
 return NS(A=A,t=t,r=r,h=h,e=e,j=j,x=x,u=u,aa=(x*x).sum(0),ab=2*(x*u).sum(0),bb=(u*u).sum(0),jh=(h*j.T).sum(0),je=(e*j.T).sum(0),rho=m.rho,w=m.w)
def sample(b,y,z,f,bins):
 out=0.;j=y@b.j.T;l0=z@b.x;l1=z@b.u
 for i in range(bins):
  d=.1+.15*(f[:,None]+i)/bins;c=d/(1.-d*b.rho);det=1.+c*b.je
  v=(j-c*b.jh)/det;ok=np.ones_like(v,dtype=bool)
  for a in range(4):
   u=np.abs(y[:,a,None]-c*(b.h[a]+b.e[a]*v))
   ok&=(u>=20.+1.e-10)&(u<=100.-1.e-10)
  arg=c*(l0+v*l1)-.5*c*c*(b.aa+v*(b.ab+v*b.bb))
  out=out+ok*np.exp(np.minimum(20.,arg-1.e-9))/det
 return out*(b.w/bins)
def explore0():
 m=model(100);gen=rng(3051,10)
 for d in J(L/'B35.json')['designs']:
  s,l=indices(m,d);b=pack(m,s,l);values=[]
  for t in range(14):
   y=gen.uniform(20,100,(2048,4))*gen.choice([-1,1],(2048,4));z=gen.normal(size=(2048,len(b.A)))
   f=gen.random(2048);values.append(np.column_stack(trival(sample(b,y,z,f,4))))
  rest,top=np.vstack(values).T
  lam=np.quantile(top,.95);bound=1+.05*lam-np.minimum(2.,rest+np.minimum(lam,top)).mean()
  print(d['p'],float(lam),float(bound),np.max(abs(b.j)),flush=True)
if __name__=='__main__':explore0()
