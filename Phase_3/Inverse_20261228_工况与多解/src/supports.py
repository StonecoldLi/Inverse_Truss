"""Alternative support sets for G100's fixed endpoint protocols B19."""
from conditions import *
from copy import copy
def mask(b,rule):
 a=np.abs(b[:,10:14])
 if rule=='original':return np.where(a.max(1)>10.,1<<a.argmax(1),0)
 if rule=='all':return np.full(len(b),15,dtype=int)
 if rule!='screen':raise ValueError(rule)
 return (a>10.)@np.array([1,2,4,8],int)
def restrict(z,x):
 assert z.q==8 and z.nz==4 and z.k==15 and 0<=x<=15
 a=copy(z);a.A=z.A.copy();a.Jx=z.Jx.copy()
 other=[10+i for i in range(4)if not (x>>i)&1]
 a.A[:,other]=0.;a.Jx[:,:,other]=0.
 return a
def control(x):return [10+i for i in range(4) if (x>>i)&1]
def simulate(z,p,sc,phase):
 n=p['n'+str(phase)];pop=p['pop']
 label,_,k=sc.partition('_')
 v=cases(z,n,pop,label,phase)
 if k:
  gen=rng(935,pop,z.d['g'],phase)
  s=v.phi[:,10:14];i=np.argmax(abs(s),axis=1)
  a=gen.random((n,4));a[np.arange(n),i]=2.
  w=np.argsort(a,axis=1)[:,:int(k)-1]
  mag=gen.uniform(20.,100.,(n,4))*gen.choice([-1.,1.],(n,4))
  s[np.arange(n)[:,None],w]=mag[:,:int(k)-1]
  assert (np.count_nonzero(s,axis=1)==int(k)).all()
 return v
