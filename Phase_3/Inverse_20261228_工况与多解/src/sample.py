"""Case and observation generation. No tuning or inference within observation function."""
from core import *
def truth(m,n,*seed):
 u=rng(731,*seed)
 j=u.choice(len(m.w),size=n,p=m.w)
 return j,u.uniform(.10,.25,n)
def observe(TT,rho,n,i,d,stream,step=1024):
 # Each row is an independent difference of two independent means in units of sigma*sqrt(2/r).
 # d=0, i=None: healthy.
 gen=rng(732,*stream)
 for a in range(0,n,step):
  b=min(n,a+step)
  Y=gen.standard_normal((b-a,TT.shape[1]))
  if i is not None:
   c=d[a:b]/(1-rho[i[a:b]]*d[a:b])
   Y+=TT[i[a:b]]*c[:,None]
  yield Y
def batchsize(TT):
 return max(128,min(2048,4000000//len(TT),5000000//TT.shape[1]))

