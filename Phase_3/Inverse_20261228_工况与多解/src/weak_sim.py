"""Stress-test generator. Weak deviations are fixed at the chosen magnitudes.
Model means use exactly the same equilibrium law as the six standard strata.
"""
from weak import *
def generate(z,n,pop,sc,phase):
 if sc in scenarios:return cases(z,n,pop,sc,phase)
 assert sc in WEAK
 # Paired nuisance signs and positions. A second domain chooses new cases of damage.
 i=rng(2870,pop,z.d['g'],phase)
 f=i.integers(z.q,size=n)
 cols=np.array([z.q,z.q+1,z.k-1])
 t=i.choice(cols,size=n)
 j=z.q+2+i.integers(z.nz,size=n)
 sign=i.choice([-1.,1.],(n,3));phi=np.zeros((n,z.k));idx=np.arange(n)
 if sc in ('one_F','small_mix'):phi[idx,f]=sign[:,0]*.10
 if sc in ('one_T','one_G','one_slope','small_mix'):
  c=t if sc=='small_mix'else np.full(n,cols[['one_T','one_G','one_slope'].index(sc)])
  phi[idx,c]=sign[:,1]*.10
 if sc in ('one_Z','small_mix'):phi[idx,j]=sign[:,2]*5.
 u=rng(2871,pop,z.d['g'],phase)
 m=u.choice(len(z.m.w),size=n,p=z.m.w);d=u.uniform(.10,.25,size=n)
 if phase!=2:d[:]=0.
 return NS(i=m,d=d,phi=phi)
def classes(z,v):
 F=np.any(v.phi[:,:z.q]!=0.,axis=1)
 T=np.any(v.phi[:,[z.q,z.q+1,-1]]!=0.,axis=1)
 s=abs(v.phi[:,z.q+2:-1]);ids=np.where(np.any(s>0.,axis=1),s.argmax(1)+1,0)
 return np.column_stack([F,T,ids]).astype(np.uint8)
