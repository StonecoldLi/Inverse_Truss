"""Exploration only. No decision here is a certificate or a calibration."""
from core import *
def geometry(m,s,l,k,r):
 delta=1.375e-6*np.sqrt(2.*(.1+.90/r))
 v=m.V[m.xyz[s]].reshape(-1,m.m)/delta
 n=direct(m,forces(m,l,9.95))[1].T
 return (n[:,None,:]*v[None,:,:]).reshape(-1,m.m)
def trival(z,c=2.):
 # Bound min(sum z, lambda+sum of all but three). Evaluate uncancelled terms.
 x=np.partition(z,-3,axis=1);rest=x[:,:-3].sum(1);top=x[:,-3:].sum(1)
 return rest,top
def explore():
 m=model(100);gen=rng(3050,10)
 for tag in ('B34','B35'):
  for d in J(L/(tag+'.json'))['designs']:
   if d['g']!=100 or d['p']>7:continue
   s,l=indices(m,d);mat=geometry(m,s,l,d['k'],d['r']);E=(mat*mat).sum(0)
   values=[]
   for t in range(12):
    noise=gen.normal(size=(4096,len(mat)));pr=noise@mat
    f=gen.random((4096,1));z=0.
    for j in range(6):
     a=.10+.15*(f+j)/6;b=a/(1-m.rho*a)
     z=z+np.exp(np.minimum(20.,b*(pr-.5*b*E)))
    values.append(np.column_stack(trival(z*(m.w/6))))
   rest,top=np.vstack(values).T
   lam=np.quantile(top,.95);bound=1+.05*lam-np.minimum(2.,rest+np.minimum(lam,top)).mean()
   print(tag,d['p'],float(lam),float(bound),flush=True)
if __name__=='__main__':explore()
