"""B31 independent distribution calculation with balanced binary convolution, original and alternate resolutions."""
from core import *
from scipy.special import erfc
from scipy.fft import rfft,irfft,next_fast_len
from conditions import setting
from force_correlation import decision
def filtered(D,N,n):
 y=np.arange(n+1,dtype=float)*(8./N)
 # Direct upper tails for P(|Z|>=t) and P(|Z+D|>=t).
 fac=1./math.sqrt(2.)
 arrays=[]
 for s in D:
  a=np.maximum(1.,math.exp(.5*s*s)*y)
  v=np.log(a+np.sqrt(np.maximum(0.,(a-1.)*(a+1.))))/s
  p=erfc(v*fac);q=.5*(erfc((v-s)*fac)+erfc((v+s)*fac))
  arrays.append(np.stack([-np.diff(p),-np.diff(q)]))
 del a,v,p,q
 m=next_fast_len(2*n-1,real=True)
 for step in (1,2,4):
  out=[]
  while arrays:
   p=rfft(arrays.pop(),m,axis=1)
   q=rfft(arrays.pop(),m,axis=1)
   union=irfft(np.stack([p[0]*q[0],.5*(p[0]*q[1]+q[0]*p[1])]),m,axis=1)
   out.append(union[:,:n].copy())
  arrays=out
 assert len(arrays)==1
 return arrays[0]
def validate(D,N,index=None,guess=None):
 top=index+1 if index is not None else int((guess+.018)*N)+1
 a,b=filtered(D,N,top)
 if index is None:index=np.searchsorted(np.cumsum(a),.95000006)
 assert 8<index<top
 alpha=1.-a[:index+1].sum()
 power=1.-b[:index+1].sum()
 sat=power+index/N*(.05-alpha)+a[index-7:index+1].sum()*8./N
 assert alpha<.04999998 and power<=sat
 return alpha,power,sat
def main():
 regs=rows(T/'B31.csv');cases=rows(T/'B31_convolution.csv')
 assert len(regs)==24 and len(cases)==42
 results=[]
 for g in (35,100,0):
  if g:
   d=pick(J(L/'B28.json')['designs'],key=f'B28_G{g}_assisted')
   a=setting(d);V=.1*a.A[:,:8];z2=np.diag(V.T@V)
  else:z2=np.zeros(8)
  for v in (r for r in cases if int(r['g'])==g):
   e=float(v['eta']);u=pick(regs,g=g,eta=e)
   q=v['q'];inv=e if q=='limit'else (1.+(int(q)-1.)*e)/int(q)
   D=np.sqrt(z2+4./inv)
   N=int(v['scale']);i=int(v['index'])
   f,p,h=validate(D,N,index=i)
   alt=600000 if N>300000 else 78917
   fa,pa,ha=validate(D,alt,guess=i/N)
   dev=max(abs(f-float(v['false'])),abs(p-float(v['power'])),abs(h+2.e-8-float(v['upper'])))
   assert dev<1.e-10 and max(pa,p)<=min(h,ha)+1.e-10
   checks=0
   if q==u['minimum_per_load']:
    assert p-2.e-8>=.95 and pa-2.e-8>=.95
    q0=int(q)
    for stress,alarm in [(0.,False),(.6,True),(-.6,True)]:
     delta=np.zeros((8,d['p'],3))if g else None
     z=np.zeros((8,q0));z[2]=stress
     val=decision(g,e,q0,z,delta,scale=N,index=i)
     assert val['force_event']==alarm
     checks+=1
   else:assert q==u['through']and max(h,ha)+2.e-8<.95,(v,ha)
   mm=3.64/math.sqrt(1.+9.*e)
   assert abs(float(u['B28_force_only_fpr'])-(1.-(1.-erfc(mm/math.sqrt(2)))**8))<1.e-12
   results.append(dict(g=g,eta=e,q=q,dev=dev,alt_scale=alt,false=f,power=p,upper=h,alt_false=fa,alt_power=pa,alt_upper=ha,decisions=checks,verified=1))
   print(g,e,q,dev,pa,ha,flush=True)
 assert sum(u['decisions']for u in results)==54
 tab(K/'B31_相关差值复算.csv',results)
if __name__=='__main__':main()
