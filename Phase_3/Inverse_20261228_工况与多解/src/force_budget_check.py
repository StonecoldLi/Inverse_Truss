"""B30 independent quadrature, reverse dynamic programming, enumeration by recursion and signal tests."""
from core import *
from scipy.stats import norm
from scipy.integrate import quad
from conditions import setting
from force_budget import observation
from functools import lru_cache
def value(v,x):
 # Integrate the clipped quantity under a standard normal. Direct scalar integrand.
 w=math.acosh(max(1.,math.exp(.5*v*v)/x))/v if v else 1.e20
 def h(z):
  return math.sqrt(2/math.pi)*math.exp(-.5*z*z)*min(1.,math.exp(-.5*v*v)*math.cosh(v*z)*x)
 return quad(h,0.,18.,points=[w] if 0.<w<18. else None,epsabs=5.e-14,epsrel=2.e-13)[0]
def checkgroup(g):
 if g:
  d=pick(J(L/'B28.json')['designs'],key=f'B28_G{g}_assisted')
  a=setting(d);Z=.10*a.A[:,:8]
  assert np.allclose(Z.T@Z,np.diag((Z*Z).sum(0)),rtol=1.e-14,atol=1.e-14)
  V=np.vstack([Z[i*a.h:(i+1)*a.h,i]for i in range(8)])
  s2=np.diag(Z.T@Z);sd=a.delta*1.e6
 else:V=None;s2=np.zeros(8)
 mean=pick(rows(T/'B30.csv'),g=g);single=pick(rows(T/'B30_each.csv'),g=g)
 lam=float(mean['lam'])
 @lru_cache(None)
 def power(i,q):return math.sqrt(s2[i]+4*q)
 @lru_cache(None)
 def clip(i,q):return 1.-value(power(i,q),1./(8*lam))
 @lru_cache(None)
 def dp(j,n):
  if j==7:return math.log(clip(j,n))
  return max(dp(j+1,n-z)+math.log(clip(j,z))for z in range(n+1))
 mx=0.
 for row in rows(T/'B30_bound.csv'):
  if int(row['g'])!=g:continue
  n=int(row['total'])
  x=math.exp(dp(0,n));u=min(1.,1.+lam*(x-.95)+1.e-7)
  mx=max(mx,abs(x-float(row['max_product'])),abs(u-float(row['upper'])))
  if n<int(mean['minimum']):assert u<.95
 assert mx<1.e-9
 @lru_cache(None)
 def pair(j,n):
  h=power(j,n);z=h+norm.ppf(.055)
  ratio=math.exp(.5*h*h)/math.cosh(h*z)
  return ratio,1.-value(h,ratio)
 def reach(t,h):
  return quad(lambda z:math.exp(-.5*(z-h)**2)/math.sqrt(2.*math.pi),-t,t,epsabs=1.e-14,epsrel=1.e-13)[0]
 low=[next(q for q in range(10)if reach(norm.isf(.025),power(i,q))<=.05) for i in range(8)]
 assert ' '.join(map(str,low))==single['solo_floor']
 solo=max(1.-reach(norm.isf(.025),power(i,h-1))for i,h in enumerate(low))
 count=0;largest=-math.inf
 def traverse(i,left,prod,sumx):
  nonlocal count,largest
  for n in ([left]if not i else range(left,-1,-1)):
   x,r=pair(i,n+low[i])
   if i:traverse(i-1,left-n,prod*r,sumx+x)
   else:
    count+=1;largest=max(largest,1.+(prod*r-.95)/(sumx+x))
 traverse(7,int(single['excluded_through'])-sum(low),1.,0.)
 assert count==int(single['allocations']) and max(solo,largest)+1.e-7<.95
 assert abs(largest+1.e-7-float(single['max_mixed']))<1.e-10 and abs(solo+1.e-7-float(single['solo_upper']))<1.e-10
 def verify_rates(q,t):
  p0=[reach(c,0.) for c in t]
  powers=[1.-reach(t[j],power(j,q[j]))*math.prod(p for i,p in enumerate(p0)if i!=j) for j in range(8)]
  return 1.-math.prod(p0),powers
 details=[];tests=0
 for each,ref,name in [(False,mean,'B30_test'),(True,single,'B30_each_test')]:
  vals=[pick(rows(T/(name+'.csv')),g=g,slot=j+1) for j in range(8)]
  q=[int(r['q'])for r in vals];t=[float(r['threshold'])for r in vals]
  assert int(ref['minimum'])==sum(q)
  fa,power1=verify_rates(q,t)
  assert fa<=.05 and (min(power1)if each else np.mean(power1))>.95
  err=max(abs(np.mean(power1)-float(ref['power'])),abs(fa-float(ref['false'])),max(abs(v-float(r['power']))for v,r in zip(power1,vals)))
  assert err<1.e-11
  if not each:
   fa5,b=verify_rates([5]*8,[2.7271]*8)
   assert fa5<.05 and min(b)>.95 and abs(np.mean(b)-float(mean['equal_power']))<1.e-11
  for j in range(8):
   for sign in (-1.,1.):
    for logical in (False,True):
     ratio=sign*(t[j]+(.001 if logical else -.001))/power(j,q[j])
     data=[[.1*ratio if j==k else 0.]*w for k,w in enumerate(q)]
     obs=None
     if g:
      obs=np.zeros((8,d['p'],3))
      obs[j]=(V[j]*sd*ratio).reshape(d['p'],3)
     out=observation(g,data,obs,each)
     assert out['force_event']==logical and abs(out['projection'][j]-ratio*power(j,q[j]))<1.e-9
     tests+=1
  details.append(dict(g=g,each_slot=int(each),record_count=sum(q),predecessor_upper=max(solo,largest)+1.e-7 if each else 1.+lam*(math.exp(dp(0,sum(q)-1))-.95)+1.e-7,
      enumerated=count if each else '',all_DP_diff=mx,probability_diff=err,false=fa,average=np.mean(power1),weakest=min(power1),checks=32,verified=1))
 print(g,largest,mx,tests,flush=True)
 return details
def main():
 r=[]
 for g in (35,100,0):r.extend(checkgroup(g))
 tab(K/'B30_复测次数独立核对.csv',r)
if __name__=='__main__':main()
