"""Every-member necessary conditions at d=10% under fixed disjoint point loads.
All nonempty, non-full subsets of seventeen load nodes are enumerated. No simulation.
The data are the two-state differences and independent nuisance measurements, as in B21.
"""
from core import *
from itertools import combinations
Z=ndtri(.80);Z0=ndtri(.05)
def ids(x):return ' '.join(str(int(q))for q in x)
def pooled(U,it=26):
 # Effective single-state standard deviation. Monotonicity allows simultaneous bracketing of the best value.
 upper=U.min(1).max()/(Z-Z0)
 a=0.;b=upper;ii=U.min(1).argmax();ix=np.arange(len(U))
 for j in range(it):
  t=(a+b)*.5
  eligible=ix[U[ix].min(1)>=(Z-Z0)*t]
  if len(eligible):
   q=ndtr(Z-U[eligible]/t).sum(1);g=q.argmin()
   if q[g]<=.15:
    ii=eligible[g];a=t;ix=eligible[q<=.15]
    continue
  b=t
 return a,b,ii
def run():
 m=stage(100);n=len(m.nodes);assert n==17
 # Use unrestricted unit-load basis. The 10 kN column is deliberately optimistic.
 A=(m.V[m.xyz]**2).sum(1)*.5e12
 B=m.N1**2
 c=.10/(1.-.10*m.rho);res=[];tab2=[];direct_check=[]
 for k in range(1,n):
  pairs=list(combinations(range(n),k))
  j=np.array(pairs,dtype=int);v=np.ones((len(j),n),bool)
  v[np.arange(len(v))[:,None],j]=False
  s=np.nonzero(v)[1].reshape(len(j),n-k)
  strength=np.sqrt(A[s].sum(1)*B[j].sum(1))*c
  D=strength.min(1);g=D.argmax();i=strength[g].argmin()
  a,b,ix=pooled(strength)
  for p in (9.95,10.):
   cap=p*D[g];sig=1.375;eta=.10;u=sig*math.sqrt(eta)
   stats=dict(k=k,p=n-k,layouts=len(j),P_kN=p,weak_member1=int(i+1),loads=ids(m.nodes[j[g]]+1),stations=ids(m.nodes[s[g]]+1),
     D_at_1um=cap,max_sd_for_individual=cap/(Z-Z0),necessary_sd_upper=b*p+1.e-8,pooled_bracket_lower=a*p,pooled_arg=ids(m.nodes[j[ix]]+1),
     max_eta_asymptotic=((b*p+1.e-8)/sig)**2,max_sigma_eta10=(b*p+1.e-8)/math.sqrt(eta))
   for r in (1,4,8,16,32,64,'inf'):
    eff=u if r=='inf'else sig*math.sqrt(eta+(1-eta)/r)
    stats['D_'+str(r)]=cap/eff;stats['upper_'+str(r)]=min(1.,ndtr(Z0+cap/eff)+1.e-8)
   res.append(stats)
  check_groups=[('one_rod',g),('pool',ix)]
  for label,j0 in check_groups:
   # Direct independent factorization of the damaged system, no template multiplication.
   mm=model(100);load=forces(mm,j[j0],10.);site=mm.xyz[s[j0]].ravel()
   healthy=direct(mm,load)[0][site];diff=[]
   for rod in range(75):
    damaged=direct(mm,load,[rod],[.1])[0][site]
    y=np.linalg.norm(damaged-healthy)*1.e6/math.sqrt(2.)
    diff.append(abs(y-strength[j0,rod]*10.))
   direct_check.append(dict(k=k,which=label,n=75,loads=ids(mm.nodes[j[j0]]+1),max_um_error=max(diff)))
  print(k,len(j),round(res[-1]['upper_inf'],7),round(res[-1]['necessary_sd_upper'],6),flush=True)
 assert sum(t['layouts']for t in res if t['P_kN']==10.)==2**n-2
 assert max(t['max_um_error']for t in direct_check)<1.e-7
 for p in [9.95,10.]:
  subset=[t for t in res if t['P_kN']==p]
  for goal in ['D_at_1um','necessary_sd_upper']:
   t=max(subset,key=lambda x:x[goal]);tab2.append(dict(maximize=goal,**t))
 tab(T/'B22_every.csv',res);tab(T/'B22_every_best.csv',tab2)
 tab(K/'B22_逐杆直接刚度复算.csv',direct_check)
if __name__=='__main__':run()
