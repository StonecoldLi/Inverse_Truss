"""Design calculations only. Pilot Sobol integration to choose a separating dual vector."""
from frontier_more import *
import scipy.stats as stats
def prep(m,k,rank,num=15):
 row=rows(T/f'A8_pair{k}.csv')[rank]
 s,l=[np.searchsorted(m.nodes,np.array(json.loads(row[q]))-1)for q in ['sites1','loads1']];d,r,y=pattern(m,s,l)
 ix=d.argsort()[:num]
 return NS(row=row,k=k,s=s,l=l,x=ix,d=d[ix],r=r[ix][:,ix])
def pilot(c,nb=17,seed=1):
 n=len(c.x)
 z=ndtri(stats.qmc.Sobol(n,scramble=True,seed=seed).random_base2(nb))@np.linalg.cholesky(c.r).T
 b=np.exp(c.d*(z-.5*c.d));t=(c.d-ndtri(.8));t[:2]=[float(c.row['t1']),float(c.row['t2'])]
 def f(t):
  w=np.exp(c.d*(.5*c.d-t))
  v=b@w;cost=np.minimum(1.,v).mean()-.2*w.sum()
  g=(((v<1.)*1.)@b/len(b)-.2)*w*c.d
  return -cost,g
 orig=-f(t)[0]
 x=minimize(f,t,jac=True,method='L-BFGS-B',bounds=np.c_[t-.5,t+.85],options=dict(maxiter=50,ftol=1e-12,gtol=1.e-9))
 w=np.exp(c.d*(.5*c.d-x.x));v=b@w
 print(c.k,c.x[:6]+1,orig,-x.fun,np.std(np.minimum(1.,v)),np.round(x.x[:7]-t[:7],4),flush=True)
 return x.x
def run():
 m=stage(100);out=[]
 for k in (12,13):
  for i in range(2):
   c=prep(m,k,i)
   t=pilot(c,19,81)
   out.append(dict(k=k,idx=i,members1=c.x+1,t=t))
 dum(R/'A7/dual_pilot.json',out)
if __name__=='__main__':run()
