"""Higher resolution exploration of the clipped envelope. Numerical bounds are checked separately."""
from grid_cut import *
def explore():
 t=time.perf_counter();out=[]
 for g,p,lams in [(25,26,[.15,.19]),(35,12,[.205,.25]),(45,8,[.12,.16])]:
  for lam in lams:
   a=init(g,lam,grid=900,bins=128,levels=36,step=.18,low=-6.3,high=1.44)
   for n in [p]+([p-1] if g==25 else[p+1]):
    z=solve(a,n,245)
    r=dict(g=g,p=n,k=a.k,r=a.r,lam=lam,upper=z.upper,relax=z.relax,iter=z.b)
    out.append(r)
    print(r,round(time.perf_counter()-t,1),flush=True)
    tab(K/'B24_截断界加密预试.csv',out)
if __name__=='__main__':explore()
