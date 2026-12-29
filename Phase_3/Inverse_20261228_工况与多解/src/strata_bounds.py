"""G100 B22. Clean, high-error endpoint. Upper bound for 10–15% web losses.
The separate columns named proxy are placement heuristics only. No observation files are used.
"""
from itertools import combinations
from envelope import *
ROLE=('upper_chord','lower_chord','web')
def light_table(m,lam=.165,g=640,bins=96):
 # Even allowing different size allocations q for different d is a relaxation.
 # Step at 13 is assigned power one, so a clipped large signal is never penalized.
 mask=m.role=='web';n=np.count_nonzero(mask)
 d=.1+.05*np.arange(1,bins+1)/bins
 t=13*np.arange(1,g+1)/g
 data=np.ones((n,g+1))
 for i,rho in enumerate(m.rho[mask]):
  D=t[:,None]*(d/.175)/(1-rho*d)
  data[i,:g]=np.mean(bestq(D,n*lam),1)
 return data
def place(g=100,sites=(2,3,4,5,6)):
 m=stage(g);A,B=inputs(m,9.95,1.375,8,'XYZ',.10)
 role=[m.role==i for i in ROLE];w=role[-1];n=len(A);assert n==17 and m.limit.min()>9.95
 k=8;jx=np.arange(sum(w));rec=[];cert=[];start=time.perf_counter()
 lam=.165;grid=640;bins=96;h=light_table(m,lam,grid,bins)
 # Mid-bin approximation for searching. Selection is by rigidly disjoint locations.
 comp=.125/.175/(1-.125*m.rho)
 class_matrix=np.array([s/s.sum()for s in role]).T.copy()
 for p in sites:
  s0=np.array(list(combinations(range(n),p)))
  rest=np.array([np.delete(np.arange(n),s) for s in s0])
  inds=np.array(list(combinations(range(n-p),k)))
  best=-1.;ct=nr=0
  a=A[s0].sum(1)
  bests=[]
  masks=(2**np.arange(n))
  ls=np.array(list(combinations(range(n),k)))
  ind=np.zeros(2**n,int);ind[masks[ls].sum(1)]=np.arange(len(ls))
  v=B[ls].sum(1)
  for i,s in enumerate(s0):
   j=ind[masks[rest[i,inds]].sum(1)]
   D=np.sqrt(v[j]*a[i])
   cnt=len(D);ct+=cnt
   # Vertical-load ordering has no effect on the clean experiment.
   if p<=3:
    z=np.minimum(grid,(D[:,w]*(grid/13)+1.e-9).astype(int))
    upper=(h[jx,z].mean(1)+.15*lam+1.e-7).clip(max=1.)
    t=upper.argmax();nr+=np.count_nonzero(upper>=.8)
    if best<upper[t]:best=float(upper[t]);attain=(s,ls[j[t]])
   # Pilot shortlist. Only the response magnitudes at 12.5% enter the heuristic.
   pred=ndtr(D*comp-2.96)@class_matrix
   for j1,L in enumerate((pred.min(1),pred[:,2]-.3*np.maximum(.86-pred[:,:2],0).sum(1))):
    ix=L.argmax()
    bests.append(dict(p=p,objective=j1,value=L[ix],upper_chord=pred[ix,0],lower_chord=pred[ix,1],web=pred[ix,2],
      sites=' '.join(map(str,m.nodes[s]+1)),loads=' '.join(map(str,m.nodes[ls[j[ix]]]+1))))
  assert ct==math.comb(n,p)*math.comb(n-p,k)
  if p<=3:
   u,l=attain
   cert.append(dict(p=p,count=ct,max_bound=best,unresolved=nr,lam=lam,grid=grid,bins=bins,sites=' '.join(map(str,m.nodes[u]+1)),loads=' '.join(map(str,m.nodes[l]+1))))
   tab(T/'B22_web_bound.csv',cert);print(cert[-1],flush=True)
  for f in (0,1):
   u=sorted([x for x in bests if x['objective']==f],key=lambda x:-x['value'])[:40]
   print(p,ct,round(time.perf_counter()-start,1),f,u[0],flush=True)
   rec.extend(u)
  tab(K/'B22_名义预选.csv',rec)
if __name__=='__main__':place()
