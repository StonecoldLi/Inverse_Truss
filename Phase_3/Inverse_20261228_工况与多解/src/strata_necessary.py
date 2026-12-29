"""B22. Refine the 3-station necessary condition for simultaneous light-stratum power.
Before a common alarm, all role-wise healthy inclusion expenses sum to at most .15.
"""
from strata_bounds import *
def remaining(m,cap=.8):
 A,B=inputs(m,9.95,1.375,8,'XYZ',.10);mask=m.role=='web'
 grid=640;lam=.165;bins=96;table0=light_table(m,lam,grid,bins);u=np.arange(mask.sum())
 s=[];l=[];ub=[];other=[];ct=0
 for se in combinations(range(len(A)),3):
  ix=np.array(list(combinations([i for i in range(len(A)) if i not in se],8)))
  t=np.sqrt(A[list(se)].sum(0)*B[ix].sum(1))
  z=np.minimum(grid,(t[:,mask]*(grid/13)+1.e-9).astype(int))
  bound=(table0[u,z].mean(1)+.15*lam+1.e-7).clip(max=1.)
  ct+=len(ix);good=bound>=cap
  s.extend([se]*sum(good));l.extend(ix[good]);ub.extend(bound[good]);other.append(np.max(bound[~good],initial=0.))
 assert ct==2042040
 s=np.array(s);l=np.array(l)
 strength=np.sqrt(A[s].sum(1)*B[l].sum(1))
 return NS(S=s,L=l,first=np.array(ub),other=max(other),ct=ct,t=strength)
def bounds(m,z):
 # For any feasible q_i and scalar lambda >=0 per class g,
 #   R_g <= C_g(lambda) + lambda * sum_{i in g} q_i.
 # Use right endpoints in d. Relax q_i to depend on d for this screening step.
 # Combine by class-specific nonnegative weights to minimize the bound on min_g R_g.
 lambdas=np.geomspace(.01,2.,25);g=1200;bins=96
 base=np.arange(1,g+1)[:,None]*(13/g)
 d=.10+.05*np.arange(1,bins+1)/bins
 coeffs=[];ls=[]
 for j,k in enumerate(ROLE):
  mask=m.role==k;n=int(mask.sum())
  idx=np.minimum((z.t[:,mask]*(g/13)+1.e-9).astype(int),g);occ=np.ceil(m.rho[mask]*20).astype(int)
  u=np.unique(occ);caps=[]
  for h in u:
   v=base*(d/.175)/(1-h/20*d)
   caps.append(np.stack([np.r_[bestq(v,n*lam).mean(1),1.] for lam in lambdas]))
  table0=np.stack(caps)
  top=table0[np.searchsorted(u,occ)[None,:,None],np.arange(len(lambdas)),idx[:,:,None]].mean(1)+1.e-7
  # Choose supporting planes that require most list allowance at the target .8.
  charge=(.8-top)/lambdas
  ii=charge.argmax(1);q=np.arange(len(ii));positive=charge[q,ii]>0
  ls.append(np.where(positive,1/lambdas[ii],0.));coeffs.append(top[q,ii])
 W=np.array(ls).T
 val=np.minimum(1.,(.15+(np.array(coeffs).T*W).sum(1))/np.maximum(W.sum(1),1.e-70))+1.e-7
 w=W/np.maximum(W.sum(1,keepdims=True),1.e-70)
 b=(W.sum(1)==0)|(z.first<val);w[b]=[0,0,1]
 return np.minimum(z.first,val),w
def main():
 m=stage(100);t=time.time()
 z=remaining(m);print('simple',z.ct,len(z.S),z.other,round(time.time()-t,1),flush=True)
 u,w=bounds(m,z);idx=np.flatnonzero(u>=.80)
 print('remaining',len(idx),u.max(),u[u<.80].max(),round(time.time()-t,1),flush=True)
 out=[]
 for j in range(len(u)):
  out.append(dict(i=j,stations=' '.join(map(str,m.nodes[z.S[j]]+1)),loads=' '.join(map(str,m.nodes[z.L[j]]+1)),web=z.first[j],second=u[j],
    weightU=w[j,0],weightL=w[j,1],weightWeb=w[j,2],excluded=int(u[j]<.8)))
 tab(K/'B22_三站分组必要界.csv',out)
 tab(T/'B22_necessary.csv',[dict(p=3,N=z.ct,first_left=len(u),first_limit=z.other,second_left=len(idx),second_limit=u[u<.8].max(),upper=u.max())])
 for x in sorted(out,key=lambda i:-i['second'])[:3]:print(x)
if __name__=='__main__':main()
