"""Station-count outer bounds on the contact-compatible truss. Nominal, no nuisances."""
from tight import *
from itertools import combinations
def solve():
 m=stage(100)
 grid,bins,levels=512,96,32
 polys=[Tight(m,x,grid,bins,levels)for x in (.05,.085,.115,.165,.22,.32,.45,.60)]
 data=[]
 for w,k,r in [(1,4,16),(4,3,21)]:
  loads=[int(x['load1'])for x in rows(ROOT/'结果/B33_nodes.csv')if int(x['g'])==100 and int(x['active'])==w and int(x['mid_ok'])]
  assert loads==([6,9,12,15,18] if w==1 else[9,12,15])
  a,b=inputs(m,9.95,1.375,r,'XYZ',.10)
  for p in range(1,9):
   count=nu=0;maxval=-1.;comp=0.
   for l in combinations(np.searchsorted(m.nodes+1,loads),k):
    s=np.array(list(combinations([i for i in range(17) if i not in l],p)))
    q=a[s].sum(1)*b[list(l)].sum(0)*(1.+1.e-9)
    hi=np.minimum.reduce([u.bound(q)for u in polys])
    if hi.max()>maxval:
     ii=hi.argmax();maxval=hi[ii];topL=m.nodes[list(l)]+1;topS=m.nodes[s[ii]]+1
    count+=len(s);nu+=int((hi>=.80).sum())
    comp=max(comp,float(np.max(hi[hi<.80],initial=0.)))
   def label(x):return ' '.join(map(str,x))
   data.append(dict(g=100,active=w,k=k,r=r,p=p,loads=label(topL),stations=label(topS),
    n=count,left=nu,upper=maxval,excluded_upper=comp,excluded=int(nu==0),grid=grid,bins=bins,levels=levels))
   print(w,p,count,nu,maxval,flush=True)
 tab(T/'受压桁架_必要站数.csv',data)
if __name__=='__main__':solve()
