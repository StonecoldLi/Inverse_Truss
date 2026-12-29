"""Necessary station counts for 40 structures. All candidate station/load pairs allowed; no dependence on outcomes except early termination."""
from rootbound import *
from summary_tables import a_matrix
def grid(g,lines):
 import gc
 t=time.perf_counter()
 m=stage(g);n=len(m.nodes);out=[]
 todo=[r for r in lines if int(r['g'])==g and int(r['excluded_through'])+1<int(r['p_valid']or n+1)]
 if not todo:return []
 hs=[Root(m,v,320,80,16)for v in (.15,.08,.245,.038,.4)]
 for line in todo:
  P=float(line['P_kN']);sigma=float(line['sigma_um']);k=4;r=4
  A,B=inputs(m,P,sigma,r)
  lo=int(line['excluded_through']);hi=int(line['p_valid']or n+1)
  tested=False
  while lo+1<hi:
   p=(lo+hi)//2 if tested else lo+1
   best=1.;tested=True
   for h in hs:
    u=separable(A,B,k,p,h,steps=55 if n<350 else 31,disjoint=False)
    if u['upper']<=best:best=u['upper'];v=u
    if best<.793:break
   if best<.8-1.e-9:lo=p
   else:hi=p
   out.append(dict(g=g,n=n,P=P,sigma=sigma,k=k,r=r,p=p,axes='XYZ',**v,excluded=int(best<.8)))
  print(g,n,P,sigma,line['excluded_through'],'->',lo,'upper',line['p_valid'],round(time.perf_counter()-t,1),flush=True)
  del A,B
 del hs
 gridpower.cache_clear();gc.collect()
 return out
if __name__=='__main__':
 lines=a_matrix(root=False,source=ROOT/'结果' if '--from-fixed'in sys.argv else None)[0]
 p=T/'root_counts.csv'
 vv=[]
 for g in [*anchors,*[a for a in allg if a not in anchors]]:
  vv+=grid(g,lines)
  if vv:tab(p,vv)

