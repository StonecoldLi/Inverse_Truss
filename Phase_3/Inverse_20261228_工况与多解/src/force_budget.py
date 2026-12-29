"""B30. Minimum number of independent force differences for a binary healthy-reference question.
A finite, fixed allocation problem. The detector is strictly for the two hypotheses in plans/B30.md.
"""
from core import *
from force_upper import elements
from scipy.special import ndtr
# Development choices only. A positive multiplier and explicit feasible thresholds suffice.
def blueprints():
 return [(35,True,.755,[4,5,5,4,4,5,5,4],[2.6443,2.7878,2.8032,2.6830,2.7028,2.7908,2.8019,2.6505]),
         (100,True,.800,[5,5,4,4,5,4,5,5],[2.7860,2.7837,2.6369,2.6491,2.8043,2.6437,2.7833,2.7866]),
         (0,False,.755,[5,5,5,5,5,5,5,4],[2.7271]*8)]
def problem(g):
 if not g:return None,np.zeros((1,8))
 d=pick(J(L/'B27.json')['designs'],key='B27_G%d_single'%g)
 return d,elements(d)
def moments(D,lam):
 # v=exp(-D^2/2)cosh(DZ), w=min(v/(8 lambda),1).
 a=np.maximum(1.,8.*lam*np.exp(.5*D**2))
 t=np.arccosh(a)/np.maximum(1.e-20,D)
 return 2*ndtr(-t)+(ndtr(t-D)-ndtr(-t-D))/(8.*lam)
def maxprod(E):
 k,m=E.shape
 a=np.zeros(m);a[0]=1.
 history=[]
 for row in E:
  u=np.zeros((m,m))
  for j in range(m):
   u[j,j:]=a[:m-j]*(1.-row[j])
  history.append(np.argmax(u,axis=0))
  a=u.max(0)
  assert np.all(a>0)
 def recover(h):
  v=[]
  for z in reversed(history):
   t=int(z[h]);h-=t;v.append(t)
  assert h==0
  return v[::-1]
 return a,[recover(i)for i in range(m)]
def rates(D,t):
 a=2*ndtr(t)-1.
 b=ndtr(t-D)-ndtr(-t-D)
 ca=np.prod(a)
 return 1.-ca,1.-b/a*ca
def each_slot():
 return [(35,True,None,[4,5,5,4,4,5,5,4],[2.529222,2.916552,2.956663,2.636559,2.690517,2.924294,2.953175,2.546647]),
         (100,True,None,[5,5,5,4,5,4,5,5],[2.858317,2.852184,2.914408,2.483056,2.906499,2.467614,2.851208,2.859697]),
         (0,False,None,[5,5,5,5,5,5,5,4],[2.831882]*7+[2.352875])]
def each_bound(g,s2,q0,t0):
 from itertools import combinations
 D=np.sqrt(s2[:,None]+4.*np.arange(41))
 # The best two-sided test when the affected slot is announced.
 known=ndtr(D-ndtri(.975))+ndtr(-D-ndtri(.975))
 low=np.argmax(known>=.95-1.e-9,axis=1)
 guess=int(sum(q0));remain=guess-1-int(low.sum())
 assert remain>=0
 k=8
 index=np.asarray([(-1,)+r+(remain+k-1,)for r in combinations(range(remain+k-1),k-1)],dtype=int)
 w=np.diff(index,axis=1)-1+low
 assert np.all(w.sum(1)==guess-1)and len(w)==math.comb(remain+7,7)
 v=D[np.arange(8),w]
 t=v+ndtri(.055)
 x=np.exp(.5*v**2)/np.cosh(v*t)
 m=2*ndtr(-t)+x*(ndtr(t-v)-ndtr(-t-v))
 assert np.all((m>0)&(m<1))and (t>0).all()
 upper=1.+(-.95+np.prod(1.-m,axis=1))/x.sum(1)+1.e-7
 i=upper.argmax()
 solo=known[np.arange(8),low-1].max()+1.e-7
 b=max(solo,upper[i]);assert b<.95
 a,power=rates(D[np.arange(8),q0],np.array(t0))
 assert a<.05 and power.min()>.95
 record=dict(g=g,minimum=guess,excluded_through=guess-1,solo_floor=' '.join(map(str,low)),allocations=len(w),solo_upper=solo,
  max_mixed=upper[i],previous_upper=b,limiting=' '.join(map(str,w[i])),false=a,power=power.mean(),minimum_slot=power.min(),maximum_slot=power.max(),
  allocation=' '.join(map(str,q0)))
 return record,power
def observation(g,diff_pct,delta_um=None,each=False):
 """diff_pct is a length-8 list of force-difference sequences in percentage points.
 delta_um is current minus healthy, by load slot, station and X/Y/Z (in micrometres).
 Use only with a known healthy structure and the exact two hypotheses. No assessment of damage.
 """
 spec=next((p for p in (each_slot() if each else blueprints())if p[0]==g),None)
 if not spec:raise ValueError('choose g=35,100 (displacement and force) or 0 (force only)')
 _,use,lam,q,t=spec
 d,V=problem(g)
 if len(diff_pct)!=8 or [len(w)for w in diff_pct]!=q:raise ValueError('wrong number of force differences')
 u=np.array([sum(float(v)for v in r)/.05*2 for r in diff_pct])
 if not np.isfinite(u).all():raise ValueError('invalid readings')
 if use:
  z=np.asarray(delta_um,float)
  if z.shape!=(8,d['p'],3)or not np.isfinite(z).all():raise ValueError('check displacement shape and missing values')
  sd=d['frame_sd']*math.sqrt(2*(d['eta']+(1.-d['eta'])/d['r']))
  u+=np.sum(z.reshape(8,-1)*V.T,axis=1)/sd
 elif delta_um is not None:raise ValueError('force-only setting does not take displacements')
 stat=u/np.sqrt((V*V).sum(0)+4*np.asarray(q))
 return dict(healthy_two_state_only=True,each=bool(each),force_event=bool((abs(stat)>t).any()),projection=stat.tolist(),threshold=t)
def main():
 summary=[];data=[];cuts=[];strict=[];specific=[]
 for g,use,lam,q0,t0 in blueprints():
  d,V=problem(g);s2=(V*V).sum(0);p=0 if not g else d['p']
  q=np.asarray(q0);t=np.asarray(t0);m=int(q.sum())
  assert np.all(q>0)and len(q)==len(t)==8
  D=np.sqrt(s2[:,None]+4.*np.arange(41))
  e=moments(D,lam);z,path=maxprod(e)
  upper=np.minimum(1.,1.+lam*(.05-1.+z)+1.e-7)
  assert upper[:m].max()<.95 and upper[m]>=.95 and (np.diff(upper)>=-1.e-12).all()
  a,b=rates(D[np.arange(8),q],t)
  a5,b5=rates(D[:,5],np.full(8,2.7271))
  assert a<.05 and b.mean()>.95 and a5<.05 and b5.mean()>.95
  assert not observation(g,[[0.]*i for i in q],np.zeros((8,p,3))if g else None)['force_event']
  for i in range(8):
   cuts.append(dict(g=g,use_displacements=int(use),slot=i+1,node1=d['load_nodes1'][i] if g else '',D_disp=math.sqrt(s2[i]),q=q[i],D=D[i,q[i]],threshold=t[i],power=b[i]))
  for n,u in enumerate(upper):
   assert sum(path[n])==n and abs(np.prod(1.-e[np.arange(8),path[n]])-z[n])<1.e-12
   data.append(dict(g=g,total=n,use_displacements=int(use),lam=lam,max_product=z[n],upper=u,excluded=int(u<.95),bound_allocation=' '.join(map(str,path[n]))))
  summary.append(dict(g=g,use_displacements=int(use),p=p,minimum=m,lam=lam,previous=m-1,previous_upper=upper[m-1],false=a,power=b.mean(),minimum_slot=b.min(),maximum_slot=b.max(),
     equal_minimum=40,equal_false=a5,equal_power=b5.mean(),allocation=' '.join(map(str,q))))
  print(g,m,upper[m-1],a,b.mean(),b.min(),b.max(),b5.mean(),flush=True)
  _,_,_,q1,t1=next(v for v in each_slot()if v[0]==g)
  row,powers=each_bound(g,s2,q1,t1)
  strict.append(row)
  print('each',g,sum(q1),row['previous_upper'],row['minimum_slot'],row['allocations'],flush=True)
  assert not observation(g,[[0.]*i for i in q1],np.zeros((8,p,3))if g else None,True)['force_event']
  for i in range(8):
   specific.append(dict(g=g,slot=i+1,node1=d['load_nodes1'][i] if g else '',q=q1[i],D=D[i,q1[i]],threshold=t1[i],power=powers[i]))
 tab(T/'B30_each.csv',strict);tab(T/'B30_each_test.csv',specific)
 tab(T/'B30.csv',summary);tab(T/'B30_bound.csv',data);tab(T/'B30_test.csv',cuts)
if __name__=='__main__':main()
