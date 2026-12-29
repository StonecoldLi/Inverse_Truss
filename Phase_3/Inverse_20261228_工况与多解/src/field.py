"""Numerical layout calculator for the forty nominal structures.
No control of a physical load. Supply measured SD of one displacement reading, not resolution.
"""
from design import *
from envelope import inputs,compute,fast,fixed
from sample import observe,truth,batchsize
def indices1(m,values):
 if values is None:return np.arange(len(m.nodes))
 ids=np.asarray(values)
 if ids.ndim!=1 or not np.issubdtype(ids.dtype,np.integer) or len(np.unique(ids))!=len(ids) or not np.isin(ids,m.nodes+1).all():
  raise ValueError('IDs must be distinct XYZ-free nodes in this graph, 1-based.')
 return np.searchsorted(m.nodes,ids-1)
def layout_search(m,A,B,load_pool,site_pool,k,p):
 # At fixed force and measurement scales the bounded saturating objective guides a finite search.
 w=m.w;c=numc(m)*(1-.175*m.rho)**2
 a=A[site_pool]/c;b=B[load_pool]
 best=-1;sol=None
 for scale in (1.,.25,4.):
  t=b*a.sum(0)/scale
  l=swaps(t,w,greedy(t,w,k),4,k)
  for _ in range(3):
   t=a*b[l].sum(0)/scale
   s=swaps(t,w,greedy(t,w,p),3)
   score=objective(a[s].sum(0)*b[l].sum(0),w)
   if score>best:best=score;sol=site_pool[s],load_pool[l]
   t=b*a[s].sum(0)/scale
   next_l=swaps(t,w,l,4,k)
   if set(next_l)==set(l):break
   l=next_l
 return tuple(np.sort(a)for a in sol)
def validate(m,TT,g,n,items,seed):
 from score import Solver,cut96,test,cat
 trial=Solver(TT,m.rho,m.w);i,d=truth(m,n,88,g,seed)
 def get(j,indices=None,dose=None):
  return cat([trial.solve(y)for y in observe(TT,m.rho,n,indices,dose,[88,g,seed,j],batchsize(TT))])
 u=cut96(get(0)['score'])
 a=get(1)['score']>u;alarm,hit,lead=test(get(2,i,d),u,i)
 return dict(threshold=u,**metric(a.sum(),hit.sum(),n,n,items),top1=lead.mean())
def assess(x):
 g=x['g'];assert g in allg
 m=stage(g)
 P=float(x['P_kN']);k=x['k'];r=x['r'];sd=float(x['sigma_um']);eta=float(x['eta'])
 ax=x['axes'];seed=x.get('stream',0);n=x.get('trials',0)
 assert P>0 and sd>0 and np.isfinite([P,sd,eta]).all() and 0<=eta<=1 and ax in ['XYZ','Z']
 assert all(isinstance(y,int) and y>0 for y in (r,k))
 assert isinstance(n,int) and n>=0 and isinstance(seed,int) and seed>=0
 lp=indices1(m,x.get('allowed_load_nodes1'));sp=indices1(m,x.get('allowed_station_nodes1'))
 if k>len(lp):raise ValueError('Not enough permitted load sites')
 pf=sorted(set(x['station_counts']))
 if not all(isinstance(v,int) and 1<=v<=len(sp)for v in pf)or not pf:raise ValueError('Invalid station counts')
 A,B=inputs(m,P,sd,r,ax,eta)
 H=fast(m);out=[];eff=sd*math.sqrt(1+(r-1)*eta)
 for p in pf:
  bd=compute(m,A[sp],B[lp],p,k,'load',H,40)
  if len(sp)<=160 and len(lp)<=160:bd=min(bd,compute(m,A[sp],B[lp],p,k,'both',H,35),key=lambda v:v['upper'])
  v=dict(p=p,channels=p*len(ax),raw=2*k*r*p*len(ax),necessary_bound=bd,
         classification='排除'if bd['upper']<.8 else'未排除')
  if bd['upper']>=.8:
   s,l=layout_search(m,A,B,lp,sp,k,p)
   layout=fixed_input(m,s,l,P,ax)
   v.update(design=layout,fixed_upper=fixed(m,A[s],B[l],p,k,H))
   if n>0:
    y=validate(m,fullT(m,s,l,P,ax,eff,r),g,n,2*len(pf),seed)
    v.update(test=y,classification='该布置通过'if y['joint']else'该布置未通过')
  out.append(v)
 lo=max([0]+[a['p']for a in out if a['classification']=='排除'])+1
 upper=min([v['p']for v in out if v['classification']=='该布置通过'],default=None)
 return dict(note='数值研究。无现场许可。按 10% 至 25% 单杆损伤及正态差分误差。上界未排除不等于可用。误差不包括工况变化。',inputs=x,
             allowed_load=len(lp),allowed_station=len(sp),effective_r=r/(1+(r-1)*eta),paired_sd_um=eff*math.sqrt(2/r),
             p_lower=lo if lo<=len(sp) else None,p_excluded_through=lo-1,p_passed=upper,
             scope_result='可选站全排除' if lo>len(sp)else('有通过布置' if upper is not None else '有未排除档，尚未检出通过布置'),rows=out)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser()
 p.add_argument('config',type=Path);p.add_argument('--output',type=Path,required=True)
 a=p.parse_args()
 if a.output.exists():raise FileExistsError('Use a new results file.')
 j=assess(J(a.config));dum(a.output,j)
 print(j['scope_result'],'lower bound',j['p_lower'],'fewest validated stations',j['p_passed'])

