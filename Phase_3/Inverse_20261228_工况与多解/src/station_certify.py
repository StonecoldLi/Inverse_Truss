"""Independent validation of fixed-load power limits. Reconstruct each affine upper bound from scratch.
No search, no sampling. All nodes are capped, providing a second (often slightly tighter) check.
"""
from discrete_check import *
from core import J

def intercepts(z,q):
 assert q.shape==(256,)and np.all(q>=0)and np.isfinite(q).all()
 E=(13.*np.arange(z.grid+1)/z.grid)**2
 A=np.empty((len(z.vals),len(q)))
 for j,y in enumerate(z.vals):
  A[j]=(y[None,:]-np.multiply.outer(q,E)).max(1)+1.e-11
  A[j,q==0]=1.
 assert A.max()<=1. and A.min()>=0.
 return A[z.idx.ravel()]
def charge(a,q,C,code,j,e,p):
 # Every choice of station must make do without any of the loading points.
 n=len(a.names);w=a.z.w
 b=q[code];c=C[np.arange(len(w)),code]
 load=np.sum(a.z.C[j],axis=0)*64./(len(j)+(64-len(j))*e)
 others=np.ones(n,bool);others[j]=False
 assert others.sum()==n-len(j) and 0<p<=sum(others)
 m=a.A[others,:]
 cost=np.minimum(1.-c[None,:],m*(b*load)[None,:])@w
 power=.15*a.lam+c@w+np.sort(cost)[-p:].sum()+1.6e-7
 ix=np.minimum(a.grid,(np.sqrt(m.sum(0)*load)*(1.+2.e-11)*a.grid/13.).astype(int))
 all_power=.15*a.lam+a.W[np.arange(len(w)),ix].sum()+1.3e-7
 return power,all_power
def scheduled():
 data=rows(T/'B29_schedule.csv');tables=[]
 assert len(data)==63
 for g in (25,35,45):
  batch=[r for r in data if int(r['g'])==g];u=batch[0]
  a=init(g,u);src=K/u['file'];assert digest(src)==u['sha256']
  s=npz(src);q=s.slopes
  C=intercepts(a,q)
  for v in batch:
   i=int(v['idx']);assert v['key']==s.keys[i] and v['sha256']==u['sha256']
   d=pick(J(ROOT/('plans/'+v['key'][:3]+'.json'))['designs'],key=v['key'])
   L=[int(x)for x in v['loads'].split()];assert L==d['load_nodes1']and float(v['eta'])==d['eta']
   j=np.searchsorted(a.names,L);assert (a.names[j]==L).all()
   p=int(v['excluded_through'])
   y,full=charge(a,q,C,s.codes[i],j,float(v['eta']),p)
   assert int(v['necessary'])==p+1 and int(v['available'])==a.n-len(L)
   upper=min(y,full)
   assert upper<.8 and upper<=float(v['upper'])+1.e-6,(v['key'],upper,v['upper'])
   assert abs(full-float(v['all_station_upper']))<1.e-6
   tables.append(dict(key=v['key'],p=p,submitted=v['upper'],checked=upper,full_station_check=full,verified=1))
  print(g,len(batch),'OK',flush=True)
 tab(K/'B29_固定载位独立复核.csv',tables)
def test_slope(a,d):
 k=int(d['k']);g=int(d['g']);e=float(d['eta']);p=int(d['excluded_through'])
 src=K/d['file'];assert digest(src)==d['sha256']
 f=npz(src);q=f.slopes;C=intercepts(a,q)
 saved=f.loads.astype(int)
 pool=np.load(R/('G%d_k%d_e%d_possible.npy'%(g,k,round(e*100))),allow_pickle=False)
 assert np.array_equal(pool,saved) and len(saved)==len(f.codes)==int(d['retained'])
 assert p+1==int(d['necessary'])and int(f.g)==g and int(f.stations)==p
 best=0.
 for idx,j in enumerate(saved):
  power,allpower=charge(a,q,C,f.codes[idx],j,e,p)
  best=max(best,power)
 assert best<.8 and best<=float(d['worst_retained'])+1.e-6,(g,e,best)
 print('verified',g,k,e,len(saved),p,best,flush=True)
 return best
if __name__=='__main__':scheduled()
