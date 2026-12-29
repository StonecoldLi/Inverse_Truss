"""Constant 384 displacement scalars per station, real peak force limited to 10 kN.
Explore larger menus without using any health/damage labels or held-out response files.
"""
from grid_force_search import Active,compare
from conditions import *
def initialize(x,p,seed,st=4):
 gen=rng(2780,x.g,p,x.k,seed)
 q=J(L/'B9.json')['designs'];u=next(d for d in q if d['g']==x.g)
 s,l=indices(x.m,u)
 for i in range(st):
  v=gen.permutation(x.n)
  if i==0:
   s0=np.r_[s,v[~np.isin(v,np.r_[s,l])]][:p]
   l0=np.r_[l,v[~np.isin(v,np.r_[s0,l])]][:x.k]
   if x.k==8:l0=l[:8]
   if len(s0)==p and len(l0)==x.k:yield s0,l0;continue
  yield v[x.k:x.k+p],v[:x.k]
def quick(x,p,seed,st=5,it=17,full=False):
 if p+x.k>x.n:return []
 out=[]
 for j,(s,l)in enumerate(initialize(x,p,seed,st)):
  if j==0:
   v=x.criterion(x.exact0(s,l));rec=x.rec('initial',s,l,v,0.,j,0.)
   rec['all']=x.rank(s,l);out.append(rec)
  ss,ll,_=x.select(None,p,(s,l),[1.,1.,.9,1.1][j%4],it)
  if full:
   assert p+x.k<x.n
   ss,ll,_=x.optimize0(ss,ll,steps=12)
  sc=x.criterion(x.exact0(ss,ll));r=x.rec('optimized',ss,ll,sc,1.,j,0.)
  r['all']=x.rank(ss,ll);out.append(r)
 return out
def run():
 st=time.time();out=[]
 for g,p in [(25,45),(35,22),(45,20)]:
  for k in (16,32,64):
   x=Active(g,k,64//k)
   sets=[8] if x.n-k<=8 else [p]
   for n in sets:
    q=quick(x,n,0,st=4)
    best=max(q,key=lambda u:u['proj']);print(g,k,n,round(best['proj'],6),round(best['all'],6),round(time.time()-st,1),flush=True)
    out+=q;tab(K/'B25_等读数预选.csv',out)
if __name__=='__main__':run()
