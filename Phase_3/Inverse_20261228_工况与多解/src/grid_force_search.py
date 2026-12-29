"""B24. Exact projected energy for single-load force monitoring plus a nominal power proxy.
Screening in the actual decision rule is independent of the design search, and is tested on six groups.
"""
from grid_refine import Grid,compare
from grid_gate import filtered
from conditions import *
class Active(Grid):
 def __init__(self,*args):
  super().__init__(*args)
  self.u=self.U.transpose(1,0,2)
  self.a=(self.V*self.V).sum(1)
  self.h=(self.u*self.u).sum(2)
  self.proj=self.u@self.V
 def energy(self,s):
  return self.B*(self.a[s].sum(0)-self.proj[s].sum(0)**2/(1+self.h[s].sum(0)[:,None]))
 def exact0(self,s,l):return self.energy(s)[l].sum(0)
 def check0(self,s,l):
  z=filtered(setting(self.cfg(s,l)),0)
  Q=np.linalg.qr(np.vstack([z.A*z.tau,np.eye(z.k)]))[0]
  E=(z.T0**2).sum(1)-np.sum((z.T0@Q[:z.n])**2,1)
  e=self.exact0(s,l);err=abs(E-e)
  assert max(err/np.maximum(1.,e))<1e-7
  return self.criterion(e),err.max()
 def optimize0(self,s,l,steps=22):
  # Load and station exchanges. Evaluate projected forces rather than nominal, unmonitored energy.
  s=s.copy();l=l.copy();n0=len(s);ix=self.ix
  for it in range(steps):
   A=self.a[s].sum(0);P=self.proj[s].sum(0);H=1+self.h[s].sum(0)
   vals=self.B*(A-P**2/H[:,None])
   E=vals[l].sum(0);score=compare(E,self)
   best=score;pair=None
   free=np.setdiff1d(ix,np.r_[s,l]);X=self.a
   # Move a single load to a free node.
   y=compare((E+vals[free][None]-vals[l][:,None]).reshape(-1,len(self.w)),self).reshape(len(l),-1)
   j,u=np.unravel_index(y.argmax(),y.shape)
   if y[j,u]>best+1.e-7:
    best=y[j,u];pair=(s,l.copy());pair[1][j]=free[u]
   # Swap a station and load, retaining the rest of the footprint.
   def field(drops,adds,load):
    h=H[load]+self.h[adds[:,None],load]-self.h[drops[:,None],load]
    v=P[load]+self.proj[adds[:,None],load]-self.proj[drops[:,None],load]
    return (A+X[adds]-X[drops])[:,None,:]-v**2/h[:,:,None]
   for j,t in enumerate(l):
    load=np.broadcast_to(l,(len(s),len(l))).copy();load[:,j]=s
    e=(field(s,np.full(len(s),t),load)*self.B[load]).sum(1)
    y=compare(e,self);u=y.argmax()
    if y[u]>best+1.e-7:
     best=y[u];pair=(s.copy(),l.copy());pair[0][u]=t;pair[1][j]=s[u]
   # Single-station exchange. Marginal exact energy used to shortlist; then recompute shortlisted scores.
   def any_one(ids,sgn):
    v=P[l]+sgn*self.proj[ids[:,None],l]
    h=H[l]+sgn*self.h[ids[:,None],l]
    return (((A+sgn*X[ids])[:,None,:]-v*v/h[:,:,None])*self.B[l]).sum(1)
   remove=any_one(s,-1);add=any_one(free,1)
   i=np.argsort(-compare(remove,self))[:8];j=np.argsort(-compare(add,self))[:8]
   y=compare((remove[i,None,:]+add[None,j,:]-E).reshape(-1,len(E)),self)
   I,R=np.unravel_index(np.argsort(-y)[:24],(len(i),len(j)));i=i[I];j=j[R]
   ee=(field(s[i],free[j],l)*self.B[l]).sum(1)
   y=compare(ee,self);a=y.argmax()
   if y[a]>best+1.e-7:
    best=y[a];pair=(s.copy(),l);pair[0][i[a]]=free[j[a]]
   if pair is None:break
   s,l=pair;assert abs(compare(self.exact0(s,l),self)-best)<1.e-7 and len(np.unique(np.r_[s,l]))==len(l)+n0
  return s,l,it
def search(x,p,n,start,seed):
 seq=[]
 opts=[(x.fromrow(z),z['stage'])for z in start]
 if not opts:
  opts=[((s,l),'origin')for s,l in list(x.starts(p,1,seed))[:1]]
 for j,(s,l) in enumerate(x.starts(p,n,seed)):
  a,b,_=x.select(None,p,(s,l),[1.,1.,.90,1.05,1.,.96][j%6],34)
  opts.append(((a,b),'exchange'))
 for i,((s,l),mode)in enumerate(opts):
  s1,l1,niter=x.optimize0(s,l)
  sc,err=x.check0(s1,l1)
  r=x.rec(mode,s1,l1,sc,1.,i,err);r.update(allfit=x.rank(s1,l1),iters=niter)
  seq.append(r)
 return seq
def loop():
 path=[];sel=[];t=time.perf_counter()
 base=rows(K/'B24_网架局部预选.csv')
 for g,ps in [(35,[24,25,26,27]),(25,[56,58,60,62]),(45,[19,20,21])]:
  x=Active(g)
  for p in ps:
   q=[u for u in base if int(u['g'])==g and int(u['p'])==p]
   for u in sel:
    if u['g']==g and u['p']<p:
     s,l=x.fromrow(u);extra=np.setdiff1d(x.ix,np.r_[s,l])[:p-len(s)]
     q.append(x.rec('earlier',np.r_[s,extra],l,0.,0.,0,0))
   a=search(x,p,9,q,2);path+=a;pick0=max(a,key=lambda u:u['proj']);sel.append(pick0)
   print(g,p,round(pick0['proj'],6),round(pick0['allfit'],6),round(time.perf_counter()-t,1),flush=True)
   tab(K/'B24_力偏差搜索.csv',path);tab(K/'B24_力偏差预选.csv',sel)
if __name__=='__main__':loop()
