"""Necessary bounds under the clean group of six, disjoint nodes. No trials required."""
from tight import *
from scipy.optimize import linear_sum_assignment
def info(m):
 return [Tight(m,l,320,80,16) for l in (.15,.08,.245,.038,.4)]
def assignment(u,v,k,p):
 n=len(u)
 a=np.broadcast_to(u,(k,n));b=np.broadcast_to(v,(p,n))
 r,j=linear_sum_assignment(np.vstack((a,b)),maximize=True)
 assert len(np.unique(j))==k+p and np.array_equal(r,np.arange(k+p))
 return j[:k],j[k:]
def separate(A,B,k,p,H,steps):
 peak=1.;n,m=A.shape
 assert len(B)==n and p+k<=n
 x=A.mean(0)*B.mean(0)*(p*k)
 best=(-1,-1.)
 for t in range(steps):
  base,b=H.tangent(x)
  w=(B*b)@A.T;np.fill_diagonal(w,-np.inf)
  nr=np.argpartition(w,-p,axis=1)[:,-p:]
  nc=np.argpartition(w,-k,axis=0)[-k:]
  u=np.take_along_axis(w,nr,axis=1).sum(1)
  v=np.take_along_axis(w,nc,axis=0).sum(0)
  ir=top(k,u);ic=top(p,v);ii,jj=assignment(u,v,k,p)
  vals=[u[ir].sum(),v[ic].sum(),.5*(u[ii].sum()+v[jj].sum())]
  j=int(np.argmin(vals))
  def r(a):return (B[a]*A[nr[a]].sum(1)).sum(0)
  def c(a):return (A[a]*B[nc[:,a]].sum(0)).sum(0)
  opt=r(ir)if j==0 else c(ic)if j==1 else (r(ii)+c(jj))*.5
  assert abs(opt@b-vals[j])<1.e-6
  val=base+vals[j]
  if val<peak:peak=val;best=(t,[1.,0.,.5][j])
  if (opt-x)@b<1.e-9:break
  x=x+(opt-x)*(2./(t+4));x=np.maximum(0,x)
 return dict(upper=min(1.,peak+1.e-7),iteration=best[0],row_frac=best[1],lam=H.lam)
def grid(g):
 m=stage(g);n=len(m.nodes);cache=info(m);a=[];summary=[];st=time.perf_counter()
 for k,r in [(8,8),(16,4)]:
  for eta in (0.,.1):
   A,B=inputs(m,9.95,1.25,r,'XYZ',eta)
   state=dict(g=g,k=k,r=r,eta=eta,n=n,available=n-k)
   def calc(p):
    ans=[]
    for h in cache:
     q=separate(A,B,k,p,h,50)
     ans.append(q)
     if q['upper']<.79:break
    v=min(ans,key=lambda x:x['upper'])
    a.append(dict(**state,p=p,**v,excluded=int(v['upper']<.80)))
    return v['upper']
   lo=0;hi=n-k+1;ub=0.
   while lo+1<hi:
    mid=(hi+lo)//2;u=calc(mid)
    if u<.8:lo=mid;ub=u
    else:hi=mid
   summary.append(dict(**state,excluded_through=lo,last_ub=ub,necessary=lo+1 if lo<n-k else'不可行'))
   print(summary[-1],round(time.perf_counter()-st,2),flush=True)
 return a,summary
def truss():
 m=stage(100);n=17;H=info(m);tables=[]
 for h in H:
  z=np.zeros((75,321))
  for i,t in h.tab:z[i]=t
  tables.append(z)
 trials=[];summary=[];ee=np.arange(75)
 for k in (8,16):
  baseR=64//k
  x=np.array(list(itertools.combinations(range(n),k)))
  options=[(0.,r)for r in range(1,baseR+1)]+[(.1,r)for r in [baseR,8,16,32,64,0]if not(k==8 and r==8)]+([(.1,8)]if k==8 else[])
  for eta,r in sorted(set(options)):
   A,B=inputs(m,9.95,1.25,r if r else 10,'XYZ',eta if r else 0.)
   V=B[x].sum(1)
   val=-1.;cnt=0;win=None;total=0
   for i in range(n):
    j=np.flatnonzero((x!=i).all(1));total+=len(j)
    d=V[j]*A[i]
    ids=np.minimum(320,np.floor(np.sqrt(d)*(320/13)+1.e-10)).astype('i')
    upper=np.ones(len(j))
    for h,t in zip(H,tables):
     upper=np.minimum(upper,t[ee,ids].sum(1)+.15*h.lam+1.e-7)
    if val<upper.max():
     val=upper.max();win=(i,j[upper.argmax()])
    cnt+=int((upper>=.80).sum())
   assert total==17*math.comb(16,k)
   rec=dict(g=100,k=k,r=r,eta=eta,n=n,available=n-k,p=1,upper=val,excluded=int(val<.80),count=total,remaining=cnt,
       station1=m.nodes[win[0]]+1,loads1=' '.join(map(str,m.nodes[x[win[1]]]+1)))
   trials.append(rec);print(k,r,eta,val,cnt,flush=True)
   if r==baseR:
    summary.append(dict(g=100,k=k,r=r,eta=eta,n=n,available=n-k,excluded_through=int(val<.8),last_ub=val if val<.8 else 0.,
           necessary=1 if val>=.80 else 2 if k==8 else'不可行'))
   if eta==0 and r in (baseR,1):
    U=[separate(A,B,k,1,h,50)['upper']for h in H]
    assert min(U)+1.e-6>=val
 return trials,summary
if __name__=='__main__':
 all0=[];summary=[]
 for g in [25,35,45]:
  a,b=grid(g);all0+=a;summary+=b;tab(T/'B10_grids.csv',all0)
 u,s=truss();summary+=s
 tab(T/'B10_truss.csv',u);tab(T/'B10.csv',summary)

