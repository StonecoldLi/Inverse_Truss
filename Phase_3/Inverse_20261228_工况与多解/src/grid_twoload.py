"""Fixed-load simultaneous station limits. A single compact certificate for each unresolved load pair.
All bounds refer to the prescribed no-nuisance distribution. No prior choice of station order is assumed.
"""
from grid_discrete import *
from core import digest,store,rows,pick
def majorants(a):
 q=np.r_[0.,np.geomspace(1.e-7,.9,255)]
 y=np.linspace(0.,13.,GRID+1)**2
 c=np.empty((len(a.values),len(q)))
 hint=np.empty(a.values.shape,dtype=np.uint8)
 for i,v in enumerate(a.values):
  c[i]=np.maximum(0.,(v[None,:]-q[:,None]*y).max(1))+1.e-10
  c[i,0]=1.
  assert c[i].max()<=1. and c[i].min()>=0.
  hint[i]=np.argmin(c[i,:,None]+q[:,None]*y,axis=0)
 return NS(q=q,c=c,hint=hint,classes=a.base//(GRID+1),log0=math.log(q[1]),gap=math.log(q[2]/q[1]))
def plane(a,h,L,E,j,anchors=4):
 c=h.c[h.classes,j];m=h.q[j]*E
 v=(m*a.m.w)@a.A.T
 if anchors:
  # Apply the individual saturation cap to the largest contributors (others remain valid if unclipped).
  ix=np.arange(len(E))[:,None]*a.n
  for r in a.order[:anchors]:
   y=np.maximum(0.,(m*a.A[r,np.arange(len(a.m.w))]+c)-1.)*a.m.w
   ii,kk=y.nonzero()
   if len(ii):v-=np.bincount(ii*a.n+r[kk],weights=y[ii,kk],minlength=v.size).reshape(v.shape)
 v=np.maximum(v,0.)
 v[np.arange(len(E))[:,None],L]=-1.
 return (c@a.m.w)+.15*a.lam+2.e-7,v
def fixed(a,h,L,e,p0,steps):
 r=len(L);k=L.shape[1];N=a.n-k;M=len(a.m.w)
 E=a.B[L].sum(1)*coeff(k,e)
 P=np.full((r,a.n),p0/N);P[np.arange(r)[:,None],L]=0.
 best=np.zeros(r,dtype=int);cut=np.zeros(r)+10.;ans=np.zeros((r,M),np.uint8)
 avg=np.zeros((r,M));samples={0,1,2,3,5,9,14,22,34,55,89,steps-1}
 for it in range(steps):
  x=(P@a.A)*E
  pos=np.clip(np.sqrt(x)*(GRID/13.),0.,GRID).astype(np.int32)
  j=h.hint[h.classes,pos]
  b,v=plane(a,h,L,E,j,anchors=0);alpha=2./(it+2)
  avg+=alpha*(h.q[j]-avg)
  if it in samples:
   code=np.rint((np.log(np.maximum(avg,h.q[1]))-h.log0)/h.gap).astype(int)+1
   code=np.where(avg<h.q[1]*.5,0,code).clip(0,255).astype(np.uint8)
   c,w=plane(a,h,L,E,code,anchors=4)
   acc=c[:,None]+np.cumsum(np.sort(w,axis=1)[:,::-1][:,:N],axis=1)
   pa=(acc<.799999).sum(1)
   val=acc[np.arange(r),np.maximum(1,pa)-1]
   take=(pa>best)|((pa==best)&(val<cut))
   best[take]=pa[take];cut[take]=val[take];ans[take]=code[take]
  target=np.maximum(p0,np.minimum(best+1,N));ix=np.argsort(-v,axis=1)
  p=np.zeros_like(P);p[np.arange(r)[:,None],ix]=np.arange(a.n)[None,:]<target[:,None]
  P+=alpha*(p-P)
 assert np.min(best)>0
 return best,ans
def front(a,h,e,L,p0,steps=38):
 k=L.shape[1]
 a.order=np.argsort(-a.A,axis=0)
 def groups():
  for i in range(0,len(L),192):yield slice(i,i+192)
 res=[fixed(a,h,L[t],e,p0,steps)for t in groups()]
 best=np.concatenate([x[0]for x in res]);ans=np.vstack([x[1]for x in res])
 p=int(best.min())
 print('front',a.g,e,len(L),p,np.percentile(best,[10,50,90]),flush=True)
 for m in range(2):
  active=np.flatnonzero(best<=min(a.n-k,p+1))
  if len(active)>1600:break
  for z in range(0,len(active),192):
   x=active[z:z+192];nb,code=fixed(a,h,L[x],e,min(p+1,a.n-k),76+48*m)
   take=nb>best[x];upd=x[take];best[upd]=nb[take];ans[upd]=code[take]
  new=int(best.min());print('rev',a.g,e,m,len(active),new,flush=True)
  if new==p:break
  p=new
 hit=0.;E=a.B[L].sum(1)*coeff(k,e)
 for t in groups():
  c,v=plane(a,h,L[t],E[t],ans[t,:],anchors=4)
  hit=max(hit,float(np.max(c+np.sort(v,axis=1)[:,-p:].sum(1))))
 assert hit<.8
 return p,ans,hit
def main():
 dest=K/'B29_bound';dest.mkdir(exist_ok=True);res=[]
 for g in (35,45):
  a=setup(g);h=majorants(a)
  rr,groups=scan(a,2,True)
  for row in rr:
   if row['all_excluded']:continue
   e=row['eta'];L0=np.concatenate(groups[e])
   t=time.time()
   other=pick(rows(ROOT/'结果/B25_bound.csv'),g=g,k=2,eta=e)
   p0=int(other['necessary'])
   p,cn,hit=front(a,h,e,L0,p0)
   f=dest/('G%d_k2_eta%d.npz'%(g,round(100*e)))
   store(f,stations=p,g=g,eta=e,loads=L0.astype(np.int16),slopes=h.q,codes=cn)
   res.append(dict(g=g,k=2,r=32,eta=e,grid=GRID,bins=BINS,levels=LEVELS,lam=a.lam,retained=len(L0),
         previous=p0,excluded_through=p,necessary=p+1,worst_retained=hit,file='B29_bound/'+f.name,sha256=digest(f)))
   print(g,e,p0,p+1,hit,time.time()-t,flush=True)
 assert len(res)==3
 tab(T/'B29_pair.csv',res)
if __name__=='__main__':main()
