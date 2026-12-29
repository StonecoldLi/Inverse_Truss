"""Exchange load and measurement positions with all measured nuisance variables projected.
The proxy for nominal single-member localization is a search criterion. Its values are not used as test rates.
"""
from grid_exchange import *
def calc(x,s,l):
 M=len(x.w);nz=x.z.k;q=x.k;h=x.z.a
 V=x.V;N=x.N[l];G=x.H;J=x.U[l].transpose(1,0,2)
 A=np.zeros((x.n,q,3,nz))
 A[:,:,:,q:-1]=G[:,None];A[:,:,:,-1]=G[:,None,:,0]*h[None,:,None]
 for k in range(q):A[:,k,:,k]=J[:,k]
 A=A.reshape(x.n,3*q,nz)
 T=(V[:,None]*N[None,:,None,:]).reshape(x.n,3*q,M)
 s0=np.zeros(x.n,bool);s0[s]=True
 C=A[s].reshape(-1,nz);B=T[s].reshape(-1,M)
 inv=np.linalg.inv(C.T@C+np.eye(nz))
 b=inv@(C.T@B);W=T-A@b
 E=(W[s]**2).sum((0,1))+(b**2).sum(0)
 # Exact marginal energy gain of adding any one free station, or loss of removing an occupied station.
 L=np.eye(3*q)[None]+np.where(s0[:,None,None],-1.,1.)*(A@inv@A.transpose(0,2,1))
 dl=(np.linalg.inv(L)@W*W).sum(1)
 return E,dl
def compare(E,x):
 # Approximate the mean normal tail with three-point quadrature.
 a=np.array([.175-.075*np.sqrt(.6),.175,.175+.075*np.sqrt(.6)])
 sub=a[:,None]/(1.-a[:,None]*x.rho)
 S=np.sqrt(np.maximum(0.,E))
 return ((5./18)*(ndtr(S*sub[0]-x.bias)+ndtr(S*sub[2]-x.bias))+(4./9)*ndtr(S*sub[1]-x.bias))@x.w
def candidates(x,s,l,clip=15,epoch=0):
 E,dl=calc(x,s,l)
 assert (abs(x.exact(s,l)-E)/np.maximum(1,E)).max()<1.e-6
 S=np.zeros(x.n,bool);S[s]=True
 F=np.ones(x.n,bool);F[l]=False;F[s]=False
 ix=x.ix[F]
 add=compare(E+dl[ix],x);drop=compare(E-dl[s],x)
 a=np.argsort(-add)[:min(clip,len(add))];b=np.argsort(-drop)[:min(clip,len(drop))]
 top=compare((E[None,None,:]+dl[ix[a]][None]-dl[s[b]][:,None]).reshape(-1,len(E)),x)
 for i in np.argsort(-top)[:clip]:
  p,j=divmod(i,len(a));v=s.copy();v[b[p]]=ix[a[j]];yield ('station',v,l)
 # Every load may be exchanged for any unused node or a station. Consider both dropped and added station.
 # Shortlist by approximate energy with weights taken from the projected template at the current design.
 X=(x.V[s]**2).sum((0,1));Y=x.B[l].sum(0)
 alpha=np.divide(E,X*Y,out=np.ones_like(E),where=X*Y>1e-11)
 ia=np.flatnonzero(S);swap_gain=np.zeros_like(dl);swap_gain[s]=dl[s]
 seen=np.zeros(x.n,bool);seen[l]=True
 others=np.flatnonzero(~seen)
 vals=[]
 for j,old in enumerate(l):
  est=(E+S[others,None]*(dl[old]-swap_gain[others]))+(x.B[others]-x.B[old])*X*alpha
  val=compare(est,x)
  for i in np.argsort(-val)[:max(3,clip//3)]:
   vals.append((val[i],j,others[i]))
 for _,j,node in sorted(vals,reverse=True)[:clip]:
  a=l.copy();v=s.copy();a[j]=node;v[s==node]=l[j]
  yield ('exchange' if S[node] else 'load',v,a)
 if epoch%4==0:
  for i in range(len(l)):
   for j in range(i):
    a=l.copy();a[i],a[j]=l[j],l[i];yield ('order',s,a)
def optimize(x,s,l,init,epochs=20,verbose=False):
 g=x.g;score=x.rank(s,l);path=[];seen=set()
 for t in range(epochs):
  r=x.rec('refine',s,l,score,0.,init,t);r.update(step=t,change='base' if t==0 else how)
  path.append(r)
  if verbose:print('refine',g,len(s),init,t,round(score,6),r['change'],flush=True)
  best=score;move=None
  for method,v,a in candidates(x,s,l,12,t):
   key=(tuple(sorted(v)),tuple(a))
   if key in seen:continue
   seen.add(key)
   z=x.rank(v,a)
   if z>best+2.e-6:best=z;move=method,v,a
  if move is None:break
  how,s,l=move;score=best
 sc,e=x.check(s,l);assert abs(sc-score)<1.e-8
 r=x.rec('selected',s,l,score,0.,init,e);path.append(dict(r,step=len(path),change='final'))
 return path
def run():
 path=[];t=time.perf_counter();out=[];sel=[]
 for g,p in [(25,60),(35,27),(45,21),(25,56),(35,25),(45,19)]:
  x=Grid(g);q=x.search(p,9,1);out+=q
  tab(K/'B24_网架多起点.csv',out)
  records=sorted(q,key=lambda z:-z['proj']);a=records[:2]
  if q[0]not in a:a+=[q[0]]
  best=None
  for i,u in enumerate(a):
   s,l=x.fromrow(u)
   pth=optimize(x,s,l,i,epochs=17)
   path+=pth;v=pth[-1]
   print(g,p,i,v['step'],round(u['proj'],6),round(v['proj'],6),round(time.perf_counter()-t,2),flush=True)
   if best is None or v['proj']>best['proj']:best=v
   tab(K/'B24_网架局部搜索.csv',path)
  sel.append(best);tab(K/'B24_网架局部预选.csv',sel)
if __name__=='__main__':run()
