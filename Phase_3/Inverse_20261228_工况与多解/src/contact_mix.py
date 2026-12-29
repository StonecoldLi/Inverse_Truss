"""G100. Condition density for all 10 nuisance components in the trend with four moving supports."""
from core import *
from static_bound import setting0
from contact_probe import trival
from common_upper import host,converted,dev,torch,use_cuda,kl_lower
from itertools import combinations
bounds_min=np.array([.1]*3+[.25,.15]+[20.]*4+[.10])
bounds_max=np.array([.5]*3+[1.25,.65]+[100.]*4+[.35])

def init(m0,p):
 # Three loads 9,12,15. Use p-sensor blocks from the full 14-station model.
 if m0 is None:m0=setting0([3,4,5,6,7,8,10,11,13,14,16,17,18,21])
 return m0
def build(x,s,extra):
 p=len(s);i=np.searchsorted(x.d['stations1'],s)
 assert np.all(np.array(x.d['stations1'])[i]==s)
 y=(np.arange(3)*x.h+(np.arange(3)+3*i[:,None]).reshape(-1,1)).T.ravel()
 A=np.vstack([x.A[y],np.diag(1./x.tau)])
 U=np.zeros((75,len(A),3))
 for j in range(3):U[:,j*3*p:(j+1)*3*p,j]=x.V[:,y[:3*p]]
 # A real physical auxiliary has its own row regardless of how it is used to construct the shift.
 if extra<0:
  M=np.vstack([np.zeros((3,len(A))),np.linalg.pinv(A[:,3:])])
 else:
  B=np.zeros((3,10));B[:,:3]=np.eye(3)*np.sqrt(extra)/.05
  M=np.linalg.pinv(np.vstack([A,B]))[:,:len(A)]
 H=M@U;W=U-A@H;G=W.transpose(0,2,1)@W
 J=x.Jx
 V=J@H
 # A sufficient bound for all three singular values to stay positive on the entire range.
 tol=np.max((.25/(1.-.25*x.M.rho))*np.linalg.norm(V,axis=(1,2)))
 assert tol<.40,tol
 return NS(A=A,U=U,H=H,W=W,G=G,V=V,tol=tol,J=J,N=x.N0,rho=x.M.rho,w=x.m.w)
def draw(block,p,seed,part):
 gen=rng(3131,p,seed,part)
 y=gen.uniform(bounds_min,bounds_max,(block,10))*gen.choice([-1,1],(block,10))
 return y,gen.normal(size=(block,p*9+10)),gen.random(block)

def evaluate(z,y,e,r,bins):
 # A direct 3x3 solve. For audit use only small blocks.
 size=len(y);b=z.N+np.einsum('ijk,bk->bij',z.J,y)
 obs=(e@z.W.transpose(1,0,2).reshape(len(z.A),-1)).reshape(size,75,3)
 total=0.
 for j in range(bins):
  d=.10+.15*(r[:,None]+j)/bins;c=d/(1.-d*z.rho)
  M=np.eye(3)+z.V*c[:,:,None,None];det=np.linalg.det(M)
  assert det.min()>.2
  v=np.linalg.solve(M,b[:,:,:,None])[:,:,:,0]*c[:,:,None]
  latent=y[:,None,:]-np.einsum('mka,bma->bmk',z.H,v)
  inside=((abs(latent)>bounds_min+1.e-10)&(abs(latent)<bounds_max-1.e-10)).all(2)
  arg=np.einsum('bma,bma->bm',v,obs)-.5*np.einsum('bma,mad,bmd->bm',v,z.G,v)
  total+=inside*np.exp(np.minimum(20.,arg-1.e-8))/det
 return total*z.w/bins

def setup(m,ids,extra):
 prob=[build(m,x,extra)for x in ids]
 W=np.array([x.W.transpose(0,2,1)for x in prob])
 A=np.array([np.column_stack([x.H.reshape(75,30),x.G.reshape(75,9),x.V.reshape(75,9)])for x in prob])
 B=np.column_stack([m.Jx.reshape(75,30),m.N0,m.M.rho,m.m.w])
 return prob,W,A,B

def evaluate_set(inputs,raw,bins=4,verify=False):
 prob,W,A,B=inputs;y,e,f=raw;rows=len(prob);n=len(f)
 assert y.shape==(n,10) and A.shape==(rows,75,48) and B.shape==(75,35)
 if use_cuda:
  from mix_cuda import dispatch
  q=converted(W.reshape(rows*225,-1))@converted(e.T)
  v=torch.empty((rows,2,n),device=dev,dtype=torch.float64)
  H=np.column_stack([y,f])
  dispatch('mix_bound',[q,converted(A),converted(B),converted(H.T),converted(np.r_[bounds_min,bounds_max]),v],[rows,n,bins],rows*n)
  out=host(v)
  if verify:
   for j in {0,rows-1}:
    h=min(n,96)
    r,l=trival(evaluate(prob[j],y[:h],e[:h],f[:h],bins))
    assert np.max(abs(np.minimum(out[j,:,:h],4)-np.minimum(np.stack([r,l]),4)))<1.e-7
 else:
  out=np.empty((rows,2,n))
  for i in range(rows):
   for j in range(0,n,384):
    s=slice(j,j+384);out[i,:,s]=np.stack(trival(evaluate(prob[i],y[s],e[s],f[s],bins)))
 assert np.isfinite(out).all() and out.min()>=0
 return out
def develop():
 m=init(None,5);res=[]
 stations=[[3,10,11,21],[3,10,11,16,21],[3,10,14,16,21],[3,8,10,14,16,21]]
 for s in stations:
  p=len(s);vals=[-1,0.,.5,1.,3.,9.,40.]
  jobs=[setup(m,[s],v)for v in vals]
  for v,o in zip(vals,jobs):
   x=np.concatenate([evaluate_set(o,draw(8192,p,3123,i),5,i==0)for i in range(5)],axis=2)[0]
   rest,top=x;price=np.quantile(top,.95)
   r=dict(stations=' '.join(map(str,s)),p=p,extra=v,lam=price,**{'cap'+str(c):1.+.05*price-np.mean(np.minimum(c,rest+np.minimum(price,top)))for c in [1,2,4]})
   res.append(r);print(p,s[2],v,round(price,3),round(r['cap1'],5),round(r['cap2'],5),round(r['cap4'],5),flush=True)
 tab(K/'受压桁架_趋势试算.csv',res)
if __name__=='__main__':develop()
