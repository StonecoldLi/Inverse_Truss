"""B22. Upper bound for any three-response-station rule in the support_4 stratum.
A latent change of coordinates permits a valid bound even when the true settlement is unknown.
See plans/B22_support.md for the probability argument. Exploratory calls are not certificates.
"""
from strata_bounds import *
from supports import setting
def reference():
 m=stage(100);d=J(L/'B21.json')['designs'][0]
 a=setting(d);delta=a.delta
 # Common response vectors per settlement micrometre and static force redistribution.
 S=np.zeros((len(a.M.fixed),4));S[a.iz,np.arange(4)]=1.e-6
 g,j=direct(a.M,np.zeros((len(m.free),4)),support=S)
 V=m.V[m.xyz]/delta
 G=g[m.xyz]/delta
 J0=a.Jx[:,0,10:14]
 assert abs(J0-j).max()<1.e-10
 W=np.array([m.role==k for k in ROLE],float)
 W/=W.sum(1,keepdims=True)
 return NS(m=m,v=V,g=G,j=j,N=m.N1*9.95,W=W,delta=delta)
def pack(r,site,load):
 n=len(site);assert site.shape[1]==3 and load.shape==(n,8)
 G=r.g[site].reshape(n,9,4);V=r.v[site].reshape(n,9,75)
 A=np.concatenate([np.tile(G,(1,8,1)),np.broadcast_to(np.eye(4)/2,(n,4,4))],axis=1)
 proj=np.linalg.solve(A.transpose(0,2,1)@A,A.transpose(0,2,1))
 t=np.pad((V[:,None]*r.N[load][:,:,None,:]).reshape(n,72,75),((0,0),(0,4),(0,0)))
 g=np.pad(np.tile(V,(1,8,1)),((0,0),(0,4),(0,0)))
 h,e=proj@t,proj@g
 x0=(t-A@h).transpose(0,2,1);x1=(g-A@e).transpose(0,2,1)
 h=h.transpose(0,2,1);e=e.transpose(0,2,1)
 T=np.stack([x0,x1],axis=2)
 P=np.concatenate([np.broadcast_to(r.j,(n,75,4)),h,e,np.stack([
  (x0*x0).sum(2),2*(x0*x1).sum(2),(x1*x1).sum(2),np.broadcast_to(r.m.rho,(n,75)),
  (r.j*h).sum(2),(r.j*e).sum(2)],axis=2)],axis=2)
 assert np.isfinite(T).all()and P.shape==(n,75,18)and T.shape==(n,75,2,76)
 assert np.min(1.+.18*P[:,:,17])>.9
 return T,P
def null(n,*seed):
 gen=rng(4841,*seed)
 y=gen.uniform(20.,100.,size=(n,4))*gen.choice([-1.,1.],size=(n,4))
 return y,gen.normal(size=(n,76)),gen.uniform(0.,1.,size=n)
def sample_cpu(t,p,y,noise,frac,bins):
 # L for one layout. Null y is a physical settlement vector, not a score.
 n=len(y);j,h,e=p[:,:4],p[:,4:8],p[:,8:12];jt=y@j.T
 logits=noise@t.reshape(-1,76).T;L=np.zeros((n,75))
 for b in range(bins):
  d=.10+.05*(frac[:,None]+b)/bins
  c=d/(1.-d*p[:,15]);jac=1.+c*p[:,17]
  v=(jt-c*p[:,16])/jac
  ok=np.ones_like(L,bool)
  for k in range(4):
   u=abs(y[:,k,None]-c*(h[:,k]+v*e[:,k]))
   ok&=(u>=20.)&(u<=100.)
  scr=c*(logits[:,::2]+v*logits[:,1::2])-.5*c*c*(p[:,12]+v*(p[:,13]+p[:,14]*v))
  L+=np.where(ok,np.exp(np.minimum(scr,40.))/jac,0.)
 return L/bins
def ids(r,line):
 return np.searchsorted(r.m.nodes,np.array([int(i)for i in line.split()])-1)
def anchors3(r):
 x=rows(K/'B22_三站分组必要界.csv')
 left=[u for u in x if not int(u['excluded'])]
 S=np.array([ids(r,u['stations'])for u in left])
 L=np.array([ids(r,u['loads'])for u in left])
 assert len(x)==9439 and len(left)==8219
 return S,L,left
def theoretical(r,P):
 sz=np.sqrt(P[:,:,12])
 # Heuristics only. A few representative least favorable mixtures.
 probs=np.array([[.04,.12,.84],[.09,.18,.73],[.15,.25,.60],[.03,.32,.65],[.18,.08,.74],[.01,.04,.95]])
 return probs
def pilot():
 t0=time.time();r=reference();S,L,table=anchors3(r)
 jx=np.argsort([-float(u['second'])for u in table])
 metrics=[]
 # Include the top pilot at known nominal conditions.
 q=rows(K/'B22_理想检验预试.csv')
 examples=[j for j in range(len(table)) if any(a['p']=='3'and a['sites']==table[j]['stations']and sorted(a['loads'].split())==sorted(table[j]['loads'].split())for a in q[:12])]
 candidates=list(dict.fromkeys([*examples[:6],*jx[:5].tolist()]))
 for j in candidates:
  T,P=pack(r,S[[j]],L[[j]])
  p=theoretical(r,P)
  vals=[]
  for k in range(14):
   x,y,u=null(2304,2496,k)
   logw=sample_cpu(T[0],P[0],x,y,u,2)
   vals.append(logw@r.W.T)
  a=np.vstack(vals)@p.T
  lam=np.quantile(a,.95,axis=0)
  ub=1+.05*lam-np.minimum(a,lam).mean(0)
  k=ub.argmin()
  rec=dict(id=table[j]['i'],stations=table[j]['stations'],loads=table[j]['loads'],screen=table[j]['second'],prior=p[k].tolist(),lam=lam[k],nominal=ub[k])
  print(rec,'time',round(time.time()-t0,2),flush=True);metrics.append(rec)
 tab(K/'B22_支座变换预试.csv',metrics)
if __name__=='__main__':pilot()
