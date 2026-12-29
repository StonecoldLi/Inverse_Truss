"""Independent verification. Reassemble G100 and use continuous Gaussian quadrature on boundary layouts.
No use of trial action scores. Diagnostic estimates below are not confidence certificates."""
from core import *
from scipy.special import roots_legendre
from scipy.optimize import brentq
def physical(r,P=10.,repeats=4,eta=0.):
 M=base_model(100);n=len(M.c);full=M.x.size
 a=M.x[M.c[:,1]]-M.x[M.c[:,0]];length=np.sqrt((a*a).sum(1));k=M.E*M.A/length
 rows=np.zeros((n,full))
 for j,(i,u)in enumerate(M.c):
  rows[j,3*i:3*i+3]=-a[j]/length[j]
  rows[j,3*u:3*u+3]=a[j]/length[j]
 v=rows[:,M.free];nodes=[int(y)-1 for y in r['loads'].split()];loads=np.zeros((full,len(nodes)))
 scale=math.sqrt(repeats/(2*(1+(repeats-1)*eta)))/1.25
 loads[3*np.asarray(nodes)+2,np.arange(len(nodes))]=-1000.*P
 dof=[3*(int(y[:-1])-1)+'XYZ'.index(y[-1])for y in r['sensors'].split()]
 obs=np.searchsorted(M.free,dof);assert np.array_equal(M.free[obs],dof)
 def solve(k0):
  return np.linalg.solve(v.T@(k0[:,None]*v),loads[M.free])[obs].T.ravel()
 ref=solve(k)
 signal=np.stack([(solve(k*(1.-.175*e))-ref)*1.e6*scale for e in np.eye(n)])
 b=np.linalg.solve(v.T@(k[:,None]*v),v.T)
 rho=np.sum(v*b.T,axis=1)*k
 direct=signal*((1.-.175*rho)/.175)[:,None]
 norm=np.linalg.norm(direct,axis=1)
 m=stage(100);tt=(m.N1[np.searchsorted(m.nodes,nodes)][:,None,:]*m.V[obs][None,:,:]).reshape(len(nodes)*len(obs),-1).T*P*1.e6*scale
 error=np.max(abs(tt-direct))
 assert error<2.e-7 and (P!=10. or norm.min()>1.e-8)
 V=direct/np.maximum(norm[:,None],1.e-120);V[norm<1.e-100]=np.eye(V.shape[1])[0]
 return norm,V,rho,weight(M.role),error
def integration(s,rho,w,lam,N):
 # min(LR,lambda) integrates exactly via its single crossing, conditional on d.
 x,g=roots_legendre(N);d=.175+.075*x;g*=.5
 a=s[:,None]*d/(1-rho[:,None]*d)
 total=0.;r=[]
 for b,v in zip(a,w):
  target=math.log(lam/v)
  fn=lambda z:logsumexp(b*(z-.5*b),b=g)-target
  q=brentq(fn,-20,45) if fn(45)>0 else 45.
  total+=v*np.dot(ndtr(q-b),g)+lam*ndtr(-q)
  r.append(q)
 return total,a,g
def mc(V,w,a,q,lam,seed,n=131072):
 # Fresh draws. Cubic-free interpolation at fine resolution used only to assess the numerical margin.
 start=-10.;end=24.;res=256
 x=start+np.arange(round((end-start)*res)+1)/res
 logw=np.log(w)
 table0=[]
 for b,l in zip(a,logw):
  val=np.exp(b[None,:]*(x[:,None]-.5*b))
  table0.append(l+np.log(np.maximum(val@q,1.e-270)))
 t=np.vstack(table0)
 g=rng(167,seed);out=[]
 for j in range(n//2048):
  y=g.standard_normal((2048,V.shape[1]));sel=g.integers(0,len(w),2048)
  z=(y+V[sel]*((4.5+math.sqrt(2.2**2-1)*g.standard_normal(2048))*(g.random(2048)<.5))[:,None])@V.T
  den=.5+.5/2.2*np.exp((z**2-((z-4.5)/2.2)**2)/2).mean(1)
  p=np.clip((z-start)*res,0,len(x)-1.000001);ix=p.astype('i')
  i=np.arange(len(w))
  f=np.exp(t[i,ix]+(p-ix)*(t[i,ix+1]-t[i,ix]))
  # Evaluate with all but the three largest entries, avoiding subtraction of large numbers.
  v=np.partition(f,-3,axis=1)
  drop=np.maximum(v[:,:-3]-lam,0).sum(1)
  miss=np.minimum(np.maximum(v[:,-3:]-lam,0).sum(1),np.maximum(lam-v[:,-3:],0).sum(1))
  out.append((drop+miss)/den)
 X=np.hstack(out)
 return X.mean(),X.std(ddof=1)/math.sqrt(len(X))
def main():
 t=rows(K/'A10_共同报警上界.csv')
 picked={int(r['i']):r for r in t if int(r['round'])>1}
 for kind in ['2站4分向','4竖向']:
  a=sorted((x for x in t if x['type']==kind),key=lambda r:-float(r['upper']))[:3]
  for x in a:picked[int(x['i'])]=x
 result=[]
 for i,r in picked.items():
  s,V,rho,w,gap=physical(r)
  l=float(r['lambda0'])
  u,a,g=integration(s,rho,w,l,96)
  b=integration(s,rho,w,l,144)[0]
  db=abs(b-u);dx=b-float(r['baseline'])
  assert dx>0 and db<1.e-8
  avg,se=mc(V,w,a,g,l,i)
  v=dict(i=i,kind=r['type'],sensors=r['sensors'],loads=r['loads'],err=gap,quad=dx,diff=db,n=131072,emp=1+.15*l-b-avg,se=se,conf_old=r['upper'])
  result.append(v);print(i,round(v['emp'],6),round(se,6),flush=True)
  tab(K/'A10_独立积分.csv',result)
if __name__=='__main__':main()
