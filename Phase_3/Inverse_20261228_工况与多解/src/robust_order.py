"""B14: compare orderings on the 16 pairs retained in B12 plus prior best sites. No outcomes from B12 confirmation."""
from robust import *
from itertools import permutations
def candidates():
 four=sorted((x for x in rows(K/'B12_试算.csv')if x['second']),key=lambda u:-float(u['second']))
 m=stage(100)
 out=[]
 for i,v in enumerate(four):
  sites=np.searchsorted(m.nodes,np.fromstring(v['s'],dtype=int,sep=' ')-1)
  loads=np.searchsorted(m.nodes,np.fromstring(v['l'],dtype=int,sep=' ')-1)
  d=sensor_positions(1);d.update(stations1=(m.nodes[sites]+1).tolist(),load_nodes1=(m.nodes[loads]+1).tolist())
  out.append(d)
 assert len(out)==16
 return out
def calculate(d,perm):
 z=setting(d);P=np.argsort(perm,axis=1)
 rank=np.empty((len(P),80));rank=rank[:,:75]
 u=0.;v=0.;ref=[];err=0.
 c=np.array([.11,.15,.20,.24])[:,None]/(1.-z.m.rho[None,:]*np.array([.11,.15,.20,.24])[:,None])
 x=np.linspace(-1.,1.,8)[P]
 for j in [1,2,3,4]:
  a=active_basis(z,j)
  A=np.vstack([a.A*a.tau,np.eye(15)])
  U=np.linalg.qr(A[:,:14])[0]
  B=np.zeros((len(A),8))
  for k in range(8):B[k*6:(k+1)*6,k]=A[k*6:(k+1)*6,8]
  C=np.pad(z.T0.T,((0,15),(0,0)))
  V=C-U@(U.T@C);W=B-U@(U.T@B)
  t=x[:1]@B.T;t[0,-1]=1.
  assert np.max(abs(t-A[:,14]))<1.e-8
  base=(V*V).sum(0)
  G=W.T@V;M=W.T@W
  # Frequency-weighted derivative wrt squared projected template length.
  b=np.sqrt(np.maximum(base,1.e-18))
  deriv=np.exp(-.5*(c*b-3.)**2)*c/(2*b*math.sqrt(2*math.pi))
  H=(G*(deriv.mean(0)*z.m.w))@G.T
  penalty=(x*(x@H)).sum(1)/(1.+(x*(x@M)).sum(1))
  u+=penalty/4
  ref.append((base,G,M))
  Q=np.linalg.qr(A)[0]
  r=C-Q@(Q.T@C)
  err=max(err,float(abs((r*r).sum(0)-base+(x[0]@G)**2/(1.+x[0]@M@x[0])).max()))
  assert err<1.e-7
 ix=np.unique(np.r_[0,np.argsort(u,kind='stable')[:250]])
 out=[]
 for b,g,w in ref:
  e=b-(x[ix]@g)**2/(1.+(x[ix]*(x[ix]@w)).sum(1)[:,None]);assert e.min()>-1.e-7
  out.append((ndtr(c[None]*np.sqrt(np.maximum(0,e))[:,None,:]-3.)@z.m.w).mean(1))
 value=np.mean(out,axis=0);k=value.argmax();best={**d,'load_nodes1':list(np.asarray(d['load_nodes1'])[perm[ix[k]]].tolist())}
 return best,dict(before=value[0],after=value[k],gain=value[k]-value[0],err=err,order=' '.join(map(str,best['load_nodes1'])),stations=' '.join(map(str,best['stations1'])))
if __name__=='__main__':
 perm=np.array(list(permutations(range(8))))
 summary=[];data=[]
 for j,d in enumerate(candidates()):
  a,x=calculate(d,perm);print(j,x,flush=True);summary.append(dict(j=j,**x));data.append(a)
 tab(K/'B14_载序筛选.csv',summary);dum(R/'b14_order.json',data)
