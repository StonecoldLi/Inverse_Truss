"""B4. Disjoint station selection. Greedy update in the nuisance-adjusted information metric."""
from conditions import *
from design import numc
def sequence(z,p0,ns=None,check=True):
 # Blocks of q * 3 XYZ degrees of freedom per site; all sites except loads.
 h=z.q*3;m=len(z.m.w);n=len(z.s);k=z.k
 A=(z.A*z.tau).reshape(z.q,n,3,k).transpose(1,0,2,3).reshape(n,h,k)
 V=z.T0.reshape(m,z.q,n,3).transpose(2,1,3,0).reshape(n,h,m)
 scale=.175/(1-.175*z.m.rho)/np.sqrt(numc(z.m))
 T=V*scale
 assert len(set(z.s)&set(z.l))==0
 order=[];K0=np.eye(k);m0=np.zeros((k,m));E=np.zeros(m);ob=[];errs=[]
 q=n if ns is None else min(n,ns)
 for a in range(q):
  left=np.setdiff1d(np.arange(n),np.array(order,int),assume_unique=True)
  inv=np.linalg.inv(K0);U=A[left]
  P=U@inv
  d=T[left]-P@m0;C=P@U.transpose(0,2,1)+np.eye(h)
  # Solve normalized gain without forming any operator across measured degrees of freedom.
  gain=np.einsum('bjk,bjk->bk',d,np.linalg.solve(C,d))
  assert gain.min()>-1.e-8
  val=1-1/(1+E+np.maximum(gain,0))@z.m.w
  idx=val.argmax();pos=left[idx];K0+=A[pos].T@A[pos];m0+=A[pos].T@T[pos];E+=gain[idx]
  order.append(pos);ob.append(float(val[idx]))
  if check and len(order) in (1,p0,q):
   H=A[order].reshape(-1,k);B=T[order].reshape(-1,m)
   S=np.vstack((H,np.eye(k)))
   Q,_=np.linalg.qr(S,mode='reduced')
   C=Q[:-k].T@B;ref=(B*B).sum(0)-(C*C).sum(0)
   er=np.max(abs(ref-E)/np.maximum(1,abs(ref)))
   assert er<1.e-6 and abs(np.dot(z.m.w,ref/(1+ref))-ob[-1])<1.e-8
   errs.append(float(er))
 return z.s[np.array(order)],ob,errs
def paths(g):
 source=pick(J(L/'Budget.json')['designs'],g=g,compare='search_k8')
 m,_,l,P,axes,sd,r=parse(source)
 z=Design(m,P,sd,axes,r,k=8)
 starts=[l]+z.starts()
 p0=min(source['p'],len(m.nodes)-8)
 for ld in starts.copy():
  _,ll=z.improve(ld,p0,1.,2,4)
  starts.append(ll)
 unique=list(dict.fromkeys(tuple(sorted(map(int,u))) for u in starts))
 return z,p0,unique
def make(g):
 z,p0,starts=paths(g);start=time.perf_counter()
 opt=[];base=R/'disjoint';base.mkdir(exist_ok=True)
 for i,ld in enumerate(starts):
  f=base/f'order_{g}_{i}.json'
  l=np.array(ld);s=np.setdiff1d(np.arange(z.n),l)
  cfg=z.asdict(s,l);a=setting(cfg)
  if f.exists():o=J(f);assert o['cfg']==cfg and o['ref']==p0
  else:
   result,seq,err=sequence(a,p0,ns=p0)
   o=dict(cfg=cfg,ref=p0,val=seq[-1],error=max(err));dum(f,o)
  opt.append(o)
  print(g,i,len(starts),p0,round(o['val'],4),round(time.perf_counter()-start,1),flush=True)
 ix=np.argmax([x['val']for x in opt])
 entry=opt[ix]['cfg'];z1=setting(entry);order,seq,err=sequence(z1,p0)
 assert abs(seq[p0-1]-opt[ix]['val'])<1.e-8
 v=dict(g=g,reference=p0,index=int(ix),candidates=opt,chosen=z.asdict(order,z1.l),objective=seq,max_qr_err=max(err))
 f=base/f'order_{g}.json'
 if f.exists():assert J(f)==v
 else:dum(f,v)
 print('selected',g,int(ix),v['chosen']['load_nodes1'],round(time.perf_counter()-start,2),flush=True)
if __name__=='__main__':
 gs=[int(x)for x in sys.argv[1:]]or [100,35,45,25]
 for g in gs:make(g)

