"""Physical perturbations. Condensation of one previously constrained row."""
from config import *
def setup(M,c,T):
 L,b=area(M.x,M.c);B=b[:,M.free];K=(B.T@diags(M.k)@B).tocsc();lu=splu(K)
 u=M.U[:,c.ld]*c.scale
 n=M.N[:,c.ld]*c.scale
 fixed=np.setdiff1d(np.arange(M.x.size),M.free)
 fixed=fixed[fixed%3!=2]
 re=b[:,fixed].T@n; j=np.linalg.norm(re,axis=1).argmax();s=fixed[j]
 bs=b[:,s].toarray().ravel()
 v=-lu.solve(B.T@(M.k*bs));a=B@v+bs
 ks=20*np.median(M.k);kt=ks+np.dot(bs,M.k*a)
 df=H(M,c,v[:,None]).ravel()
 if len(c.me):df[len(c.rows):]+=bs[c.me]/M.L[c.me]
 temp=np.column_stack([np.ones(len(L)),np.select([M.role=='upper_chord',M.role=='lower_chord'],[1.,-1.],0.)])
 free_str=12.e-6*L[:,None]*temp;ut=lu.solve(B.T@(M.k[:,None]*free_str))
 nt=M.k[:,None]*(B@ut-free_str)
 Wh=lambda X:(X/c.sig[:,None]/np.sqrt(2)).T.flatten()
 modes=[]
 for i in range(len(c.ld)):
  f=np.zeros_like(u);f[:,i]=u[:,i];modes.append(Wh(H(M,c,f)))
 for i in range(2):modes.append(Wh(H(M,c,np.repeat(ut[:,i:i+1],len(c.ld),1))))
 order=np.argsort(-np.linalg.norm(re,axis=1),kind='stable')
 assert len(order)>=3
 scope={'first':1,'both':2,'full':len(order)}[c.s.project]
 for rno in order[:scope]:
  ix=fixed[rno]; bx=b[:,ix].toarray().ravel()
  w=-lu.solve(B.T@(M.k*bx));dx=H(M,c,w[:,None]).ravel()
  assert not len(c.me)
  for i in range(2):
   h=np.zeros((len(dx),2));h[:,i]=dx
   modes.append(Wh(h))
 modes=np.array(modes).T;norm=np.linalg.norm(modes,axis=0)
 v0,r,_=np.linalg.svd(modes/np.maximum(norm,1e-12),full_matrices=False)
 basis=v0[:,r>1e-10*r.max()]
 Q=basis if c.s.project else None
 st=c.s.shift
 if st in ('other','third'):
  j=order[1 if st=='other' else 2]
  s=fixed[j];bs=b[:,s].toarray().ravel()
  v=-lu.solve(B.T@(M.k*bs));a=B@v+bs
  kt=ks+np.dot(bs,M.k*a);df=H(M,c,v[:,None]).ravel()
  assert not len(c.me)
  st='all'
 use=lambda k:int(st in (k,'all'))
 mult=1+.001*use('load');z=np.array([use('temp'),use('grad')])
 du=(mult-1)*u+(ut@z)[:,None];N=mult*n+(nt@z)[:,None]
 dis=-bs@N/kt*use('support')
 rho=M.rho+M.k*a**2/kt*use('support')
 N=N+(M.k*a)[:,None]*dis
 base0=H(M,c,du)+df[:,None]*dis
 def altered(M,c,t,d):
  v0=H(M,c,M.V[:,t])+use('support')*df[:,None]*a[t]/kt
  Y=base0.T[None]+v0.T[:,None,:]*(N[t]*(d/(1-d*rho[t]))[:,None])[:,:,None]
  return (Y/c.sig/np.sqrt(2)).reshape(len(t),-1)
 qq=(np.linalg.norm(T@basis,axis=1)/np.maximum(1e-19,np.linalg.norm(T,axis=1)))**2
 ret=np.sqrt(np.maximum(0,1-qq));iw=ret.argsort();cum=M.w[iw].cumsum()
 meta=dict(allowed=fixed[order[:scope]],support=int(s),support_node1=int(s//3)+1,axis='XYZ'[s%3],spring=ks,reactions=re[j],condensed=kt-ks,rank=basis.shape[1],ret_min=ret.min(),ret_p05=ret[iw[np.searchsorted(cum,.05)]],ret_med=ret[iw[np.searchsorted(cum,.5)]],ret_mean=M.w@ret,base_norm=norm,shift_norm=np.linalg.norm(Wh(base0)),residual_norm=np.linalg.norm(project(Wh(base0)[None],basis)))
 return Q,(altered if st else None),meta

