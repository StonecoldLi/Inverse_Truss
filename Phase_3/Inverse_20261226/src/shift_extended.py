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
 if c.s.project=='six':
  for i in range(2):
   h=np.zeros((len(df),len(c.ld)));h[:,i]=df
   modes.append(Wh(h))
 else:modes.append(Wh(-df[:,None]*re[j]/kt))
 modes=np.array(modes).T;norm=np.linalg.norm(modes,axis=0)
 v0,r,_=np.linalg.svd(modes/np.maximum(norm,1e-12),full_matrices=False)
 basis=v0[:,r>1e-10*r.max()]
 Q=basis if c.s.project else None
 st=c.s.shift
 if st=='other':
  j=np.argsort(-np.linalg.norm(re,axis=1),kind='stable')[1]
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
 meta=dict(support=int(s),support_node1=int(s//3)+1,axis='XYZ'[s%3],spring=ks,reactions=re[j],condensed=kt-ks,rank=basis.shape[1],ret_min=ret.min(),ret_p05=ret[iw[np.searchsorted(cum,.05)]],ret_med=ret[iw[np.searchsorted(cum,.5)]],ret_mean=M.w@ret,base_norm=norm,shift_norm=np.linalg.norm(Wh(base0)),residual_norm=np.linalg.norm(project(Wh(base0)[None],basis)))
 return Q,(altered if st else None),meta
def check_bias():
 rows=[]
 for g in [25,34,35,44,45,54,100,109]:
  M=model(g)
  for arm in (['J','JG'] if g<35 else ['R']):
   for st in ('load','temp','grad','support','all'):
    c=config(M,dict(arm=arm,shift=st,project='all'));T=template(M,c)
    Q,alt,meta=setup(M,c,T);L,b=area(M.x,M.c)
    fixed=meta['support'];f=np.append(M.free,fixed);B=b[:,f]
    for t,d in [(0,0.),(len(M.c)-1,.25),(int(M.lower[0]),.17)]:
     k=M.k.copy();k[t]*=1-d
     z=st in ('support','all');A=B if z else B[:,:-1]
     K=(A.T@diags(k)@A).tocsc()
     if z:K[-1,-1]+=meta['spring']
     temp=int(st in ('temp','all'))+int(st in ('grad','all'))*np.select([M.role=='upper_chord',M.role=='lower_chord'],[1.,-1.],0.)
     load=M.F[:,c.ld]*(1+.001*(st in ('load','all')))
     if z:load=np.vstack([load,[0.,0.]])
     dx=splu(K).solve(load+(A.T@(k*12e-6*L*temp))[:,None])
     y=H(M,c,dx[:len(M.free)]-M.U[:,c.ld])
     if z and len(c.me):y[len(c.rows):]+=A[c.me,-1].toarray()*dx[-1]/M.L[c.me,None]
     err=np.max(abs((y/c.sig[:,None]/np.sqrt(2)).T.ravel()-alt(M,c,np.array([t]),np.array([d]))[0]))
     rows.append(dict(g=g,arm=arm,shift=st,t=t,d=d,err=err));assert err<1e-5,(rows[-1])
 tab(OUT/'audit/shifts.csv',rows)
if __name__=='__main__':check_bias()



