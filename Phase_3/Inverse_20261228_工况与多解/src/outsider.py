"""Independent G100 confirmation and a deliberate 3-member out-of-class test."""
from ccases import *
from shared_rates import reconstruct_file
from scipy.stats import chi2
from ctrial import pred,dev
def setup(smoke):
 m=stage(100);z=basis(frozen(100,'lean'))
 n=120 if smoke else 8000
 fn=R/'observed'/('Cpilot3' if smoke else'C1e');fn.mkdir(exist_ok=True,parents=True)
 cuts=R/'observed/C1/G100_cuts.json'
 assert digest(cuts)==J(K/'C1_G100_动作摘要.json')['actions'][cuts.name]
 p=dict(pop=119 if smoke else 121,n=n,test={'100':n},cut=digest(cuts),plan=digest(L/'C1e.md'),limit=chi2.ppf(.995,36),mesh=600,M=20)
 cfg=fn/'plan.json'if smoke else L/'C1e.json'
 if not cfg.exists():dum(cfg,p)
 else:assert J(cfg)==p
 return p,z,fn,J(cuts),cfg
def truth3(z,p):
 b=cases(z,p,'test');n=p['n'];g=rng(p['pop'],19)
 v=g.choice(z.m,(n,3),p=z.w)
 while True:
  mask=(np.diff(np.sort(v),axis=1)==0).any(1)
  if not mask.any():break
  v[mask]=g.choice(z.m,(mask.sum(),3),p=z.w)
 I=np.vstack([np.column_stack([b.I,np.full(len(b.I),z.m)]),np.sort(v,axis=1)])
 d=np.vstack([np.column_stack([b.d,np.zeros(len(b.I))]),g.uniform(.1,.25,(n,3))])
 typ=np.r_[b.typ,np.full(n,4)]
 mix=g.permutation(len(d))
 return NS(I=I[mix],d=d[mix],typ=typ[mix])
def calculate(z,t,N):
 I=t.I.clip(0,z.m-1);D0=t.d
 H=z.H[I[:,:,None],I[:,None,:]]
 M=np.eye(3)-D0[:,:,None]*H
 return np.linalg.solve(M,D0[:,:,None]*N[I])
def sensor(z,t,p,loc=None):
 e=rng(p['pop'],100,88,int(loc is None))
 ix=t.I.clip(0,z.m-1);x=calculate(z,t,z.N)
 W=z.W[ix,loc[:,None]]if loc is not None else z.W[:,z.s][ix].reshape(len(ix),3,-1)
 Y=np.einsum('biq,bih->bqh',x,W).reshape(len(ix),-1)
 return Y+e.standard_normal(Y.shape)
def residual(z,y,a):
 I=z.catalog[a.top[:,0]];d=a.d[:,0]
 p=y-response(z,I,d,z.s);v=a.extra-response(z,I,d,(a.loc,))
 return dot(p,p)+dot(v,v)
def issue(smoke):
 p,z,folder,cut,cfg=setup(smoke)
 print('locked',digest(cfg),dev,flush=True)
 t=truth3(z,p);y=sensor(z,t,p);ts=time.perf_counter()
 for name in ('initial','active'):
  f=folder/(name+'.npz')
  if not f.exists():
   v,x=pred(z,y,lambda loc:sensor(z,t,p,loc),name,first if name=='active'else None,cut[name]['cut'])
   store(f,**v,**x);del v,x
  if name=='initial':first=vars(npz(f))
  print(name,round(time.perf_counter()-ts,1),flush=True)
 o=npz(folder/'active.npz')
 if not (folder/'response.npz').exists():store(folder/'response.npz',Y=y,r2=residual(z,y,o))
 reconstruct_file(100,(y,o,folder))
 rec=dict(plan=digest(cfg),actions=integrity(folder))
 f=K/(folder.name+'_动作摘要.json')
 if f.exists():assert rec==J(f)
 else:dum(f,rec)
def held_three(z,h,t):
 ix=t.I.clip(0,z.m-1);x=calculate(z,t,h.N)
 u=np.einsum('bim,biq->bmq',z.V[z.z].T[ix],x)*1.e6
 Q=z.H-np.eye(z.m)
 n=np.stack([np.einsum('bik,bi->bk',Q[h.keys[:,j]].T[ix],x[:,:,j])for j in range(3)],2)
 return u,n
def check(z,t,h,u,n):
 ix=np.flatnonzero(t.typ==4)[:80];err=[]
 F=forces(z,z.l,z.spec['down_kN']);a,b=direct(z,F)
 for k in ix:
  j=t.I[k];d=t.d[k]
  U,N=direct(z,h.F,j,d)
  ua,na=direct(z,F,j,d)
  eu=np.max(abs((U-h.U)[z.z]*1.e6-u[k]))
  en=np.max(abs(np.take_along_axis(N-h.N,h.keys,axis=0)-n[k]))
  v=calculate(z,NS(I=j[None],d=d[None]),z.N)
  raw=np.max(abs(z.V[:,j]@v[0]-(ua-a)))/z.sd
  err.append(dict(row0=k,err_um=eu,err_N=en,white_abs=raw))
  assert max(eu,raw)<1.e-5 and en<1.e-5
 return err
def grade(smoke):
 p,z,folder,cut,cfg=setup(smoke);h=heldout(z)
 ref=J(K/(folder.name+'_动作摘要.json'));checkdir(folder,ref['actions'])
 assert digest(cfg)==ref['plan']
 o=npz(folder/'active.npz');w=npz(folder/'G100_actions.npz');v=npz(folder/'response.npz')
 t=truth3(z,p);u,n=held_three(z,h,t)
 assert np.array_equal(v.Y,sensor(z,t,p))and np.array_equal(o.extra,sensor(z,t,p,o.loc))
 tab(K/(folder.name+'_三杆平衡.csv'),check(z,t,h,u,n))
 out=[]
 for method in ('original','within'):
  for gate in (0,1):
   alert=v.r2>p['limit']
   keep=getattr(w,method)&(~alert[:,None]if gate else True)
   edit=np.where(keep,w.I,z.m);d=np.where(keep,w.d if method=='original' else w.adjusted,0.)
   eq=(edit[:,:,None]==t.I[:,None,:])&keep[:,:,None]
   wrong=(keep&~eq.any(2)).any(1)
   dt=np.where(eq,t.d[:,None,:],0.).sum(2)
   far=(eq.any(2)&(abs(d-dt)>.05)).any(1)
   bad=wrong|far
   exact=~bad&(keep.sum(1)==(t.I<z.m).sum(1))
   corr=predictions(z,h,edit,d);err=[((r-b)**2).mean((1,2))for r,b in zip([u,n],corr)]
   for k,name in enumerate([*classes,'triple']):
    mask=t.typ==k;count=int(mask.sum())
    writes=int(keep[mask].any(1).sum());den=writes if k else count
    fail=bad[mask].sum();lo,hi=cp(fail,den,.05/(2*p['M']))if den else(0.,1.)
    out.append(dict(form=name,method=method,guard=gate,n=count,alarm=o.alarm[mask].sum(),alerts=alert[mask].sum(),limit=p['limit'],writes=writes,
       wrong=wrong[mask].sum(),far=far[mask].sum(),bad=fail,den=den,risk=fail/den if den else'',lo=lo,hi=hi,pass5=int(den>0 and hi<=.05),
       complete=exact[mask].sum(),fraction=exact[mask].mean(),u_um=np.sqrt(err[0][mask].mean()),n_N=np.sqrt(err[1][mask].mean()),
       base_u_um=np.sqrt(np.mean(u[mask]**2)),base_n_N=np.sqrt(np.mean(n[mask]**2))))
   print(method,gate,[(x['form'],x['alerts'],x['writes'],x['bad'])for x in out[-5:]],flush=True)
 tab(T/(folder.name+'.csv'),out)
if __name__=='__main__':
 smoke='test'in sys.argv[1:]
 issue(smoke);grade(smoke)
