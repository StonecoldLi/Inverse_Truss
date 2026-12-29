from core import *
def collect():
 # Original working directory only needed for this extraction and upstream checks.
 ref={r['path']:r for r in rows(N/'audit/delivery_sha256.csv')}
 inputs={};fd=ROOT/'input';fd.mkdir(exist_ok=True)
 def verified(k):
  p=N/k;inputs[k]=digest(p);assert inputs[k]==ref[k]['sha256']
  return p
 hs={}
 for g in allg:
  spec=J(verified(f'handoff/models/G{g}/model.json'))
  r=rows(verified(f'handoff/models/G{g}/members.csv'))
  data=dict(x=np.array(spec['xyz_m']),c=np.array(spec['ends1'])-1,role=np.array(spec['roles']),free=np.array(spec['free_dof0']),
    E=np.array([float(p['E_Pa']) for p in r]),A=np.array([float(p['A_m2']) for p in r]))
  assert np.allclose(spec['EA_N'],data['A']*data['E'],rtol=1e-12)
  assert spec['units']=='m,N,Pa' and spec['positive_Z']=='up'
  assert all((int(x['member1'])==i+1 and np.array_equal([int(x['start1']),int(x['end1'])],data['c'][i]+1) and x['role']==data['role'][i]) for i,x in enumerate(r))
  hs[str(g)]=store(fd/f'G{g}.npz',**data)
 dum(fd/'hashes.json',hs);dum(K/'名义输入来源.json',inputs)
 print('clean nominal input files',len(hs))
def one(g):
  M=model(g);V=M.V
  F=forces(M,np.arange(M.Nsite),1.0)
  U=M.lu.solve(F)
  N1=M.k[None,:]*(M.B@U).T
  err=np.max(abs(N1-(-1.e3*M.k[None,:]*V[M.z])))
  assert err<1.e-5
  # Triangle-inequality screens for all single 0..25% losses. No capacity check.
  c=.25/(1-.25*M.rho)
  v=np.max(abs(V),0)
  # Stress increments per unit loss-induced pseudo-force. Tension positive.
  cv=np.empty(M.m)
  for start in range(0,M.m,320):
   a=np.arange(start,min(start+320,M.m))
   E=M.k[:,None]*(M.B@V[:,a]);E[a,np.arange(len(a))]-=1
   cv[a]=np.max(np.abs(E)/M.A[:,None],0)
  umax=np.abs(U).max(0)*1e3
  sb=np.max(np.abs(N1)/M.A[None,:],axis=1)/1.e6
  bound=umax+np.max(np.abs(N1)*(c*v)[None,:],axis=1)*1.e3
  ss=sb+np.max(np.abs(N1)*(c*cv)[None,:],axis=1)/1.e6
  limit=np.minimum(8./bound,80./ss)
  assert (limit>0).all() and np.isfinite(limit).all()
  return NS(g=g,free=M.free,V=M.V,z=M.z,xyz=M.xyz,nodes=M.nodes,w=M.w,rho=M.rho,limit=limit,c=M.c,role=M.role,top=M.top,x=M.x,A=M.A,k=M.k,L=M.L,N1=N1,disp=umax,stress=sb,ub=bound,sb=ss)
def build():
 fd=R/'vertical';fd.mkdir(exist_ok=False)
 for g in allg:
  t=time.perf_counter();a=one(g)
  store(fd/f'G{g}.npz',**vars(a))
  print(g,len(a.z),len(a.w),np.percentile(a.limit,[0,25,50,100]).round(1),'%.2fs'%(time.perf_counter()-t),flush=True)
 dum(K/'名义响应摘要.json',integrity(fd))
def audit():
 ref={r['path']:r for r in rows(N/'audit/delivery_sha256.csv')}
 details=[]
 for g in allg:
  a=stage(g);p=N/f'models/g{g}.npz';key='models/'+p.name
  assert digest(p)==ref[key]['sha256']
  m=npz(p)
  assert all(np.array_equal(getattr(m,k),getattr(a,k)) for k in ('x','c','role','free','w'))
  eV=np.max(np.abs(m.V-a.V));er=np.max(np.abs(m.rho-a.rho))
  assert eV<1.e-12 and er<1.e-7
  details.append(dict(g=g,family=fam(g),nodes=len(a.x),eligible=len(a.z),members=len(a.c),Verr_m_N=eV,rhoerr=er,lim_min=a.limit.min(),lim_median=np.median(a.limit),lim_max=a.limit.max(),ref_sha=ref[key]['sha256']))
 tab(K/'名义模型核对.csv',details)
 print('verified',len(details))
if __name__=='__main__':
 for x in sys.argv[1:] or ['build']:{'collect':collect,'build':build,'audit':audit}[x]()

