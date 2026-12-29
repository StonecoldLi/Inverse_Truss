"""G100, mixed four scalar channels. The CUDA path is optional for a complete replay."""
from channel_bounds import *
from channel_screen import spec
def full(p=4):
 m,ax,A,B,L0=menu('mixed');t=time.perf_counter()
 ss=np.asarray(list(itertools.combinations(ax,p)),np.int16);V=B[L0].sum(1)
 gg=grids(m);tables=[table1(t)for t in gg];u=gg[0];rec=[];max0=-1;log=[]
 import torch
 cuda=os.getenv('P3_DEVICE','cuda'if torch.cuda.is_available()else'cpu')!='cpu'
 if cuda:
  from channel_cuda import scan
  def gpu(x):return torch.as_tensor(np.ascontiguousarray(x),dtype=torch.float64,device='cuda')
  b=gpu(V.T);c=gpu(tables[0])
 ii=np.arange(75);counter=0
 high=[];best0=[]
 for start in range(0,len(ss),1024):
  S=ss[start:start+1024];U=A[S].sum(1)
  if cuda:val=scan(gpu(U.T),b,c).cpu().numpy()
  else:
   val=np.zeros((len(S),len(V)))
   for j,site in enumerate(U):
    g=np.minimum(520,np.floor(40*np.sqrt(site*V)+1.e-9)).astype('i')
    val[j]=tables[0][ii,g].sum(1)
  val+=.15*u.lam+1.e-7
  k,l=np.unravel_index(val.argmax(),val.shape)
  max0=max(max0,val[k,l])
  err=np.max(abs(val[k]-u.bound(U[k]*V)))
  assert err<1.e-7,err
  a,h=np.where(val>=.8-1.e-8);E=U[a]*V[h]
  bd=val[a,h];counter+=len(bd);skipped=0;post=0.
  if len(E):
   for trial in gg[1:]:bd=np.minimum(bd,trial.bound(E))
   ids=bd>=.8-1.e-8;post=bd.max()
   if ids.any():rec.append(np.c_[a[ids]+start,h[ids],bd[ids]])
   if not ids.all():high.append(bd[~ids].max())
  high.append(val[val<.8-1.e-8].max(initial=0.))
  log.append(dict(q=p,first_site_row0=start,n=len(S),initial=len(a),after=len(rec[-1])if len(E) and ids.any()else 0,
      upper_checked=val[k,l],post=post,independent_error=err))
  if start%32768==0:print(start,len(ss),round(time.perf_counter()-t,2),counter,len(rec),flush=True)
 part=np.vstack(rec) if rec else np.zeros((0,3))
 r=R/'channels';r.mkdir(exist_ok=True);path=r/f'pass_{p}.npz'
 idx=part[:,:2].astype(int)
 out=dict(q=p,layout_rows=len(ss),load_rows=len(V),total=len(ss)*len(V),initial_ub=max0,highest_discarded=max(high),candidates=counter,remaining=len(part),
  engine='CUDA'if cuda else'NumPy',err=max(i['independent_error']for i in log))
 if len(idx):
  candidates=ss[idx[:,0]];L=L0[idx[:,1]];terms=[];top=[]
  for x in range(0,len(idx),4096):
   a=slice(x,x+4096);E=A[candidates[a]].sum(1)*B[L[a]].sum(1)
   norm=np.sqrt(E)/(1-.175*m.rho)
   q=np.stack([ndtr(norm*aa-bb)@m.w for aa,bb in [(1.,2.95),(1.,2.60),(.8,2.9),(1.,3.50),(1.3,2.95)]],axis=1)
   terms.append(q)
  terms=np.vstack(terms)
  assert len(set(map(tuple,idx)))==len(idx)
  a0=(candidates%3==2).all(1)
  out.update(only_vertical=int(a0.sum()),maximum=float(part[:,2].max()))
  if p==4:assert out['only_vertical']==J(T/'A9_Z4.json')['not_excluded']
  if not path.exists():store(path,channels=candidates,loads=L,upper=part[:,2],terms=terms)
  else:assert np.array_equal(npz(path).channels,candidates)
  temp=np.c_[terms,part[:,2]];ids=np.unique(np.argsort(-temp,axis=0,kind='stable')[:85].ravel())
  table=np.c_[idx[ids],terms[ids,0],part[ids,2]]
  f=r/f'mixed{p}.npz'
  if not f.exists():store(f,ss=ss,L=L0,table=table)
 else:assert p==3
 dum(T/f'A9_grid{p}.json',out);tab(K/f'A9_{p}通道核查.csv',log)
 print(out)
if __name__=='__main__':full(int(sys.argv[1]) if len(sys.argv)>1 else 4)
