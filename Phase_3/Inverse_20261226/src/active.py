from streams import *
from evaluate import boot,cp
sys.path.insert(0,str(DIR/'toolkit'))
from integrals import evidence
R=OUT/'runs/active';plan=dict(name='active',graphs=list(range(25,55)),n=[0,12000,12000],key=606)
def make():
 R.mkdir(exist_ok=False)
 for p in ['input','ground','request','supplement','decisions']:(R/p).mkdir()
 for g,nn in zip(plan['graphs'],counts(plan)):
  M=model(g);c=config(M,{});token,st,t,d=roster(M,plan,nn)
  y=released(M,c,noise(M,plan,len(t),[c]),slice(None),t,d)
  np.savez(R/f'input/{g}.npz',token=token,Y=y)
  np.savez(R/f'ground/{g}.npz',token=token,st=st,t=t,d=d)
 dump(R/'lock.json',dict(plan=plan,code=sha(__file__),cuts=sha(OUT/'runs/policy/cuts.json'),spec=sha(DIR/'plans/07.md')))
def like(s,b,r,w):
 v=[]
 for i in range(0,len(b),64):
  block=b[i:i+64];s0,r0=[np.broadcast_to(h,block.shape).ravel() for h in (s,r)]
  v.append(evidence('B',s0,block.ravel(),r0,return_moments=False)[0].reshape(block.shape))
 return np.vstack(v)+np.log(w)
def seal(sub):
 dump(R/(sub+'.json'),{f.name:sha(f) for f in (R/sub).glob('*.npz')})
def ck(sub):assert readj(R/(sub+'.json'))=={f.name:sha(f) for f in (R/sub).glob('*.npz')}
def request():
 cuts=readj(OUT/'runs/policy/cuts.json')
 for g in plan['graphs']:
  M=model(g);c=config(M,{});a=get(R/f'input/{g}.npz');X=template(M,c)
  b=a.Y@X.T;s=np.linalg.norm(X,axis=1);w=like(s,b,M.rho,M.w)
  ix=np.argsort(-w,axis=1,kind='stable')[:,:4];v=np.take_along_axis(w,ix,1)
  from scipy.special import logsumexp
  score=logsumexp(v[:,:3],axis=1);alarm=score>cuts['B_960']['tau'];strict=score>cuts['B_995']['tau']
  gap=v[:,:3]-v[:,1:]>1e-12
  used=(gap*np.arange(1,4)).max(1);eligible=alarm&gap[:,0];u=np.flatnonzero(eligible)
  i=ix[u,:3];B=np.take_along_axis(b[u],i,1);S=s[i]**2;r=M.rho[i];h=(B/np.maximum(1.e-20,S)).clip(.1/(1-.1*r),.25/(1-.25*r))
  active=[];left=M.xyz[c.p:]
  for z in range(0,len(u),48):
   q=slice(z,z+48)
   # n x 3 contenders x possible stations x 3 axes x 2 loads
   Y=M.V.T[i[q]][:,:,left][...,None]*(M.N[i[q],:2]*h[q,:,None])[:,:,None,None,:]
   Y[:,1:]-=Y[:,:1]
   D=(Y**2).sum((3,4));D[np.arange(3)>=used[u][q,None]]=np.inf
   active.extend((c.p+D.min(1).argmax(1)).tolist())
  pick=np.stack([np.full(len(u),c.p),rng(606,99,g).integers(c.p,len(M.z),len(u)),np.array(active,int)],axis=1)
  np.savez(R/f'request/{g}.npz',token=a.token,score=score,alarm=alarm,strict=strict,u=u,i=i,B=B,S=S,pick=pick,used=used[u])
 seal('request')
def grant():
 ck('request')
 for g in plan['graphs']:
  M=model(g);a=get(R/f'request/{g}.npz');y=get(R/f'ground/{g}.npz');u=a.u
  assert np.array_equal(a.token,y.token)
  t=y.t[u].clip(0);d=y.d[u];i=M.xyz[a.pick]
  c=d/(1-M.rho[t]*d)
  x=M.V[i,t[:,None,None]][:,:,:,None]*(M.N[t,:2]*c[:,None])[:,None,None,:]/(1.25e-6*np.sqrt(2))
  for o in range(len(u)):
   _,rev=np.unique(a.pick[o],return_inverse=True)
   for frame in range(2):
    x[o]+=(2*frame-1)*rng(606,100,g,u[o],frame).standard_normal((rev.max()+1,3,2))[rev]/np.sqrt(2)
  np.savez(R/f'supplement/{g}.npz',token=a.token[u],Y=x)
 seal('supplement')
def decide():
 ck('supplement')
 for g in plan['graphs']:
  M=model(g);a=get(R/f'request/{g}.npz');u=a.u;i=a.i;r=M.rho[i];f=get(R/f'supplement/{g}.npz')
  assert np.array_equal(f.token,a.token[u])
  n=len(a.token);out=np.zeros((n,4),int);D=np.zeros((n,4))
  for j in range(4):
   s=a.S;b=a.B
   if j:
    rows=M.xyz[a.pick[:,j-1]]
    extra=M.V[rows[:,None,:],i[:,:,None]][:,:,:,None]*M.N[i,:2][:,:,None,:]/(1.25e-6*np.sqrt(2))
    s=s+(extra**2).sum((2,3));b=b+(extra*f.Y[:,None,j-1,:,:]).sum((2,3))
   h=(b/np.maximum(1.e-20,s)).clip(.1/(1-.1*r),.25/(1-.25*r))
   v=evidence('B',np.sqrt(s).ravel(),b.ravel(),r.ravel(),return_moments=False)[0].reshape(r.shape)+np.log(M.w[i])
   v[np.arange(3)>=a.used[:,None]]=-np.inf;best=v.argmax(1)
   top=np.sort(v,axis=1);unique=top[:,-1]-top[:,-2]>1e-12
   out[u,j]=(i[np.arange(len(i)),best]+1)*unique
   D[u,j]=(h/(1+r*h))[np.arange(len(i)),best]*unique
  assert np.array_equal(out[u,0],a.i[:,0]+1)
  np.savez(R/f'decisions/{g}.npz',token=a.token,lead=out,d=D,alarm=a.alarm,strict=a.strict)
 seal('decisions')
def evaluate():
 ck('decisions');rows=[];summary=[]
 names=['original','next','random','active']
 for g in plan['graphs']:
  a=get(R/f'decisions/{g}.npz');y=get(R/f'ground/{g}.npz')
  assert np.array_equal(a.token,y.token)
  D=y.st==2;correct=(a.lead==y.t[:,None]+1)&D[:,None]
  for j,m in enumerate(names):
   q=correct[:,j];b=correct[:,0];w=correct[:,2]
   rows.append(dict(g=g,method=m,h=(~D).sum(),fa=a.alarm[~D].sum(),n=D.sum(),alarm=a.alarm[D].sum(),correct=q.sum(),gain=(q&~b).sum(),loss=(b&~q).sum(),vs_random=(q.sum()-w.sum())/D.sum(),vs_base=(q.sum()-b.sum())/D.sum(),err=abs(y.d[q]-a.d[q,j]).sum(),okstrict=(q&a.strict).sum(),wrongstrict=(D&~q&a.strict).sum()))
 for m in names:
  v=[q for q in rows if q['method']==m]
  w={k:sum(q[k] for q in v) for k in ('h','fa','n','alarm','correct','gain','loss','err','okstrict','wrongstrict')}
  w['mae']=w['err']/w['correct'];w['R1']=w['correct']/w['n'];w['lo'],w['hi']=cp(w['correct'],w['n'])
  for key in ['vs_random','vs_base']:
   w[key],w[key+'_lo'],w[key+'_hi']=boot([q[key] for q in v],606)
  summary.append(dict(method=m,**w))
 tab(R/'by_graph.csv',rows);tab(R/'summary.csv',summary)
if __name__=='__main__':globals()[sys.argv[1]]()

