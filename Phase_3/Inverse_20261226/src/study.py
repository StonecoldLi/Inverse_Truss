"""Same-data proxy comparison. Separate generation / blind / release / validation processes."""
from streams import *
from collections import Counter
R=OUT/'runs/learning'
cfg=dict(key=801,graphs=list(range(25,55)),n=[6000]*3)
netnames=['frozen']+[k+str(v) for v in (11,29,47) for k in 'UDJ']
def generate():
 for k in ('inputs','roster','private','predictions','actions'): (R/k).mkdir(exist_ok=False)
 dump(R/'study.json',dict(cfg=cfg,code=sha(__file__),plan=sha(DIR/'plans/05.md')))
 for g,nn in zip(cfg['graphs'],counts(cfg)):
  M=model(g);c=config(M,{});id0,st,t,d=roster(M,cfg,nn)
  E=noise(M,cfg,len(st),[c]);Y=released(M,c,E,slice(None),t,d)
  np.savez(R/f'inputs/{g}.npz',token=id0,Y=Y)
  np.savez(R/f'roster/{g}.npz',token=id0,cal=st==0)
  np.savez(R/f'private/{g}.npz',token=id0,st=st,t=t,d=d)
def save(g,name,token,a,pool=None):
 q={k:a[k] for k in ['score','pre','lead','dhat']}
 if pool is not None:q['pool']=(pool+1).astype('int32')
 np.savez(R/f'predictions/{name}_{g}.npz',token=token,**q)
def rerank(a,pool,d,v,logprior):
 s=np.where(pool>=0,v+logprior[pool],-1.e290);ix=np.argsort(-s,axis=1,kind='stable')
 val=np.take_along_axis(s,ix[:,:4],axis=1);gap=val[:,:3]-val[:,1:]>1e-12
 stop=(gap*np.arange(1,4)).max(1)
 listing=np.take_along_axis(pool,ix[:,:3],axis=1)+1
 listing[np.arange(3)>=stop[:,None]]=0
 return dict(score=a['score'],pre=listing.astype(np.int32),lead=(gap[:,0]*listing[:,0]).astype(np.int32),dhat=np.take_along_axis(d,ix[:,:1],axis=1)[:,0])
def blind():
 from learning import feats,forward,loadweights,T,torch
 from invert import Solver,tt
 from scipy.special import logsumexp
 W={s:loadweights(s) for s in netnames};rows=[];checks=[]
 if len(sys.argv)>2:
  rows=readt(R/'effort.csv');checks=readt(R/'derivative_check.csv')
  assert set(int(z['g']) for z in rows)==set(range(25,int(sys.argv[2])))
 with torch.no_grad():
  for g in cfg['graphs']:
   if len(sys.argv)>2 and g<int(sys.argv[2]):continue
   time0=time.perf_counter();M=model(g);c=config(M,{})
   data=get(R/f'inputs/{g}.npz');Y=data.Y;tok=data.token
   A=template(M,c);u=feats(M,c.rows);devtime=time.perf_counter()
   a=Solver(A,M.rho,M.w).solve(Y,check=True);n=len(Y)
   sec=time.perf_counter()-devtime
   pool=np.argpartition(-a['logs'],9,axis=1)[:,:10]
   border=np.sort(a['logs'],axis=1)[:,-11:-9]
   ties=np.where(border[:,1]-border[:,0]<=1e-12)[0]
   for i in ties:
    idx=np.argsort(-a['logs'][i],kind='stable');vals=a['logs'][i,idx]
    good=np.flatnonzero((vals[:10]-vals[1:11])>1e-12)
    n0=good[-1]+1 if len(good) else 0
    pool[i,:n0]=idx[:n0];pool[i,n0:]=-1
   assert not (R/f'predictions/B_{g}.npz').exists();save(g,'B',tok,a,pool)
   rows.append(dict(g=g,model='B',n=n,online_batch_s=sec))
   b=np.take_along_axis(a['b'],pool,1);s2=np.sum(A*A,1)[pool];rho=M.rho[pool]
   score=lambda d:(d/(1-rho*d))*(b-.5*s2*(d/(1-rho*d)))
   clip=lambda d:d.clip(.1,.25)
   chat=b/np.maximum(s2,1e-24)
   cc=chat.clip(.10/(1-.10*rho),.25/(1-.25*rho));dopt=cc/(1+cc*rho)
   logprior=np.log(M.w)
   for name,d in [('closed',dopt),('shrink',.75*dopt+.25*.175),('zero',np.full_like(b,.175))]:
    sec0=time.perf_counter();q=rerank(a,pool,d,score(d),logprior);dt=time.perf_counter()-sec0
    save(g,name,tok,q);rows.append(dict(g=g,model=name,n=n,online_batch_s=dt))
   k=math.sqrt(2)*1.25e-6
   for name in ['phys']+netnames:
    if name!='phys':
     tic=time.perf_counter();w=W[name];ix=np.arange(len(M.c))
     p,healthy,j=forward(u,w,ix,T(np.zeros(len(ix))))
     J=j.numpy().reshape(len(ix),-1)/k
     setup_t=time.perf_counter()-tic;tic=time.perf_counter()
     qa=Solver(J,np.zeros(len(ix)),M.w).solve(Y)
     pure_t=time.perf_counter()-tic
     save(g,'direct_'+name,tok,qa)
     Hc=(M.U[c.rows,:2].T);r=.175/(1-.175*M.rho)
     pj,_,jp=forward(u,w,ix,T(np.full(len(ix),.175)))
     Ut=Hc[None]+(A*r[:,None]*k).reshape(pj.shape)
     err=norm2=lambda x:np.linalg.norm(x)
     nu=err(pj.numpy()-Ut)/err(Ut)
     inc=err((pj-healthy).numpy().reshape(len(ix),-1)-A*r[:,None]*k)/err(A*r[:,None]*k)
     cos=(J*A).sum(1)/np.maximum(1e-25,np.linalg.norm(A,axis=1)*np.linalg.norm(J,axis=1))
     rows.append(dict(g=g,model='direct_'+name,n=n,online_batch_s=pure_t,setup=setup_t,relative_total=nu,relative_delta=inc,cos_med=np.median(cos),opposed=np.mean(cos<0),jac_rel=err(J-A)/err(A)))
     sel=np.array([0,len(ix)//2,len(ix)-1]);step=1.e-5
     f=lambda d:forward(u,w,sel,T(np.full(len(sel),d)),False)[0].numpy()
     diff=(f(.175+step)-f(.175-step))/(2*step)
     er=err(diff-jp[sel].numpy())/max(err(diff),1e-15)
     checks.append(dict(g=g,model=name,relative_fd=er));assert er<1e-4,(g,name,er)
     del J,pj,p,qa,Ut,jp,j
    tic=time.perf_counter();d=np.full_like(b,.175);rate=[]
    for step in range(3):
     v=score(d);cc=d/(1-d*rho)
     if name=='phys':
      change=(b/np.maximum(s2,1.e-24)-cc)*(1-d*rho)**2
     else:
      change=np.zeros_like(d)
      for i in range(0,n,64):
       sd=slice(i,i+64);ix=pool[sd].ravel()
       jj=forward(u,w,ix,T(d[sd].ravel()))[2].numpy().reshape(len(ix),-1)/k
       ip=np.einsum('bmd,bd->bm',jj.reshape(-1,10,A.shape[1]),Y[sd])
       h=np.einsum('ij,ij->i',jj,A[ix]).reshape(-1,10)
       den=np.einsum('ij,ij->i',jj,jj).reshape(-1,10)
       change[sd]=(ip-cc[sd]*h)/np.maximum(1e-20,den)
     accepted=np.zeros_like(d,bool)
     for alpha in [1.,.5,.25,.125]:
      proposed=clip(d+alpha*change);ok=(~accepted)&(score(proposed)>v+1e-12)
      d[ok]=proposed[ok];accepted|=ok
     rate.append(accepted.mean())
    q=rerank(a,pool,d,score(d),logprior);extra=time.perf_counter()-tic
    label='coupled_'+name
    rows.append(dict(g=g,model=label,n=n,online_batch_s=extra,accept=np.mean(rate)))
    save(g,label,tok,q)
   print('study',g,round(time.perf_counter()-time0,2),flush=True)
   tab(R/'effort.csv',rows);tab(R/'derivative_check.csv',checks)
 dump(R/'prediction_receipt.json',{p.name:sha(p) for p in (R/'predictions').glob('*.npz')})
def issue():
 record=readj(R/'prediction_receipt.json');assert {p.name:sha(p) for p in (R/'predictions').glob('*.npz')}==record
 names=sorted({v.rsplit('_',1)[0] for v in record});cuts={}
 for k in names:
  scores=[];tmp=[]
  for g in cfg['graphs']:
   a=get(R/f'predictions/{k}_{g}.npz');u=get(R/f'roster/{g}.npz')
   assert np.array_equal(a.token,u.token)
   scores.append(a.score[u.cal]);tmp.append((g,a))
  z=np.concatenate(scores);assert len(z)==6000
  cut=np.sort(z)[5759];cuts[k]=cut
  for g,a in tmp:
   alarm=a.score>cut
   np.savez(R/f'actions/{k}_{g}.npz',token=a.token,alarm=alarm,issued=a.pre*alarm[:,None],pick=a.lead*alarm,d=a.dhat*alarm*(a.lead>0))
 dump(R/'thresholds.json',cuts);dump(R/'action_receipt.json',{p.name:sha(p) for p in (R/'actions').glob('*.npz')})
if __name__=='__main__':dict(generate=generate,blind=blind,issue=issue)[sys.argv[1]]()

