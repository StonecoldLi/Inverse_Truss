"""E. Cross disturbance and cardinality, with independent calibration/test and archived decisions."""
from combined import *
from ccases import heldout,predictions,cases as rod_cases
from conditions import cases as env_cases
from multiscore import run,dev,torch
def config(fast):
 return dict(pop=90 if fast else 89,cal={'100':120 if fast else 6000},test={'100':130 if fast else 12000},
   models={'plain':0,'trend':11,'fold':12},scenarios=['clean','trend','fold'],ps=[4,6],M=108,layout=digest(L/'B2.json'),
   coverage=[.99,.975,.975],upper=.995,fold_K=[.025,.10])
def labels(z,p,part):
 # Use the same single/double prior as C1. Discard the separate hard test set before issuing.
 a=rod_cases(z,p,part);ok=a.typ<3
 return NS(**{k:v[ok]for k,v in vars(a).items()})
def observation(z,p,part,sc):
 t=labels(z,p,part);n=len(t.I);pid=p['pop'];code=int(part=='test')
 ph=env_cases(z.b,n,pid,('clean' if not sc else 'drift'),code).phi
 g=rng(pid,code,5);xi=g.uniform(*p['fold_K'],n)*g.choice([-1.,1.],n) if sc==2 else np.zeros(n)
 ph=np.c_[ph,xi]
 rng1=rng(pid,code,6);rng2=rng(pid,code,7)
 eta=rng1.standard_normal((n,z.q,18))[:,:,:z.h].reshape(n,-1)
 aux=ph+rng2.standard_normal(ph.shape)*z.tau
 y=[]
 for j in range(0,n,512):
  h=slice(j,j+512);y.append(mean(z,t.I[h],t.d[h],ph[h])+eta[h])
 return np.vstack(y),aux
def hs(y,x):
 return hashlib.sha256(y.tobytes()+x.tobytes()).hexdigest()
def trial(z,w,y,aux,cut=None):
 Y=transform(w,y,aux)
 o=run(z,Y,z.s,cut=cut,w=w)
 ids=z.catalog[o['top'][:,0]];D=o['d'][:,0]
 # Verify the highest reported score by predicting that support and its fitted amplitude.
 v=[]
 for j in range(0,len(Y),512):
  s=slice(j,j+512);m=change(z,ids[s],D[s])[:,:,0]@w.P[:z.q*z.h]
  v.append(inner(m,Y[s]-.5*m)-z.cost[(ids[s]<z.m).sum(1)])
 err=np.max(abs(np.concatenate(v)-o['vals'][:,0]))
 assert err<1.e-6,err
 out=dict(win=o['top'][:,0],value=o['vals'][:,0],win_d=D,digest=np.asarray(hs(y,aux)),error=err)
 if cut is not None:
  e,beta_hat=residual(z,w,y,aux,ids,D)
  assert np.isfinite(e).all()
  out.update(size=o['size'],common=o['common'],alarm=o['alarm'],r2=e,theta=beta_hat,accepted=e<=w.limit)
 return out
def gap(z,w,t,o,X):
 v,_=selected_fit(z,w,X,t.index)
 loss=o['value']-v
 assert np.min(loss)>-1.e-5
 return np.maximum(0,loss)
def calib(z,w,p,folder,scenario):
 path=folder/(scenario+'_cal.npz')
 sc=p['scenarios'].index(scenario)
 y,aux=observation(z,p,'cal',sc)
 if not path.exists():store(path,**trial(z,w,y,aux))
 o=vars(npz(path));assert o['digest']==hs(y,aux)
 t=labels(z,p,'cal')
 e=gap(z,w,t,o,transform(w,y,aux))
 return [np.sort(e[t.typ==j])[int(math.ceil((p['cal']['100']+1)*c))-1]for j,c in enumerate(p['coverage'])]
def generate(p,base,cfg,tag):
 verify=[]
 for n in p['ps']:
  z=setup(n);verify.append(check(z))
  for j,(m,k) in enumerate(p['models'].items()):
   w=projector(z,k);folder=base/f'{n}_{m}';folder.mkdir(parents=True,exist_ok=True)
   start=time.perf_counter();file=folder/'rule.json'
   if not file.exists():
    lim={s:calib(z,w,p,folder,s)for s in p['scenarios'][:j+1]}
    cut=np.max(list(lim.values()),axis=0)
    dum(file,dict(calib=lim,limit=w.limit,cut=cut))
   c=J(file)['cut']
   print('p',n,m,'cal',np.round(c,3),round(time.perf_counter()-start,2))
   for sc,name in enumerate(p['scenarios']):
    out=folder/(name+'_test.npz')
    if out.exists():continue
    y,x=observation(z,p,'test',sc)
    store(out,**trial(z,w,y,x,c))
    print(n,m,name,round(time.perf_counter()-start,2),flush=True)
   torch.cuda.empty_cache()
 tab(K/(tag+'_平衡核验.csv'),verify)
 dum(K/(tag+'_动作摘要.json'),dict(config=digest(cfg),actions=integrity(base)))

def evaluate(p,base,cfg,tag):
 seal=J(K/(tag+'_动作摘要.json'));assert digest(cfg)==seal['config'];checkdir(base,seal['actions'])
 out=[];detail=[]
 for n in p['ps']:
  z=setup(n);h=heldout(z);t=labels(z,p,'test')
  def response_err(I,D):
   out=[]
   for a in range(0,len(I),512):
    sl=slice(a,a+512);u,N=predictions(z,h,t.I[sl],t.d[sl])
    v,M=predictions(z,h,I[sl],D[sl])
    out.append(np.column_stack([((u-v)**2).mean((1,2)),((N-M)**2).mean((1,2))]))
   return np.vstack(out)
  nominal=response_err(np.full_like(t.I,z.m),np.zeros_like(t.d))
  for j,(m,k) in enumerate(p['models'].items()):
   w=projector(z,k);folder=base/f'{n}_{m}';c=J(folder/'rule.json');cut=c['cut']
   assert np.max(abs(np.max([calib(z,w,p,folder,s)for s in p['scenarios'][:j+1]],axis=0)-cut))<1.e-8
   for sc,name in enumerate(p['scenarios']):
    f=folder/(name+'_test.npz');o=vars(npz(f));y,b=observation(z,p,'test',sc)
    assert hs(y,b)==o['digest']
    g=gap(z,w,t,o,transform(w,y,b))
    inside=g<=np.asarray(cut)[t.typ]+1.e-8
    ids=z.catalog[o['win']];D=o['win_d'];ok=o['accepted']
    assert np.array_equal(ok,o['r2']<=c['limit'])
    I0=np.where(o['common'],ids,z.m);D0=np.where(o['common'],D,0.)
    e=response_err(I0,D0)
    for guarded in (0,1):
     allow=ok if guarded else np.ones(len(ok),bool)
     I=np.where(allow[:,None],I0,z.m);wrote=(I<z.m).any(1)
     right=((I[:,:,None]==t.I[:,None,:]).any(2))&(I<z.m)
     bad=((I<z.m)&~right).any(1)
     both=(right.sum(1)==t.typ)&~bad
     assert (~bad|~inside).all() and (~wrote|o['alarm']).all()
     error=np.where(allow[:,None],e,nominal)
     for u,key in enumerate(['healthy','single','double']):
      a=t.typ==u;na=a.sum();nw=(wrote&a).sum();nb=(bad&a).sum()
      den=nw if u else na
      lo,hi=cp(int(nb),int(den),.05/(2*p['M'])) if den else(0.,1.)
      out.append(dict(p=n,model=m,records=k,scenario=name,truth=key,guard=guarded,n=na,alarm=(a&o['alarm']).sum(),
       inside=inside[a].mean(),size=np.median(o['size'][a]),flag=(a&~ok).sum(),model_alert=(a&~ok).sum()/na,
       wrote=nw,fraction=nw/na,wrong=nb,den=den,risk=nb/den if den else'',low=lo,high=hi,exact=(both&a).sum(),
       complete=both[a].mean(),RMSE_U_um=np.sqrt(error[a,0].mean()),RMSE_N=np.sqrt(error[a,1].mean()),
       nominal_U_um=np.sqrt(nominal[a,0].mean()),nominal_N=np.sqrt(nominal[a,1].mean())))
    detail.append(dict(p=n,model=m,scenario=name,win_err=o['error'].item(),r2=c['limit'],**{f'q{j}':v for j,v in enumerate(cut)}))
 assert len(out)==p['M']
 tab(T/(tag+'.csv'),out);tab(K/(tag+'_阈值核验.csv'),detail)
 print('verified',len(out),max(r['win_err'] for r in detail))
def main(fast):
 tag='Epilot'if fast else'E'
 p=config(fast);base=R/'observed'/tag;base.mkdir(exist_ok=True,parents=True)
 cfg=base/'plan.json' if fast else L/(tag+'.json')
 if not cfg.exists():dum(cfg,p)
 assert J(cfg)==p
 print('locked',tag,dev,digest(cfg))
 if not (K/(tag+'_动作摘要.json')).exists():generate(p,base,cfg,tag)
 evaluate(p,base,cfg,tag)
if __name__=='__main__':main('test'in sys.argv)

