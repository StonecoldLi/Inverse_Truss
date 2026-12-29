from conditions import *
from condition_score import *
from score import cut96,cat
def plan():
 return dict(pop=41,ncal=50000,nH=40000,nD=40000,nfit=12000,M=480,methods=list(methods),scenarios=list(scenarios),
  q=.96,method='higher',layout_hash=digest(L/'B_layouts.json'),parts=['H','D'])
def specs(key):
 return [m for m in methods if (key=='clean' or key=='all' and m!='plain' or key=='drift' and m=='track')]
def trial(z,profiles,stream,cuts=None,nfit=0):
 outs={k:[]for k in profiles};fit=[];hh=hashlib.sha256()
 for y,x in stream:
  hh.update(memoryview(y).cast('B'));hh.update(memoryview(x).cast('B'))
  take=min(nfit,len(y));pack={}
  for mode,f in profiles.items():
   o,b=f.solve(y,x)
   if cuts is None:
    outs[mode].append(o['score']);continue
   outs[mode].append({k:o[k]for k in ('score','pre','lead','dhat','gap','edgegap')})
   if take and f.adapt:
    part={k:v[:take]for k,v in o.items()};alarm=(part['score']>cuts[mode])
    beta,dhat=f.refit(f.input(y[:take],x[:take]),b[:take],part,alarm)
    pack[mode]=beta*f.tau[:f.k];pack[mode+'_d']=dhat
    if mode=='adapt':
     pack['nullfit']=b[:take]*f.tau[:f.k]
     pack['read']=x[:take,:f.k]
  if pack:fit.append(pack)
  nfit-=take
 if cuts is None:ans={k:np.concatenate(v)for k,v in outs.items()}
 else:
  ans=cat(fit) if fit else {}
  for mode,val in outs.items():ans.update({mode+'_'+k:v for k,v in cat(val).items()})
 ans['input_sha']=np.asarray(hh.hexdigest())
 return ans
def work(p,d,folder,quick=False):
 z=setting(d);key=d['key'];t0=time.perf_counter()
 F={k:Profile(z,k)for k in methods}
 assert len(methods)*len(scenarios)*8*2==p['M']
 pars=dict()
 for mode,f in F.items():
  pars[mode]=dict(rank=f.rank,columns=f.k,aux=f.k if f.aux else 0,cond=f.cond,gain=z.m.w@f.gain)
  if f.aux:pars[mode]['se']=f.SE.tolist()
 def do(sc,part,n,keys,cuts=None):
  pop=p['pop'];t=cases(z,n,pop,sc,part)
  return trial(z,{k:F[k] for k in keys},obs(z,t,pop,part),cuts,p['nfit'] if cuts is not None else 0)
 cuts={m:-1.e300 for m in F};details=[]
 for sc in ('clean','all','drift'):
  keys=specs(sc);path=folder/(key+'_'+sc+'_cal.npz')
  if path.exists():a=vars(npz(path))
  else:
   a=do(sc,0,p['ncal'],keys);store(path,**a)
  for k in keys:
   assert len(a[k])==p['ncal'] and np.isfinite(a[k]).all()
   u=cut96(a[k]);cuts[k]=max(cuts[k],u);details.append(dict(scenario=sc,mode=k,threshold=u))
 record=dict(key=key,thresholds=cuts,calibration=details,parameters=pars,tau=z.tau.tolist(),names=z.names)
 cfg=folder/(key+'.json')
 if cfg.exists():assert J(cfg)==record
 else:dum(cfg,record)
 print(key,'cal',*[round(x,3)for x in cuts.values()],round(time.perf_counter()-t0,2),flush=True)
 for sc in scenarios:
  for part,tag in [(1,'H'),(2,'D')]:
   file=folder/(key+'_'+sc+'_'+tag+'.npz')
   if not file.exists():
    arr=do(sc,part,p['n'+tag],F,cuts)
    assert len(arr['adapt'])==p['nfit']
    store(file,**arr)
    del arr
  print(key,sc,'sec',round(time.perf_counter()-t0,2),flush=True)
def main(quick=False):
 prefix='Btest'if quick else'B'
 p=plan()
 if quick:p.update(pop=42,nH=600,nD=600,nfit=250,ncal=750)
 folder=R/'observed'/prefix;folder.mkdir(exist_ok=True,parents=True)
 file=folder/'plan.json'if quick else L/'B.json'
 if file.exists():assert p==J(file)
 else:dum(file,p)
 print('locked',prefix,digest(file),dev)
 for d in J(L/'B_layouts.json'):
  if quick and d['key']not in ('G100_lean','G25_plus'):continue
  work(p,d,folder,quick)
  torch.cuda.empty_cache()
 dum(K/(prefix+'_动作摘要.json'),dict(plan=digest(file),actions=integrity(folder)))
if __name__=='__main__':main('test'in sys.argv[1:])

