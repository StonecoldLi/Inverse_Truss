from bowcases import *
from bowscore import Bow
from score import cut96,cat,dev
def trial(quick=False):
 tag='C2test' if quick else'C2'
 path=R/'observed'/tag;path.mkdir(exist_ok=True,parents=True)
 p=config(quick);p['batch']=96
 checkdir(R/'beam',p['tables'])
 cfg=path/'plan.json'if quick else L/'C2.json'
 if cfg.exists():assert p==J(cfg)
 else:dum(cfg,p)
 print(dev,tag,digest(cfg),flush=True)
 z=basis(frozen(35,'lean'))
 training=npz(R/'beam/design.npz');a=npz(R/'beam/cases.npz')
 assert not set(training.r[training.r>0])&set(a.r[a.r>0])
 assert not set(training.d[training.d>0])&set(a.d[a.d>0])
 f=Bow(z,training,p)
 for part in (0,1):
  fp=path/f'pred{part}.npz'
  if not fp.exists():
   start=time.perf_counter();batch=p['batch']
   t=case_data(z,a,p,part)
   pack=[]
   for i in range(0,len(t.i),batch):
    y,sv,reader=raw(z,a,t,p,part,i,i+batch)
    pack.append(f.predict(y,sv,reader))
    if i%(batch*100)==0:print(tag,part,i,len(t.i),round(time.perf_counter()-start,2),flush=True)
   ans=cat(pack)
   for mode in modes:assert np.isfinite(ans[mode+'_score']).all()
   if part==0:ans={k:v for k,v in ans.items()if k.endswith('_score')}
   store(fp,**ans)
  if part==0:
   data=vars(npz(fp))
   u={m:cut96(data[m+'_score'])for m in modes}
   th=path/'cuts.json'
   if th.exists():assert J(th)==u
   else:dum(th,u)
 dum(K/(tag+'_动作摘要.json'),dict(plan=digest(cfg),actions=integrity(path)))
 print('decisions sealed',flush=True)
if __name__=='__main__':trial('test'in sys.argv[1:])

