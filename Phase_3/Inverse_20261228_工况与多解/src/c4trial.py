"""Freeze C4, calibrate on simulations, save blinded actions, then score separately."""
from c3trial import observe,truth,hash_input
from c3score import Rank,cat,dev,torch
from c4core import *
from conditions import scenarios
def config(quick=False):
 return dict(pop=2090 if quick else 2040,ncal=110 if quick else 2000,ntest=90 if quick else 10000,ps=[9],designs=[scheme(9)],
   loops=20,coverage=[.99,.975,.975,.975],amplitude=.98,
   conditions=list(scenarios),forms=['healthy','single','double','triple'],M=96,MC=24,plan=digest(L/'C4.md'))
def paths(quick=False):
 cfg=config(quick);tag='C4pilot'if quick else 'C4';folder=R/'observed'/tag;folder.mkdir(parents=True,exist_ok=True)
 f=folder/'trial.json'if quick else L/'C4.json'
 if not f.exists():dum(f,cfg)
 else:assert J(f)==cfg
 return cfg,tag,folder,f
def order(x,p):
 k=math.ceil((len(x)+1)*p);assert k<=len(x)
 return float(np.sort(x)[k-1])
def learn(z,folder,cfg,sc):
 o=npz(folder/(sc+'_cal.npz'));y,b=observe(z,cfg,sc,'cal')
 assert hash_input(y,b)==o.digest
 t=truth(z,cfg,sc,'cal')
 ref,d=score3(z,project3(z,y,b),cfg['loops'],t.index[:,None])
 delta=o.value-ref[:,0];assert delta.min()>-1.e-5
 sd=scales(z,t.index,d[:,0])
 u=(abs(d[:,0]-t.d)/sd).max(1)
 cut=[max(0.,order(delta[t.typ==j],v))for j,v in enumerate(cfg['coverage'])]
 w=[1.]+[order(u[t.typ==j],cfg['amplitude'])for j in (1,2,3)]
 return dict(scenario=sc,cut=cut,width=w)
def infer_batch(z,method,v,cfg,rule):
 q=method.choose(v,cfg['loops'],rule['cut'],full=True)
 row,ix=q.pop('accepted').T;win=q['win']
 b=v@z.F.T;g=b[row[:,None],z.features[ix]]
 val,mag=profile3(z.H6[ix],z.norm[ix],g,cfg['loops'])
 mag*=z.catalog[ix]!=z.m
 val-=z.cost[z.card[ix]]
 lead=ix==win[row];assert np.array_equal(row[lead],np.arange(len(v)))
 assert np.max(abs(val[lead]-q['value']))<1.e-5
 assert (val+np.array(rule['cut'])[z.card[ix]]>=q['value'][row]-1.e-5).all()
 q['d']=mag[lead]
 q.update(action4(z,win,q['d'],q['common'],row,ix,mag,rule['width']))
 return q
def blind(z,method,cfg,rule,y,b):
 v=project3(z,y,b);bs=48 if dev!='cpu'else 2
 o=cat([infer_batch(z,method,v[i:i+bs],cfg,rule)for i in range(0,len(v),bs)])
 r,theta=post(z,z.catalog[o['win']],o['d'],y,b)
 o.update(digest=np.array(hash_input(y,b)),theta=theta,r2=r,flag=r>z.limit,marked=labels4(z,b))
 return o
def issue(quick=False):
 cfg,tag,folder,f=paths(quick);print(tag,dev,digest(f),flush=True)
 z=prepare3(9);method=Rank(z);start=time.perf_counter()
 values=derivatives(z);tab(K/(tag+'_导数复算.csv'),[values])
 for sc in cfg['conditions']:
  p=folder/(sc+'_cal.npz')
  if not p.exists():
   y,b=observe(z,cfg,sc,'cal');v=project3(z,y,b)
   o=method.predict(v,cfg['loops'],batch=48)
   store(p,**o,digest=np.array(hash_input(y,b)))
  print('calibrated',sc,round(time.perf_counter()-start,1),flush=True)
 rows0=[learn(z,folder,cfg,sc)for sc in cfg['conditions']]
 rule=dict(calibrated=rows0,cut=np.max([a['cut']for a in rows0],0).tolist(),width=np.max([a['width']for a in rows0],0).tolist(),config=digest(f))
 print('rule',rule['cut'],rule['width'],flush=True)
 a=folder/'rule.json'
 if a.exists():assert rule==J(a)
 else:dum(a,rule)
 for sc in cfg['conditions']:
  p=folder/(sc+'_test.npz')
  if not p.exists():
   y,b=observe(z,cfg,sc,'test')
   out=blind(z,method,cfg,rule,y,b);store(p,**out)
   del out,y,b
  print('inferred',sc,round(time.perf_counter()-start,1),flush=True)
 rec=dict(plan=digest(f),actions=integrity(folder));seal=K/(tag+'_动作摘要.json')
 if seal.exists():assert rec==J(seal)
 else:dum(seal,rec)
if __name__=='__main__':
 issue('--quick'in sys.argv)

