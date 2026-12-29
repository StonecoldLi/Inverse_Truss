"""Robustness of frozen Z85 measurements to within-state equicorrelation."""
from evaluate import *
import multiprocessing as mp
R=OUT/'runs/repeat_dependence'
F=OUT/'runs/raw_frames'
spec={'base':(0,False),'ignore10':(.10,False),'known10':(.10,True),'ignore30':(.30,False),'known30':(.30,True)}
plan=dict(key=614,n=[30000]*3,graphs=list(range(25,35)),spec=spec)
def submit():
 R.mkdir(exist_ok=False)
 for s in ['truth','keys','scores','actions']:(R/s).mkdir()
 dump(R/'start.json',dict(plan=plan,base=sha(F/'cuts.json'),plan_sha=sha(DIR/'plans/13.md'),source=sha(__file__),worker=sha(DIR/'src/invert.py')))
 pc,cc=mp.Pipe();proc=mp.Process(target=worker_entry,args=(cc,));proc.start();cc.close()
 log=[]
 try:
  for g,nn in zip(plan['graphs'],counts(plan)):
   M=model(g);token,st,t,d=roster(M,plan,nn);n=len(st)
   np.savez(R/f'truth/{g}.npz',token=token,st=st,t=t,d=d)
   np.savez(R/f'keys/{g}.npz',token=token,cal=st==0)
   for key,(eta,known) in spec.items():
    ratio=np.sqrt(1+2*eta)
    c=config(M,dict(axes='Z',pct=85,sd=1.25/np.sqrt(3.)*(ratio if known else 1.)))
    T=template(M,c);pc.send(('new',(T,M.rho,M.w)));assert pc.recv()=='ready'
    rg=rng(614,36,g);a=[];tim=0.;hh=hashlib.sha256()
    for i in range(0,n,384):
     j=slice(i,i+384)
     y=signal(M,c,t[j],d[j]);y+=rg.standard_normal(y.shape)*(1. if known else ratio)
     hh.update(y.tobytes())
     pc.send(('batch',(y,'B',False)));u,dt=pc.recv()
     if isinstance(u,str):raise RuntimeError(dt)
     a.append(u);tim+=dt
    res={k:np.concatenate([v[k] for v in a]) for k in a[0]}
    assert all(len(v)==n and np.isfinite(v).all() for v in res.values())
    np.savez(R/f'scores/{key}_{g}.npz',token=token,**res)
    log.append(dict(g=g,arm=key,n=n,eta=eta,known=known,cost=3*c.cost,template=tag(T),sigma_equiv=c.s.sd,sha=hh.hexdigest(),seconds=tim))
   print('submitted',g,flush=True)
 finally:
  if proc.is_alive():pc.send(('exit',None))
  proc.join();pc.close()
 assert proc.exitcode==0
 tab(R/'timing.csv',log)
 dump(R/'submitted.json',dict(start=sha(R/'start.json'),**{k:frozen(R/k,'*.npz') for k in ('truth','keys','scores')}))
def issue():
 z=readj(R/'submitted.json');assert sha(R/'start.json')==z['start']
 for k in ('scores','keys'):verify(R/k,'*.npz',z[k])
 assert sha(F/'cuts.json')==readj(R/'start.json')['base']
 c=readj(F/'cuts.json');cuts={}
 for key,(eta,known) in spec.items():
  sample=[]
  for g in plan['graphs']:
   q=get(R/f'keys/{g}.npz');a=get(R/f'scores/{key}_{g}.npz')
   assert np.array_equal(a.token,q.token);sample.append(a.score[q.cal])
  x=np.sort(np.concatenate(sample));assert len(x)==30000
  b,w=[float(x[i*30-1]) if known else c[f'equal_{i}']['tau'] for i in (960,995)]
  cuts[key]=dict(alarm=b,strict=w,origin='614' if known else '612')
  for g in plan['graphs']:
   a=get(R/f'scores/{key}_{g}.npz');alarm=a.score>b;write=(a.lead>0)&(a.dhat>0)&(a.score>w)
   np.savez(R/f'actions/{key}_{g}.npz',token=a.token,alarm=alarm,issued=a.pre*alarm[:,None],write=a.lead*write)
 dump(R/'seal.json',dict(submission=sha(R/'submitted.json'),cuts=cuts,actions=frozen(R/'actions','*.npz')))
def grade():
 z=readj(R/'seal.json');assert z['submission']==sha(R/'submitted.json')
 verify(R/'actions','*.npz',z['actions'])
 verify(R/'truth','*.npz',readj(R/'submitted.json')['truth'])
 rows=[];allrows=[];tail=.05/(4*len(spec))
 for key,(eta,known) in spec.items():
  for g,nn in zip(plan['graphs'],counts(plan)):
   a=get(R/f'actions/{key}_{g}.npz');v=get(R/f'truth/{g}.npz')
   assert all(np.array_equal(j,h) for j,h in zip(roster(model(g),plan,nn),(v.token,v.st,v.t,v.d)))
   assert np.array_equal(a.token,v.token)
   D=v.st==2;Hh=v.st==1;hit=np.any(a.issued==(v.t[:,None]+1),1)&D&a.alarm
   rows.append(dict(config=key,g=g,nh=Hh.sum(),fa=(Hh&a.alarm).sum(),nd=D.sum(),hits3=hit.sum(),healthy_update=(Hh&(a.write>0)).sum(),correct_update=(D&(a.write==v.t+1)).sum(),wrong_update=(D&(a.write>0)&(a.write!=v.t+1)).sum()))
  z={k:int(sum(q[k] for q in rows if q['config']==key)) for k in rows[0] if k not in ('config','g')}
  assert z['nh']==z['nd']==30000
  al,ah=cp(z['fa'],30000,tail);lo,hi=cp(z['hits3'],30000,tail)
  allrows.append(dict(config=key,eta=eta,known=known,**z,alpha=z['fa']/30000,alo=al,ahi=ah,R3=z['hits3']/30000,lo=lo,hi=hi,joint=int(lo>=.8 and ah<=.05)))
 tab(R/'by_graph.csv',rows);tab(R/'summary.csv',allrows)
 for a in allrows:print(a)
if __name__=='__main__':globals()[sys.argv[1]]()
