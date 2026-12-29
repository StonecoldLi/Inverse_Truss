"""Paired diagnostic with 40 fixed structures. No transfer to an unseen population."""
from evaluate import *
from plans import families
import multiprocessing as mp
F=['cyl','sphere','flat','truss']
design={'cyl':('raw_frames','equal','Z85_3x'),'sphere':('further_sphere','Z40','Z40'),'flat':('val_flat','Z15','Z15'),'truss':('val_truss','Z25','Z25')}
R=OUT/'runs/localcal';plan=dict(key=615,n=[20000,10000,10000],design=design)
def each():
 for family in F:
  for g in families[family]:yield family,g
def submit():
 R.mkdir(exist_ok=False)
 for p in ['keys','truth','scores','actions']:(R/p).mkdir()
 dump(R/'start.json',dict(plan=plan,source=sha(__file__),worker=sha(DIR/'src/invert.py'),declaration=sha(DIR/'plans/14.md'),saved_cuts={f:sha(OUT/f'runs/{l}/cuts.json') for f,(l,k,a) in design.items()}))
 pc,cc=mp.Pipe();proc=mp.Process(target=worker_entry,args=(cc,));proc.start();cc.close()
 time0=time.time();tim=[]
 try:
  for f,g in each():
   M=model(g);token,st,t,d=roster(M,plan,plan['n'])
   np.savez(R/f'truth/{g}.npz',token=token,st=st,t=t,d=d)
   np.savez(R/f'keys/{g}.npz',token=token,cal=st==0)
   run,k,design_id=design[f];sp=readj(OUT/f'runs/{run}/start.json')['plan']['spec'][k]
   c=config(M,sp);T=template(M,c);pc.send(('new',(T,M.rho,M.w)));assert pc.recv()=='ready'
   assert tag(T)==readj(OUT/f'runs/{run}/channel/{k}_{g}.json')['template']
   rg=rng(615,36,g);a=[];timing=0.;h=hashlib.sha256()
   for i in range(0,len(t),384):
    j=slice(i,i+384)
    y=signal(M,c,t[j],d[j]);y+=rg.standard_normal(y.shape);h.update(y.tobytes())
    pc.send(('batch',(y,'B',False)));v,dt=pc.recv()
    if isinstance(v,str):raise RuntimeError(dt)
    a.append(v);timing+=dt
   res={k:np.concatenate([v[k] for v in a]) for k in a[0]}
   assert all(len(v)==len(t) and np.isfinite(v).all() for v in res.values())
   np.savez(R/f'scores/{g}.npz',token=token,**res)
   tim.append(dict(g=g,family=f,design_id=design_id,template=tag(T),readings=c.cost*(3 if f=='cyl' else 1),n=len(t),time=timing,digest=h.hexdigest()))
   print(g,'elapsed',time.time()-time0,flush=True)
 finally:
  if proc.is_alive():pc.send(('exit',None))
  proc.join();pc.close()
 assert proc.exitcode==0
 tab(R/'timing.csv',tim)
 dump(R/'submitted.json',dict(start=sha(R/'start.json'),**{k:frozen(R/k,'*.npz') for k in ('truth','keys','scores')}))
def issue():
 z=readj(R/'submitted.json');assert sha(R/'start.json')==z['start']
 for k in ('scores','keys'):verify(R/k,'*.npz',z[k])
 cs=[]
 for f,g in each():
  q=get(R/f'keys/{g}.npz');a=get(R/f'scores/{g}.npz')
  assert np.array_equal(a.token,q.token)
  v,k,label=design[f];fp=OUT/f'runs/{v}/cuts.json';assert sha(fp)==readj(R/'start.json')['saved_cuts'][f]
  raw=readj(fp);x=np.sort(a.score[q.cal]);assert len(x)==20000
  for method in ['pooled','local']:
   b,w=[x[i*20-1] if method=='local' else raw[f'{k}_{i}']['tau'] for i in (960,995)]
   cs.append(dict(family=f,g=g,label=label,calibration=method,threshold=b,write_threshold=w))
   alarm=a.score>b;write=(a.lead>0)&(a.dhat>0)&(a.score>w)
   np.savez(R/f'actions/{method}_{g}.npz',token=a.token,alarm=alarm,issued=a.pre*alarm[:,None],write=a.lead*write)
 tab(R/'cuts.csv',cs);dump(R/'seal.json',dict(submission=sha(R/'submitted.json'),cuts=sha(R/'cuts.csv'),actions=frozen(R/'actions','*.npz')))
def grade():
 z=readj(R/'seal.json');assert z['submission']==sha(R/'submitted.json') and z['cuts']==sha(R/'cuts.csv')
 verify(R/'actions','*.npz',z['actions']);verify(R/'truth','*.npz',readj(R/'submitted.json')['truth'])
 rr=[];ss=[];tail=.05/(4*10*2)
 for f,g in each():
  t=get(R/f'truth/{g}.npz');assert all(np.array_equal(u,w) for u,w in zip(roster(model(g),plan,plan['n']),(t.token,t.st,t.t,t.d)))
  H=t.st==1;D=t.st==2;assert H.sum()==D.sum()==10000
  for method in ['pooled','local']:
   a=get(R/f'actions/{method}_{g}.npz');assert np.array_equal(t.token,a.token)
   x=(H&a.alarm).sum();y=(D&a.alarm&np.any(a.issued==t.t[:,None]+1,1)).sum()
   u,w=cp(x,10000,tail);lo,hi=cp(y,10000,tail)
   rr.append(dict(family=f,g=g,label=design[f][-1],calibration=method,nh=10000,nd=10000,fa=x,hits3=y,alpha=x/10000,R3=y/10000,alo=u,ahi=w,lo=lo,hi=hi,point=int(x<=500 and y>=8000),joint=int(w<=.05 and lo>=.8),healthy_update=(H&(a.write>0)).sum(),correct_update=(D&(a.write==t.t+1)).sum(),wrong_update=(D&(a.write>0)&(a.write!=t.t+1)).sum()))
 for f in F:
  for method in ['pooled','local']:
   q=[v for v in rr if v['family']==f and v['calibration']==method]
   ss.append(dict(family=f,calibration=method,label=design[f][-1],graphs=len(q),**{k:sum(t[k] for t in q) for k in ['nh','nd','fa','hits3','point','joint','healthy_update','correct_update','wrong_update']},**{k+v:fn([t[k] for t in q]) for k in ['alpha','R3'] for v,fn in [('',np.mean),('_min',min),('_max',max)]}))
 tab(R/'by_graph.csv',rr);tab(R/'summary.csv',ss)
 for q in ss:print(q['family'],q['calibration'],q['alpha_min'],q['alpha_max'],q['R3'],q['point'],q['joint'])
def export():
 c=readt(R/'cuts.csv')
 for z in c:
  if z['calibration']!='local':continue
  p=OUT/f"handoff/models/G{z['g']}/masks/{z['label']}"
  a=readj(p/'calibration.json')
  a.update(alarm=float(z['threshold']),strict=float(z['write_threshold']),n=20000,scope='615 single nominal structure and mask, independent Gaussian calibration only')
  dump(p/'calibration_local.json',a)
if __name__=='__main__':globals()[sys.argv[1]]()
