"""Independent bound for the continuous-prior top-three problem on ten cylindrical grids."""
from evaluate import *
import multiprocessing as mp
from scipy.special import logsumexp
R=OUT/'runs/competition';eps=1.e-6
pl=dict(key=616,n=[100000,200000,600000],graphs=list(range(25,35)))
def submit():
 R.mkdir(exist_ok=False)
 for k in ['keys','truth','scores','issued']:(R/k).mkdir()
 dump(R/'start.json',dict(plan=pl,eps=eps,source=sha(__file__),worker=sha(DIR/'src/invert.py'),plan_sha=sha(DIR/'plans/16.md')))
 pc,cc=mp.Pipe();proc=mp.Process(target=worker_entry,args=(cc,));proc.start();cc.close()
 tic=time.time();log=[];checks=[]
 sys.path.insert(0,str(DIR/'toolkit'));from integrals import evidence
 try:
  for g,nn in zip(pl['graphs'],counts(pl)):
   M=model(g);token,st,t,d=roster(M,pl,nn);n=len(st)
   np.savez(R/f'truth/{g}.npz',token=token,st=st,t=t,d=d)
   np.savez(R/f'keys/{g}.npz',token=token,cal=st==0)
   c=config(M,dict(axes='XYZ',pct=100));T=template(M,c);s=np.linalg.norm(T,axis=1)
   pc.send(('new',(T,M.rho,M.w)));assert pc.recv()=='ready'
   rg=rng(616,36,g);a=[];tt=0.;h=hashlib.sha256()
   for i in range(0,n,384):
    j=slice(i,i+384);Y=signal(M,c,t[j],d[j]);Y+=rg.standard_normal(Y.shape);h.update(Y.tobytes())
    pc.send(('batch',(Y,'C',False)));v,dt=pc.recv()
    if isinstance(v,str):raise RuntimeError(dt)
    if not i:
     for m in range(4):
      u=evidence('C',s,T@Y[m],M.rho,order=96,return_moments=False)[0]+np.log(M.w)
      ix=np.argsort(-u)[:4];delta=abs(logsumexp(u[ix[:3]])-v['score'][m])
      eg=u[ix[2]]-u[ix[3]]
      assert delta<eps and (eg<=2*eps or set(ix[:3]+1)==set(v['pre'][m]))
      checks.append(dict(g=g,row=m,abs_score=delta,boundary_gap=eg))
    a.append({k:v[k] for k in ['score','pre','edgegap']});tt+=dt
   res={k:np.concatenate([q[k] for q in a]) for k in a[0]}
   assert all(len(v)==n and np.isfinite(v).all() for v in res.values())
   np.savez(R/f'scores/{g}.npz',token=token,**res)
   log.append(dict(g=g,n=n,seconds=tt,digest=h.hexdigest(),mask=tag(T)))
   print('completed',g,n,'elapsed',time.time()-tic,flush=True)
 finally:
  if proc.is_alive():pc.send(('exit',None))
  proc.join();pc.close()
 assert proc.exitcode==0
 tab(R/'direct.csv',checks);tab(R/'timing.csv',log)
 dump(R/'submitted.json',dict(start=sha(R/'start.json'),**{k:frozen(R/k,'*.npz') for k in ['keys','truth','scores']}))
def issue():
 z=readj(R/'submitted.json');assert sha(R/'start.json')==z['start']
 for k in ['keys','scores']:verify(R/k,'*.npz',z[k])
 cal=[]
 for g in pl['graphs']:
  a=get(R/f'scores/{g}.npz');v=get(R/f'keys/{g}.npz')
  assert np.array_equal(a.token,v.token);cal.append(a.score[v.cal])
 x=np.sort(np.concatenate(cal));assert len(x)==100000;u=x[94999]
 for g in pl['graphs']:
  a=get(R/f'scores/{g}.npz')
  assert np.all((a.pre[:,2]>0)|(a.edgegap<=2*eps))
  np.savez(R/f'issued/{g}.npz',token=a.token,pre=a.pre,regular=a.score>u,lower=a.score>u+eps,upper=a.score>=u-eps,guard=a.edgegap<=2*eps)
 dump(R/'seal.json',dict(submitted=sha(R/'submitted.json'),rank=95000,tau=u,threshold=np.exp(u),issued=frozen(R/'issued','*.npz')))
def grade():
 q=readj(R/'seal.json');assert sha(R/'submitted.json')==q['submitted']
 verify(R/'issued','*.npz',q['issued']);verify(R/'truth','*.npz',readj(R/'submitted.json')['truth'])
 rows=[]
 for g,nn in zip(pl['graphs'],counts(pl)):
  a=get(R/f'issued/{g}.npz');t=get(R/f'truth/{g}.npz')
  assert np.array_equal(t.token,a.token)
  assert all(np.array_equal(v,u) for v,u in zip(roster(model(g),pl,nn),(t.token,t.st,t.t,t.d)))
  H=t.st==1;D=t.st==2;hit=np.any(a.pre==t.t[:,None]+1,1)&D
  rows.append(dict(g=g,nh=H.sum(),nd=D.sum(),fa=(H&a.regular).sum(),fa_lower=(H&a.lower).sum(),hits3=(D&a.regular&hit).sum(),hit_upper=(D&a.upper&(hit|a.guard)).sum(),edge=(D&a.guard&a.upper).sum()))
 v={k:int(sum(t[k] for t in rows)) for k in list(rows[0])[1:]}
 assert [v['nh'],v['nd']]==pl['n'][1:] and v['hit_upper']>=v['hits3'] and v['fa_lower']<=v['fa']
 h=cp(v['hit_upper'],v['nd'])[1];a=cp(v['fa_lower'],v['nh'])[0]
 upper=min(1.,h+q['threshold']*(.05-a)+1e-8)
 obj=dict(**v,tail_each=.025,log_gamma=q['tau'],gamma=q['threshold'],alpha_lower=a,hit_rate_upper=h,numeric_eps=eps,competition_upper=upper,excluded=upper<.8)
 tab(R/'by_graph.csv',rows);tab(R/'summary.csv',[obj]);print(obj)
if __name__=='__main__':globals()[sys.argv[1]]()
