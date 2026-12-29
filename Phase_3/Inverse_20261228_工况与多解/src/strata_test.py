"""Independent validation of joint damage/strength strata in 15 loading conditions.
Sampling and accounting separate from evidence evaluation. File names and declared streams are fixed.
"""
from strata_pilot import ROLE, Reduced, tt, dev, torch, station, layout, weights
from supports import *
SOURCES=['core','design','conditions','supports','nested','condition_score','score','strata_pilot','strata_test']
def lock(tag,p):
 cfg=L/(tag+'.json');assert not cfg.exists()
 p.update(protocol=digest(L/(tag+'.md')),parent=digest(L/'B21.json'),conditions=J(L/'B21.json')['conditions'],
  sources={k:digest(ROOT/'src'/(k+'.py'))for k in SOURCES},M=150*len(p['designs']),ties=1.e-8)
 dum(cfg,p)
 print(tag,digest(cfg))
def broad():
 prior=[1/3]*3
 designs=[([9,10,15],[14,13,3,7,4,11,8,21]),([9,11,13,18],[16,3,14,7,10,8,17,21]),
   ([6,8,10,15,18],[16,14,5,11,7,4,13,17]),([6,9,10,11,15,18],[13,17,8,4,5,7,14,16])]
 vals=[dict(layout(s,l,f'B22_{len(s):03d}'),prior=prior,rank_upper=.25) for s,l in designs]
 p=dict(alpha=.012,qt=.957,block=90000,cal=dict(pop=2600,n=180000),health=dict(pop=2601,n=180000),
        damage=[dict(pop=2601,n=810000,low=.10,high=.25)],designs=vals)
 lock('B22',p)
def locked(tag):
 p=J(L/(tag+'.json'))
 assert p['parent']==digest(L/'B21.json') and p['protocol']==digest(L/(tag+'.md'))
 assert p['sources']=={k:digest(ROOT/'src'/(k+'.py')) for k in SOURCES}
 assert p['M']==len(p['designs'])*150 and len(p['conditions'])==15 and p['ties']==1.e-8
 assert p['damage'][0]['low']==.10 and p['damage'][-1]['high']==.25
 for a,b in zip(p['damage'],p['damage'][1:]):assert a['high']==b['low'] and b['low'] in (.15,.20)
 return p
def classifier(z,d):
 f=Reduced(z);u=d['rank_upper'];pri=d['prior']
 assert .10<u<=.25 and min(pri)>0 and abs(sum(pri)-1)<1.e-12
 f.u=tt(u/(1.-u*z.m.rho))
 f.lw=tt(np.log(weights(z,pri)))
 return f
def shards(p,x):
 n=p['block'];assert x['n']%n==0 and x['n']<=100*n
 for j in range(x['n']//n):yield dict(pop=x['pop']*100+j,n0=n,n1=n,n2=n)
def sample(z,x,u,sc,h):
 t=simulate(z,u,sc,h)
 if h==2:
  if x['low']!=.10 or x['high']!=.25:
   t.d=x['low']+(t.d-.1)*((x['high']-x['low'])/.15)
 return t
def runpart(z,f,p,sets,sc,h,cut=0.):
 A=[];I=[]
 for x in sets:
  for u in shards(p,x):
   v=sample(z,x,u,sc,h)
   for y,b in obs(z,v,u['pop'],h,6144):
    o=f.solve(y,b);s=o['score'];assert np.isfinite(s).all()
    A.append(s if h==0 else s>cut)
    if h==2:I.append(o['pre'].astype(np.uint8))
 assert sum(map(len,A))==sum(x['n']for x in sets)
 return np.concatenate(A),np.vstack(I) if I else None
def calculate(tag):
 p=locked(tag);folder=R/'observed'/tag;folder.mkdir(parents=True,exist_ok=True)
 t=time.perf_counter()
 print('start',tag,dev,digest(L/(tag+'.json')),flush=True)
 for d in p['designs']:
  z=station(d);f=classifier(z,d);key=d['key'];q=[]
  for j,sc in enumerate(p['conditions']):
   file=folder/f'{key}_cal_{sc}.npz'
   if not file.exists():store(file,a=runpart(z,f,p,[p['cal']],sc,0)[0])
   a=npz(file);assert len(a.a)==p['cal']['n']
   q.append(float(np.quantile(a.a,p['qt'],method='higher')))
   if (j+1)%3==0:print(key,'cal',j+1,round(time.perf_counter()-t,1),flush=True)
  cut=max(q)
  for j,sc in enumerate(p['conditions']):
   file=folder/f'{key}_test_{sc}.npz'
   if file.exists():continue
   H=runpart(z,f,p,[p['health']],sc,1,cut)[0]
   A,I=runpart(z,f,p,p['damage'],sc,2,cut)
   store(file,H=H,A=A,ids=I,threshold=cut)
   print(key,'test',sc,round(time.perf_counter()-t,1),flush=True)
  del z,f
  torch.cuda.empty_cache()
 info=K/(tag+'_动作摘要.json')
 seal=dict(plan=digest(L/(tag+'.json')),actions=integrity(folder))
 if info.exists():assert J(info)==seal
 else:dum(info,seal)
def truth(z,p):
 ids=[];delta=[]
 for x in p['damage']:
  for u in shards(p,x):
   v=sample(z,x,u,'clean',2);ids.append(v.i);delta.append(v.d)
 i=np.concatenate(ids);d=np.concatenate(delta)
 role=np.array([ROLE.index(k)for k in z.M.role])
 group=3*role[i]+np.searchsorted([.15,.20],d,side='right')
 return i+1,group
def rate(p,key,sc,cut,k,n,g=None):
 k=int(k);n=int(n);lo,hi=cp(k,n,p['alpha']/(2*p['M']))
 return dict(key=key,scenario=sc,threshold=cut,measure='fa' if g is None else 'hit',role=''if g is None else ROLE[g//3],
    d_min_pct='' if g is None else 10+g%3*5,d_max_pct='' if g is None else 15+g%3*5,
    n=n,count=k,rate=k/n,lo=lo,hi=hi,M=p['M'],budget=p['alpha'],passed=int(hi<=.05 if g is None else lo>=.8))
def grade(tag):
 p=locked(tag);folder=R/'observed'/tag;seal=J(K/(tag+'_动作摘要.json'))
 assert seal['plan']==digest(L/(tag+'.json'));checkdir(folder,seal['actions'])
 ids,groups=truth(station(p['designs'][0]),p);ns=np.bincount(groups)
 out=[];rec=[];members=[]
 for d in p['designs']:
  z=station(d);key=d['key']
  assert np.allclose(z.m.w,station(p['designs'][0]).m.w)
  vals=[np.quantile(npz(folder/f'{key}_cal_{sc}.npz').a,p['qt'],method='higher')for sc in p['conditions']];cut=float(max(vals))
  runs=[]
  for sc in p['conditions']:
   r=npz(folder/f'{key}_test_{sc}.npz')
   assert r.threshold==cut and r.ids.shape==(len(ids),3) and len(r.H)==p['health']['n'] and len(r.A)==len(ids)
   right=r.A&(r.ids==ids[:,None]).any(1)
   hits=np.bincount(groups[right],minlength=9);assert hits.sum()==right.sum()
   runs.append(rate(p,key,sc,cut,r.H.sum(),len(r.H)))
   runs.extend(rate(p,key,sc,cut,k,n,g)for g,(k,n)in enumerate(zip(hits,ns)))
   if sc=='clean':
    band=groups%3;index=(ids-1)*3+band
    nums=np.bincount(index,minlength=225);h=np.bincount(index[right],minlength=225)
    for j,(n,k)in enumerate(zip(nums,h)):
     i=j//3
     members.append(dict(key=key,scenario=sc,member1=i+1,start1=z.M.c[i,0]+1,end1=z.M.c[i,1]+1,role=z.M.role[i],
        d_min_pct=10+5*(j%3),n=int(n),hits=int(k),rate=k/n))
  a=max((t for t in runs if t['measure']=='fa'),key=lambda t:t['hi'])
  b=min((t for t in runs if t['measure']=='hit'),key=lambda t:t['lo'])
  o=dict(key=key,p=d['p'],raw=d['scalar_reads'],aux=15,threshold=cut,high=a['hi'],low=b['lo'],H_sc=a['scenario'],D_sc=b['scenario'],
     role=b['role'],d_min_pct=b['d_min_pct'],cleared=sum(t['passed']for t in runs),all15=int(all(t['passed']for t in runs)),
     H_n=a['n'],H_count=a['count'],D_n=b['n'],D_hits=b['count'])
  print(tag,o,flush=True);out.append(o);rec.extend(runs)
 assert len(rec)==p['M']
 tab(T/(tag+'.csv'),out);tab(T/(tag+'_strata.csv'),rec);tab(T/(tag+'_members.csv'),members)
if __name__=='__main__':
 tag=sys.argv[1]if len(sys.argv)>1 else 'B22'
 if '--register'in sys.argv:assert tag=='B22';broad()
 else:
  if '--grade'not in sys.argv:calculate(tag)
  grade(tag)
