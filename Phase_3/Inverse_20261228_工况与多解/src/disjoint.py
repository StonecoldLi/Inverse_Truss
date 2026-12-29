"""B4. Probe only the nuisance-informed disjoint prefixes, freeze, simulate and grade."""
from nested import *
def item(g,p,s,l,z):
 assert not (set(s)&set(l))
 return dict(key=f'B4_G{g}_p{p}',noise_width=3*len(s),**z.asdict(s[:p],l))
def pilot(g):
 base=R/'disjoint';file=base/f'probe_{g}.json'
 if file.exists():return J(file)
 cfg=J(base/f'order_{g}.json')
 m,s,l,P,axes,sig,r=parse(cfg['chosen']);z=Design(m,P,sig,axes,r,8)
 assert len(s)==len(m.nodes)-8 and len(set(s)&set(l))==0
 trials={};N=len(s);st=time.perf_counter()
 def probe(n):
  x=item(g,n,s,l,z)
  if n not in trials:
   a=setting(x);a.noise_width=x['noise_width']
   F=Reduced(a);q=dict(n0=4000,n2=5000,pop=92)
   tests=('clean','drift')
   h=max(cut96(evaluate(a,F,q,sc,0)['score'])for sc in tests)
   v={}
   for sc in tests:
    o=evaluate(a,F,q,sc,2)
    i=cases(a,q['n2'],q['pop'],sc,2).i
    v[sc]=float(np.mean((o['score']>h)&(o['pre']==i[:,None]+1).any(1)))
   trials[n]=dict(p=n,score=min(v.values()),**v)
   print('pilot',g,n,round(trials[n]['score'],4),round(time.perf_counter()-st,1),flush=True)
  return trials[n]['score']
 if probe(N)>=.82:
  lo=0;hi=N
  while hi-lo>1:
   mid=(lo+hi)//2
   if probe(mid)>=.82:hi=mid
   else:lo=mid
 main=min([n for n,x in trials.items()if x['score']>=.82]or[N])
 shift=max(1,math.ceil(.08*main))
 b=min([int(x['p'])for x in rows(T/'B3.csv')if int(x['g'])==g and x['all6']=='1'])
 picks=[b,main,main-1,main+1,main-shift,main+shift]
 if g==100:picks=list(range(1,N+1))
 cand=sorted(set(p for p in picks if 1<=p<=N))
 out=dict(g=g,seed=92,main=main,baseline=b,shift=shift,results=list(trials.values()),designs=[item(g,p,s,l,z) for p in cand])
 dum(file,out);return out
def lock():
 v=[pilot(g)for g in anchors];items=[x for g in v for x in g['designs']]
 plan=dict(pop=93,n0=40000,n1=30000,n2=40000,qt=.96,M=len(items)*12,main='track',ties=1.e-8,designs=items)
 f=L/'B4.json'
 if not f.exists():dum(f,plan)
 else:assert J(f)==plan
 print('locked',len(items),plan['M'],digest(f),flush=True)
def do_b4():
 tag='B4';cfg=L/(tag+'.json');folder=R/'observed'/tag;folder.mkdir(exist_ok=True,parents=True)
 p=J(cfg)
 assert p['M']==len(p['designs'])*12
 for d in p['designs']:
  dest=folder/(d['key']+'.npz')
  assert not set(d['stations1'])&set(d['load_nodes1'])
  if dest.exists():continue
  t0=time.perf_counter();z=setting(d);z.noise_width=d['noise_width'];f=Reduced(z);err=check(z,f)
  data={'err':err};cuts=[]
  for sc in ('clean','all','drift'):
   x=evaluate(z,f,p,sc,0)['score'];data[sc+'_cal']=x;cuts.append(cut96(x))
  u=data['threshold']=max(cuts)
  for sc in scenarios:
   H=evaluate(z,f,p,sc,1);A=evaluate(z,f,p,sc,2)
   data[sc+'_H']=H['score']
   for k,v in A.items():data[sc+'_'+k]=v
  store(dest,**data)
  print(d['key'],round(u,4),'error',round(err,12),'sec',round(time.perf_counter()-t0,1),flush=True)
  del data,z,f;torch.cuda.empty_cache()
 dum(K/(tag+'_动作摘要.json'),dict(plan=digest(cfg),actions=integrity(folder)))
 grade(tag)
if __name__=='__main__':
 for arg in sys.argv[1:]or['lock','run']:
  {'lock':lock,'run':do_b4}[arg]()

