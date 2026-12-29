"""ED simulation, segregated from joint_aux inference. Same conditions in the two instrument sets."""
from joint_aux import *
from supports import simulate,obs
from local_pairs import metricrow
from collections import defaultdict
def generate(z,p,sc,part):
 t=simulate(z,p,sc,part)
 a,c,e=[rng(2430,p['pop'],part,l)for l in [1,2,3]]
 ends=e.integers(2,size=len(t.i));start=0
 for y,b in obs(z,t,p['pop'],part,512):
  m,w=request(z,y,b);n=len(y);ix=slice(start,start+n);u=t.i[ix];d=t.d[ix]
  coef=d/(1.-z.M.rho[u]*d)
  N=z.N0[u]+np.einsum('iqk,ik->iq',z.Jx[u],t.phi[ix])
  shift=N*(coef*1.e6/z.M.k[u])[:,None]
  active=((m.j==u[:,None])[:,:,None] & (ends[ix,None,None]==np.arange(2)))[:,:,:,None]
  z0=a.standard_normal((n,3,2,8));z1=np.zeros_like(z0)
  for r in range(1,max(p['repeats'])+1):
   z1+=c.standard_normal(z0.shape)
   if r not in p['repeats']:continue
   s=1.375*np.sqrt(2)*(np.sqrt(.1)*z0+np.sqrt(.9)*z1/r)
   for k in ([1,2]if part==2 else[0]):
    yield start,k,r,y,b,m,w,s+(active*shift[:,None,None,:] if k==2 else 0.)
  start+=n
def infer(z,p,sc,part):
 v=defaultdict(list)
 for start,k,r,y,b,m,w,o in generate(z,p,sc,part):
  if r==p['repeats'][0]and k!=2:v['ask'].append((m.j+1).astype('i2'))
  a=decide(z,m,w,r,o)
  for key,val in a.items():
   if key=='score'or (part!=0 and key in ('member','kind','dhat','strong')):
    v[f'{k}_{r}_{key}'].append(val)
 return {k:np.concatenate(a)for k,a in v.items()}
def pilot():
 p=dict(pop=2420,n0=6000,n1=6000,n2=10000,repeats=[1,4])
 st=time.perf_counter();out=[]
 for t in [2,3,4,5,6,7,9]:
  z=setED(layoutED(t));print('p',t,z.d['stations1'],flush=True)
  cases=['clean','drift_4','support_4']
  cal=[infer(z,p,sc,0)for sc in cases]
  for sc in cases:
   u=simulate(z,p,sc,2);c=infer(z,p,sc,2)
   for r in p['repeats']:
    lim=max(np.quantile(item['0_'+str(r)+'_score'],.96)for item in cal)
    for k in [1,2]:
     pref=f'{k}_{r}_'
     v,a=metricrow(NS(**{s[len(pref):]:x for s,x in c.items()if s.startswith(pref)}),k,u.i+1,u.d,c['ask'],lim,.025)
     out.append(dict(p=t,sc=sc,r=r,k=k,rate=v['rate'],risk=v['risk'],entered=v['requested']/p['n2'],revised=v['writes']/p['n2']))
  print('pilot',t,[[round(min(x['rate']for x in out if x['p']==t and x['k']==k and x['r']==r),5) for k in [1,2]]for r in p['repeats']],round(time.perf_counter()-st,1))
 tab(K/'ED_方案预试.csv',out)
if __name__=='__main__' and '--pilot'in sys.argv:pilot()
def protocol(test=False,register=False):
 a=J(L/'B20.json');ds=[dict(layoutED(t),key=f'P{t}')for t in (2,3)]
 ds.append(dict(ds[-1],key='X3',origin='scan_3_012',stations1=[8,12,13],load_nodes1=[4,5,7,10,11,14,16,17]))
 ds.append(dict(layoutED(4),key='P4'))
 p=dict(designs=ds,n0=256 if test else 50000,n1=256 if test else 60000,n2=512 if test else 80000,
  pop=2423 if test else 2424,M=1080,repeats=[1,4,8],level=.96,conditions=a['conditions'],protocol=digest(L/'ED.md'),
  source=digest(L/'B20.json'),ranking=digest(ROOT/'核查/ED_站载搜索.csv'))
 f=L/'ED.json'
 if register:
  assert not f.exists()and not test
  dum(f,p)
 if not test:assert J(f)==p
 return p
def run(p,tag):
 path=R/'observed'/tag;path.mkdir(exist_ok=True,parents=True)
 start=time.perf_counter()
 for d in p['designs']:
  z=setED(d)
  for sc in p['conditions']:
   for j in range(3):
    f=path/f"{d['key']}_{sc}_{j}.npz"
    if not f.exists():store(f,**infer(z,p,sc,j))
   print(d['key'],sc,round(time.perf_counter()-start,1),flush=True)
 h=dict(plan=digest(L/('ED.md'if tag!='ED'else'ED.json')),actions=integrity(path))
 seal=K/(tag+'_动作摘要.json')
 if not seal.exists():dum(seal,h)
 assert J(seal)==h
def interval(p,d,r,conditions):
 cut=max(conditions.values())
 return dict(key=d['key'],r=r,threshold=cut,qs=conditions)
def score(p,tag):
 path=R/'observed'/tag;seal=J(K/(tag+'_动作摘要.json'));checkdir(path,seal['actions'])
 assert seal['plan']==digest(L/('ED.md'if tag!='ED'else'ED.json'))
 tail=.05/(2*p['M']);out=[];result=[];paired=[];rules={};cnt={}
 for d in p['designs']:
  key=d['key'];z=setED(d)
  qs={r:{}for r in p['repeats']}
  for sc in p['conditions']:
   cal=vars(npz(path/f'{key}_{sc}_0.npz'))
   for r in qs:qs[r][sc]=float(np.quantile(cal[f'0_{r}_score'],p['level'],method='higher'))
  for r in qs:rules[f'{key}_{r}']=interval(p,d,r,qs[r])
  for sc in p['conditions']:
   t=simulate(z,p,sc,2)
   for part in [1,2]:
    sample=vars(npz(path/f'{key}_{sc}_{part}.npz'))
    for r in p['repeats']:
     cut=rules[f'{key}_{r}']['threshold']
     for k in ([1,2]if part==2 else [0]):
      a=f'{k}_{r}_';form=['healthy','body','connection'][k]
      c=NS(**{h[len(a):]:x for h,x in sample.items()if h.startswith(a)})
      v,action=metricrow(c,k,t.i[:len(c.score)]+1,t.d[:len(c.score)],sample['ask'],cut,tail)
      out.append(dict(key=key,p=d['p'],r=r,extra=r*96,raw=384*d['p']+96*r,sc=sc,form=form,**v,M=p['M']))
      if k:
       for i,j in [(key,1 if r==4 else 4 if r==8 else 0),('P3'if key in('X3','P4')else 'P2' if key=='P3'else'',r)]:
        if not i or not j:continue
        prev=cnt[i,j,sc,k]
        paired.append(dict(ref=i,ref_r=j,trial=key,r=r,form=form,sc=sc,n=len(action),gain=(action&~prev).sum(),loss=(prev&~action).sum()))
       cnt[key,r,sc,k]=action
  for r in p['repeats']:
   a=[row for row in out if row['key']==key and row['r']==r]
   assert len(a)==45
   v=dict(key=key,p=d['p'],r=r,extra=96*r,raw=d['p']*384+r*96,both=int(all(w['meet']and w['risk_pass']for w in a)))
   for h in ('healthy','body','connection'):
    sub=[row for row in a if row['form']==h];b=max(sub,key=lambda w:w['hi'])if h=='healthy'else min(sub,key=lambda w:w['lo'])
    c=max(sub,key=lambda w:w['risk_hi'])
    v[h]=b['hi']if h=='healthy'else b['lo'];v[h+'_sc']=b['sc'];v[h+'_risk']=c['risk_hi'];v[h+'_risk_sc']=c['sc']
   result.append(v)
   print(key,r,*[round(v[j],6)for j in ('healthy','body','connection')],v['both'],flush=True)
 assert len(out)*2==p['M']
 tab(T/(tag+'.csv'),out);tab(T/(tag+'_summary.csv'),result);tab(T/(tag+'_paired.csv'),paired)
 if tag=='ED':
  file=rule_file('ED_rules.json',True);v=dict(plan=seal['plan'],rules=rules)
  if not file.exists():dum(file,v)
  assert J(file)==v
if __name__=='__main__'and '--pilot'not in sys.argv:
 if '--register'in sys.argv:protocol(register=True)
 else:
  test='--test'in sys.argv;p=protocol(test);tag='EDtest'if test else'ED'
  if '--grade'not in sys.argv:run(p,tag)
  score(p,tag)
