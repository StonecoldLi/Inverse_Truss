"""G100, three specific reaction-compatible loads. No true conditions in inference."""
from nested import *
from contact_trial import build
def sources():
 return {k:digest(ROOT/f'src/{k}.py')for k in ('contact_multi','contact_trial','contact_search','core','design','condition_score','conditions','score','nested')}
def pre():
 return {s:digest(ROOT/s)for s in ('核查/B35_桁架搜索.csv','结果/B33_nodes.csv','plans/B34_search.md')}
def lock():
 path=L/'B35.json';assert not path.exists()
 seq=[]
 for u in rows(K/'B35_桁架搜索.csv'):
  if int(u['p']) not in [4,5,6,7,8,9,14]:continue
  d=build(u,f'B35_{len(seq)+1:03}');assert d['load_nodes1']==[9,12,15] and d['r']==21 and d['contact']['active']==4
  d.update(rule='all',force_sd=.05,temp_sd=.05,support_sd=2.,budget=10)
  seq.append(d)
 co=list(scenarios)+[f'{j}_{i}'for i in [2,3,4] for j in ('support','all','drift')]
 assert len(co)==15 and len(seq)==7
 obj=dict(protocol=digest(L/'B35.md'),sources=sources(),parents=pre(),cal=3025,pop=3026,M=210,threshold=.9555,
   n0=120000,n1=120000,n2=180000,conditions=co,designs=seq)
 dum(path,obj);print(digest(path))
def locked():
 cfg=J(L/'B35.json')
 assert cfg['protocol']==digest(L/'B35.md') and cfg['sources']==sources() and cfg['parents']==pre()
 return cfg
def generate(z,n,pop,scene,phase):
 name,_,k=scene.partition('_');a=cases(z,n,pop,name,phase);assert z.q==3 and z.nz==4
 if k:
  gen=rng(935,pop,100,phase)
  shifts=a.phi[:,z.q+2:-1];cur=np.argmax(abs(shifts),axis=1)
  idx=np.arange(n);rnd=gen.random((n,4));rnd[idx,cur]=2.
  f=np.argsort(rnd,axis=1)[:,:int(k)-1]
  v=gen.uniform(20.,100.,(n,4))*gen.choice([-1.,1.],(n,4))
  shifts[idx[:,None],f]=v[:,:int(k)-1]
  assert (np.count_nonzero(shifts,axis=1)==int(k)).all()
 return a
def run():
 p=locked();folder=R/'observed/B35';folder.mkdir(exist_ok=True,parents=True)
 t=time.perf_counter();print('B35',dev,flush=True)
 for d in p['designs']:
  z=setting(d);z.noise_width=d['noise_width'];key=d['key'];f=Reduced(z)
  def calc(sc,h):
   n=p['n'+str(h)];pop=p['pop']if h else p['cal']
   gen=generate(z,n,pop,sc,h)
   return cat([f.solve(y,b)for y,b in obs(z,gen,pop,h,4096)])
  vals=[]
  for sc in p['conditions']:
   name=folder/(key+'_cal_'+sc+'.npz')
   if not name.exists():store(name,score=calc(sc,0)['score'])
   x=npz(name);assert len(x.score)==p['n0']
   vals.append(np.quantile(x.score,p['threshold'],method='higher'))
  cut=max(vals);print(key,'cal',round(time.perf_counter()-t,2),flush=True)
  for sc in p['conditions']:
   name=folder/(key+'_test_'+sc+'.npz')
   if name.exists():continue
   a=calc(sc,1);b=calc(sc,2)
   store(name,threshold=cut,H=a['score']>cut,D=b['score']>cut,ids=b['pre'],Hfirst=a['score'][:32],Dfirst=b['score'][:32])
   print(key,sc,round(time.perf_counter()-t,2),flush=True)
 path=K/'B35_动作摘要.json';s=dict(plan=digest(L/'B35.json'),actions=integrity(folder))
 if path.exists():assert J(path)==s
 else:dum(path,s)
def grade():
 p=locked();folder=R/'observed/B35';a=J(K/'B35_动作摘要.json')
 assert digest(L/'B35.json')==a['plan']
 checkdir(folder,a['actions']);detail=[];summary=[]
 for d in p['designs']:
  z=setting(d);key=d['key'];score=[]
  cut=max(np.quantile(npz(folder/(key+'_cal_'+sc+'.npz')).score,p['threshold'],method='higher') for sc in p['conditions'])
  for sc in p['conditions']:
   x=npz(folder/(key+'_test_'+sc+'.npz'))
   assert cut==x.threshold and len(x.H)==p['n1']and len(x.D)==p['n2']
   true=generate(z,len(x.D),p['pop'],sc,2)
   right=x.D&np.any(x.ids==true.i[:,None]+1,1)
   row=dict(key=key,p=d['p'],scenario=sc,threshold=cut,alarm_miss=int((x.D&~right).sum()),no_alarm=int((~x.D).sum()),
     **metric(int(x.H.sum()),int(right.sum()),len(x.H),len(x.D),p['M']))
   assert row['alarm_miss']+row['no_alarm']+row['hits']==len(x.D)
   score.append(row)
  a=max(score,key=lambda i:i['ahi']);b=min(score,key=lambda i:i['lo'])
  s=dict(key=key,g=100,p=d['p'],k=z.q,r=21,aux=z.k,raw=d['scalar_reads'],threshold=cut,high=a['ahi'],low=b['lo'],
   all15=int(all(x['joint']for x in score)),worst_H=a['scenario'],worst_D=b['scenario'])
  print(key,s['high'],s['low'],s['all15'],flush=True)
  summary.append(s);detail+=score
 assert len(detail)*2==p['M']
 tab(T/'B35.csv',summary);tab(T/'B35_rates.csv',detail)
if __name__=='__main__':
 if '--register'in sys.argv:lock()
 else:
  if '--grade'not in sys.argv:run()
  grade()
