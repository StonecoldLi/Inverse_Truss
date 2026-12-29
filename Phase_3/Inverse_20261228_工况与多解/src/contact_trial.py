"""B34. Auxiliary data and structural motion for two compression-only examples.
Use the B26 scorer and the identical data split, with new seed domains.
"""
from grid_long import *
def fingerprints():
 return {**sources(),**{k:digest(ROOT/'src'/(k+'.py')) for k in ('contact_trial','contact_search','ranges','b15')}}
def prereq():
 return {s:digest(ROOT/s)for s in ('核查/B34_平板搜索.csv','核查/B34_桁架搜索.csv','结果/B33_nodes.csv','plans/B34_search.md')}
def build(u,key):
 g=int(u['g']);k=int(u['k']);r=int(u['r']);eta=float(u['eta']);sd=float(u['sd']);m=stage(g)
 s,l=[np.searchsorted(m.nodes,np.fromstring(u[j],dtype=int,sep=' ')-1)for j in ('stations','loads')]
 a=Design(m,9.95,sd*math.sqrt(1+(r-1)*eta),'XYZ',r,k)
 d=dict(key=key,eta=eta,frame_sd=sd,rule='gate',noise_width=3*len(s),**a.asdict(s,l),
        contact=dict(min_Rz_kN=float(u['min_Rz_kN']),max_Rz_kN=float(u['max_Rz_kN']),span_mm=float(u['span_mm']),
          active=int(u['active']),peak_mm=float(u['peak_mm']),stress_MPa=float(u['stress_MPa'])))
 assert min(d['down_kN'])==max(d['down_kN'])==9.95 and d['p']==int(u['p'])
 assert float(u['min_Rz_kN'])>=-1.e-9 and float(u['span_mm'])<=8 and float(u['stress_MPa'])<=80
 assert len(set(d['load_nodes1']+d['stations1']))==k+d['p']
 assert all(' '.join(map(str,v))==u[k0]for k0,v in [('stations',d['stations1']),('loads',d['load_nodes1'])])
 return d
def register():
 cfg=L/'B34.json';assert not cfg.exists()
 u=[a for a in rows(K/'B34_桁架搜索.csv') if int(a['p']) in (2,3,4,5)]
 u+=rows(K/'B34_平板搜索.csv')
 items=[build(a,'B34_'+str(i+1).zfill(3))for i,a in enumerate(u)]
 assert len(items)==13 and all(d['k']*d['r']==64 and d['contact']['active']==1 for d in items)
 p=dict(protocol=digest(L/'B34.md'),sources=fingerprints(),selection=prereq(),threshold=.9555,M=24*len(items),conditions=list(scenarios),
    designs=items,n0=120000,n1=120000,n2=200000,cal=3015,pop=3016)
 dum(cfg,p);print(len(items),digest(cfg),flush=True)
def locked():
 p=J(L/'B34.json');assert p['protocol']==digest(L/'B34.md') and p['sources']==fingerprints()
 assert p['selection']==prereq()
 return p
def infer():
 p=locked();folder=R/'observed/B34';folder.mkdir(exist_ok=True,parents=True);st=time.perf_counter()
 print('B34',dev,digest(L/'B34.json'),flush=True)
 for d in p['designs']:
  key=d['key'];z=setting(d);z.noise_width=d['noise_width'];f=LongScore(z)
  qs=[]
  for sc in p['conditions']:
   dest=folder/(key+'_cal_'+sc+'.npz')
   if not dest.exists():store(dest,score=evaluate0(z,f,p,sc,0)['score'])
   h=npz(dest);assert len(h.score)==p['n0']
   qs.append(float(np.quantile(h.score,p['threshold'],method='higher')))
  cut=max(qs)
  print(key,'threshold',round(time.perf_counter()-st,2),flush=True)
  for sc in p['conditions']:
   dest=folder/(key+'_test_'+sc+'.npz')
   if dest.exists():continue
   a=evaluate0(z,f,p,sc,1);b=evaluate0(z,f,p,sc,2)
   store(dest,threshold=cut,H=a['score']>cut,D=b['score']>cut,FH=a['flags'],FD=b['flags'],ids=b['ids'])
   print(key,sc,round(time.perf_counter()-st,2),flush=True)
  del f,z;torch.cuda.empty_cache()
 actions=K/'B34_动作摘要.json';record=dict(plan=digest(L/'B34.json'),actions=integrity(folder))
 if actions.exists():assert J(actions)==record
 else:dum(actions,record)
def grade0():
 p=locked();folder=R/'observed/B34';info=J(K/'B34_动作摘要.json')
 assert digest(L/'B34.json')==info['plan'];checkdir(folder,info['actions'])
 details=[];out=[];m=p['M']
 for d in p['designs']:
  key=d['key'];z=setting(d);block=[]
  cut=max(float(np.quantile(npz(folder/(key+'_cal_'+sc+'.npz')).score,p['threshold'],method='higher'))for sc in p['conditions'])
  for sc in p['conditions']:
   obj=npz(folder/(key+'_test_'+sc+'.npz'));assert cut==obj.threshold and len(obj.H)==p['n1']and len(obj.D)==p['n2']
   h=cases(z,p['n1'],p['pop'],sc,1);ha=correct(z,h,obj.FH);del h
   b=cases(z,p['n2'],p['pop'],sc,2);da=correct(z,b,obj.FD);hit=obj.D&(obj.ids==b.i[:,None]+1).any(1);del b
   events=[('false',obj.H),('hit',hit),('joint_H',ha&~obj.H),('joint_D',da&hit)]
   for name,a in events:
    k=int(a.sum());n=len(a);lo,hi=cp(k,n,.05/(2*m))
    block.append(dict(key=key,g=d['g'],p=d['p'],method=d['rule'],scenario=sc,measure=name,threshold=cut,
       n=n,count=k,rate=k/n,lo=lo,hi=hi,M=m,conditions_correct=int((ha if name in ('false','joint_H') else da).sum()),
       passed=int(hi<=.05 if name=='false' else lo>=(.95 if name=='joint_H'else .80))))
  details.extend(block)
  def rec(metric):
   z0=[r for r in block if r['measure']==metric]
   return max(z0,key=lambda t:t['hi'])if metric=='false'else min(z0,key=lambda t:t['lo'])
  a,b,c,h=[rec(t)for t in ('false','hit','joint_H','joint_D')]
  row=dict(key=key,g=d['g'],p=d['p'],rule=d['rule'],k=d['k'],r=d['r'],eta=d['eta'],raw=d['scalar_reads'],aux=z.k,threshold=cut,
    high=a['hi'],low=b['lo'],healthy_joint=c['lo'],damage_joint=h['lo'],worst_H=a['scenario'],worst_D=b['scenario'],worst_H_joint=c['scenario'],worst_D_joint=h['scenario'],
    all6=int(a['passed']and b['passed']),joint6=int(all(v['passed']for v in block)))
  print(key,row['high'],row['low'],row['healthy_joint'],row['damage_joint'],row['joint6'],flush=True);out.append(row)
 assert len(details)==m
 tab(T/'B34.csv',out);tab(T/'B34_rates.csv',details)
if __name__=='__main__':
 if '--register'in sys.argv:register()
 else:
  if '--grade'not in sys.argv:infer()
  grade0()
