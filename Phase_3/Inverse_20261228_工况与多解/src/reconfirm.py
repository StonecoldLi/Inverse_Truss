"""B8. Independent verification of the exact historical thresholds and a fresh calibration at larger size."""
from limit_test import *
def lock():
 d1=J(L/'B5.json')['designs'];d2=J(L/'B7.json')['designs']
 work={};q=[]
 def add(d):
  z={k:v for k,v in d.items()if k not in ['key','noise_width','arm']}
  sig=json.dumps(z,sort_keys=True)
  if sig not in work:
   r=dict(key='B8_'+str(len(q)+1).zfill(3),noise_width=3*{25:70,35:34,45:24,100:2}[d['g']],base=[],**z)
   work[sig]=r;q.append(r)
  r=work[sig];parent=d['key'].split('_')[0]
  rec=pick(rows(ROOT/'结果'/(parent+'.csv')),key=d['key'])
  r['base'].append(dict(key=d['key'],threshold=float(rec['threshold'])))
 for g,ps in [(25,[65,66,68,70]),(35,[28,29,30,34]),(45,[21,22,23,24]),(100,[2])]:
  for p in ps:add(pick(d1,g=g,p=p))
 for i in [1,5,9,13,14,18]:add(pick(d2,key=f'B7_{i:03}'))
 assert len(q)==15 and sum(map(lambda d:len(d['base']),q))==19 and all(not x['eta']for x in q)
 cfg=dict(pop=145,n0=120000,n1=100000,n2=240000,M=408,qt=.96,main='track',ties=1.e-8,designs=q,protocol=digest(L/'B8.md'))
 f=L/'B8.json'
 if not f.exists():dum(f,cfg)
 else:assert J(f)==cfg
 print('locked',len(q),digest(f))
def verify():
 f=L/'B8.json';path=R/'observed/B8';info=J(K/'B8_动作摘要.json')
 checkdir(path,info['actions']);assert digest(f)==info['plan'];p=J(f)
 data=[];detail=[]
 for d in p['designs']:
  o=npz(path/(d['key']+'.npz'));z=setting(d)
  i=cases(z,p['n2'],p['pop'],'clean',2).i
  for item in d['base']+[dict(key=d['key'],threshold=float(o.threshold))]:
   th=item['threshold']
   h=[]
   for sc in scenarios:
    assert np.array_equal(i,cases(z,p['n2'],p['pop'],sc,2).i)
    where=(getattr(o,sc+'_pre')==(i+1)[:,None]).any(1)
    nfa=(getattr(o,sc+'_H')>th).sum()
    hit=((getattr(o,sc+'_score')>th)&where).sum()
    a=metric(nfa,hit,p['n1'],p['n2'],p['M'])
    h.append(a)
    detail.append(dict(layout=d['key'],frozen_key=item['key'],scenario=sc,threshold=th,**a))
   e=pick(rows(ROOT/'结果'/(item['key'].split('_')[0]+'.csv')),key=item['key']) if not item['key'].startswith('B8')else None
   data.append(dict(layout=d['key'],g=d['g'],p=d['p'],r=d['r'],frozen_key=item['key'],threshold=th,is_fresh=int(e is None),
     previous_pass=e['all6']if e else'',previous_lower=e['low']if e else'',alpha_max=max(a['alpha']for a in h),r3_min=min(a['R3']for a in h),
     high=max(a['ahi']for a in h),low=min(a['lo']for a in h),all6=int(all(a['joint']for a in h))))
 assert len(data)==34;assert len(detail)*2==p['M']
 tab(T/'B8_frozen.csv',data);tab(T/'B8_frozen_six.csv',detail)
 print('historical/fresh',len(data),sum(t['all6']for t in data))
if __name__=='__main__':
 if not (L/'B8.json').exists():lock()
 if 'lock'not in sys.argv:
  run('B8');verify()
