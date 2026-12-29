"""B12 prospective two-site truss comparisons. Separate pilot and test streams."""
from b9trial import pilot
from core import *
from limit_test import run
import copy
def shortlist():
 pool=J(R/'two_stations.json');times=time.perf_counter()
 rec=[]
 for j,d in enumerate(pool):
  a=pilot(d,2400,2180)
  rec.append(dict(id=j,s=' '.join(map(str,d['stations1'])),l=' '.join(map(str,d['load_nodes1'])),first=a))
  if j%25==0:print('round1',j,len(pool),a,round(time.perf_counter()-times,1),flush=True)
 chosen=sorted(rec,key=lambda x:-x['first'])[:16]
 for line in chosen:
  line['second']=pilot(pool[line['id']],14000,2181)
  print('round2',line['id'],line['s'],line['second'],flush=True)
 keep=sorted(chosen,key=lambda x:-x['second'])[:4];tab(K/'B12_试算.csv',rec)
 data=[dict(key=f'B12_{j+1:03}',**pool[rec['id']])for j,rec in enumerate(keep)]
 for p in (2,3):
  d=copy.deepcopy(pick(J(L/'B6.json')['designs'],g=100,p=p));d['key']=f'B12_{p+3:03}'
  data.append(d)
 for d in data:
  assert d['eta']==.1 and d['p'] in (2,3) and d['r']==8 and len(d['stations1'])==d['p']
  assert d['scalar_reads']==384*d['p'] and not set(d['stations1'])&set(d['load_nodes1'])
 cfg=dict(pop=2182,n0=120000,n1=100000,n2=180000,M=80,qt=.96,main='track',ties=1.e-8,designs=data,protocol=digest(L/'B12.md'))
 file=L/'B12.json'
 if not file.exists():dum(file,cfg)
 else:assert J(file)==cfg
 print('locked',digest(file),flush=True)
if __name__=='__main__':
 if not (L/'B12.json').exists()or '--pilot'in sys.argv:shortlist()
 if '--only'not in sys.argv:
  assert J(L/'B12.json')['protocol']==digest(L/'B12.md')
  run('B12')
