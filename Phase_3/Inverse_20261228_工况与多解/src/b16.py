"""Reconfirm an original prefix order for the simultaneous force, stress, and displacement caps."""
from nested import *
from conditions import verify
def plan():
 q=L/'B16.json'
 if q.is_file():
  a=J(q);assert digest(L/'B16.md')==a['protocol'];return a
 cases=rows(T/'B15.csv')
 specs=[]
 for g,counts,cap0 in [(45,[11,12,13,14,15,16,18,20],8.),(45,[12,14,16,18,20],7.5),(25,[24,25,26,28],8.),(35,[10,11,12],8.),(100,[3,4,5,6],8.)]:
  b=frozen(g,'plus');m,s,l,P,axes,sd,r=parse(b)
  h=Design(m,P,sd,axes,r)
  if len(s)<max(counts):s=greedy(h.A*h.B[l].sum(0),h.w,max(counts),seed=s)
  vals=[w for w in (cases if cap0==8. else rows(T/'B15_reserve.csv'))if int(w['g'])==g]
  assert [int(v['load1'])for v in vals]==b['load_nodes1']
  adj=[float(v['adjusted_kN'])for v in vals]
  assert max(adj)*1.005<=P and all(float(v['final_mm'])<=cap0 and float(v['final_MPa'])<=80 for v in vals)
  for count in counts:
   d=h.asdict(s[:count],l)
   assert d['stations1'][:b['p']]==b['stations1'][:count]
   d.update(key=f'B16_{len(specs)+1:03}',adjusted=True,down_kN=adj,noise_width=len(s)*3,cap_mm=cap0)
   specs.append(d)
 a=dict(pop=2270,n0=50000,n1=40000,n2=60000,M=288,qt=.96,main='track',ties=1.e-8,designs=specs,protocol=digest(L/'B16.md'))
 assert a['M']==len(specs)*12
 dum(q,a);return a
def supplement():
 f=L/'B17.json'
 if f.is_file():
  a=J(f);assert a['protocol']==digest(L/'B17.md');return a
 items=[]
 base=pick(plan()['designs'],key='B16_010')
 for n in [12,13,14]:
  d=dict(base,p=n,scalar_reads=96*n,key=f'B17_{n}',stations1=base['stations1'][:n])
  items.append(d)
 assert items[0]['stations1']==pick(plan()['designs'],key='B16_009')['stations1']
 a=dict(pop=2271,n0=120000,n1=100000,n2=200000,M=36,qt=.96,main='track',ties=1.e-8,designs=items,protocol=digest(L/'B17.md'))
 dum(f,a);return a
def run(tag):
 cfg=L/(tag+'.json');a=plan() if tag=='B16' else supplement();folder=R/'observed'/tag;folder.mkdir(parents=True,exist_ok=True)
 print(digest(cfg),dev,flush=True)
 tested=[]
 for d in a['designs']:
  target=folder/(d['key']+'.npz')
  z=setting(d);z.noise_width=d['noise_width']
  if d['p']in (11,14,24,10,3):
   tested.append(verify(z,24))
  if target.exists():continue
  t=time.perf_counter();method=Reduced(z);data=dict(err=check(z,method))
  for sc in ('clean','all','drift'):data[sc+'_cal']=evaluate(z,method,a,sc,0)['score']
  data['threshold']=max(cut96(data[sc+'_cal'])for sc in ('clean','all','drift'))
  for sc in scenarios:
   data[sc+'_H']=evaluate(z,method,a,sc,1)['score']
   for k,v in evaluate(z,method,a,sc,2).items():data[sc+'_'+k]=v
  store(target,**data);del data,z,method;torch.cuda.empty_cache()
  print(d['key'],d['p'],round(time.perf_counter()-t,2),flush=True)
 tab(K/(tag+'_载位复算.csv'),tested)
 rec=K/(tag+'_动作摘要.json');info=dict(plan=digest(cfg),actions=integrity(folder))
 if rec.exists():assert J(rec)==info
 else:dum(rec,info)
 grade(tag)
if __name__=='__main__':
 if '--lock'in sys.argv:print(len(plan()['designs']))
 else:run('B17'if '--supplement'in sys.argv else'B16')
