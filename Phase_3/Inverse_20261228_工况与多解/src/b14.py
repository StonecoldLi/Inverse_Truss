"""Uniform confidence on a compact log-scale interval. See plans/B14.md."""
from robust_batch import *
from robust_probe import compression
def plan():
 f=L/'B14.json'
 if f.exists():
  p=J(f);assert p['protocol']==digest(L/'B14.md');return p
 d=J(R/'b14_order.json')[8];assert d['stations1']==[11,15] and d['load_nodes1']==[3,14,13,4,10,5,21,17]
 a=[dict(d,key='B14_001',boost=.05,center=44.),dict(d,key='B14_002',boost=0.,center=44.),
    dict(sensor_positions(6),key='B14_003',boost=0.,center=44.)]
 cfg=dict(protocol=digest(L/'B14.md'),M=684,designs=a,intervals=18,conditions=list(scenarios),
          calibrate=['clean','support','drift'],sd=[1.25,1.375],eta=[0.,.1],q={'2':.954,'3':.958},
          cutoff_um=10.,ties=1.e-8,batches={})
 for n in [2,3]:
  batches=[]
  for i in range(19):
   n1=[40000,90000,400000]if n==2 else[30000,50000,180000]
   batches.append(dict(i=i,pop=2230+i,n0=400000 if n==2 else 140000,n1=n1[0 if i<=14 else 1 if i<=17 else 2],
                n2=(110000 if i<=7 else 220000 if i<=12 else 450000)if n==2 else 50000,
                s_um=noise_at(i/18)/2))
  cfg['batches'][str(n)]=batches
 dum(f,cfg);return cfg
def records(n):
 p=plan();f=R/f'observed/B14_{n}';f.mkdir(parents=True,exist_ok=True)
 return p,[x for x in p['designs']if x['p']==n],p['batches'][str(n)],f,K/f'B14_{n}_动作摘要.json'
def freeze(n):
 p,des,seq,folder,seal=records(n)
 q=SixTest(des[0]);t0=time.perf_counter()
 print(n,dev,digest(L/'B14.json'),flush=True)
 if n==2:tab(T/'B14_single.csv',[compression(stage(100),1.375)])
 for sc in p['calibrate']:
  dest=folder/f'cal_{sc}.npz'
  if not dest.exists():
   v=q.evaluate(seq[-1],sc,0,1.);store(dest,score=v['score'],norm=v['norm'])
  print('cal',sc,round(time.perf_counter()-t0,1),flush=True)
 levels={}
 for d in des:
  th=[]
  for sc in p['calibrate']:
   v=npz(folder/f'cal_{sc}.npz')
   score=adjusted(v.score,v.norm,d['boost'],d['center'])
   th.append(float(np.quantile(score,p['q'][str(n)],method='higher')))
  levels[d['key']]=max(th)
 cut=folder/'thresholds.json'
 if cut.exists():assert J(cut)==levels
 else:dum(cut,levels)
 print('threshold',levels,flush=True)
 for x in reversed(seq):
  i=x['i']
  for sc in p['conditions']:
   dest=folder/f'test_{i}_{sc}.npz'
   if dest.exists():continue
   H=q.evaluate(x,sc,1,i/p['intervals']);Y=q.evaluate(x,sc,2,i/p['intervals'])
   # Paired controls share thresholds only over the corresponding calibration sample, never over evaluation cases.
   record={'ids':Y['pre']}
   for d in des:
    k=d['key'];th=levels[k]
    for key,V in [('H',H),('D',Y)]:
     v=adjusted(V['score'],V['norm'],d['boost'],d['center'])
     record[key+k]=v>th
     record[key+k+'_first']=v[:6]
   store(dest,**record)
  print(n,'knot',i,'sec',round(time.perf_counter()-t0,1),flush=True)
 data=dict(plan=digest(L/'B14.json'),actions=integrity(folder))
 if seal.exists():assert data==J(seal)
 else:dum(seal,data)

def grade(n):
 p,des,seq,folder,seal=records(n)
 a=J(seal);checkdir(folder,a['actions']);assert a['plan']==digest(L/'B14.json')
 z=setting(des[0]);levels=J(folder/'thresholds.json')
 h=math.log(seq[-1]['s_um']/seq[0]['s_um'])/p['intervals']
 corr=(2*z.n+1)*h*h/8
 assert 0<corr<1. and z.n==24*n
 details=[];out=[]
 for x in seq:
  i=x['i']
  for sc in p['conditions']:
   v=npz(folder/f'test_{i}_{sc}.npz')
   ii=cases(z,x['n2'],x['pop'],sc,2).i;hit=(v.ids==ii[:,None]+1).any(1)
   for d in des:
    k=d['key'];H=getattr(v,'H'+k);D0=getattr(v,'D'+k)
    assert H.shape==(x['n1'],)and D0.shape==(x['n2'],)
    rates=metric(H.sum(),(hit&D0).sum(),len(H),len(D0),p['M'])
    details.append(dict(key=k,p=n,i=i,scenario=sc,s_um=x['s_um'],threshold=levels[k],**rates))
 assert len(details)*2==p['M']*len(des)/3
 for d in des:
  k=d['key'];q=[u for u in details if u['key']==k]
  a=max(q,key=lambda t:t['ahi']);b=min(q,key=lambda t:t['lo'])
  hi=min(1.,a['ahi']/(1-corr));lo=max(0.,1-(1-b['lo'])/(1-corr))
  out.append(dict(key=k,g=100,p=n,k=d['k'],r=d['r'],P=d['P_kN'],aux=z.k,raw=d['scalar_reads'],threshold=levels[k],overlap=0,
     i_H=a['i'],H_sc=a['scenario'],i_D=b['i'],D_sc=b['scenario'],pointH=a['ahi'],pointD=b['lo'],m=z.n,h=h,corr=corr,
     high=hi,low=lo,all6=int(hi<=.05 and lo>=.80),max_alpha=max(v['alpha']for v in q),min_r3=min(v['R3']for v in q)))
  print('result',k,hi,lo,flush=True)
 tab(T/f'B14_{n}_six.csv',details);tab(T/f'B14_{n}.csv',out)
def combine():
 for suffix in ('','_six'):
  data=sum([rows(T/f'B14_{n}{suffix}.csv')for n in [2,3]],[])
  assert len(data)==(342 if suffix else 3)
  tab(T/f'B14{suffix}.csv',data)
if __name__=='__main__':
 if '--lock'in sys.argv:plan()
 else:
  for n in ([2]if '--two'in sys.argv else [3]if '--three'in sys.argv else [2,3]):
   if '--grade'not in sys.argv:freeze(n)
   grade(n)
  if all((T/f'B14_{n}.csv').exists()for n in (2,3)):combine()
