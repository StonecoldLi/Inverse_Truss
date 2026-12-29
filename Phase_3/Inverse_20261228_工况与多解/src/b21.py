"""One prospectively calibrated rule under 15 loading/support scenarios over a common noise interval."""
from record_range import *
from nested import dev,torch
def protocol():
 src=L/'B20.json';note=L/'B21.md';path=L/'B21.json'
 if path.is_file():
  p=J(path)
  assert p['parent']==digest(src) and p['protocol']==digest(note)and p['block']==100000
  return p
 raise FileNotFoundError('Expected an existing pre-specified B21.json.')
def register():
 src=L/'B20.json';note=L/'B21.md';path=L/'B21.json'
 assert not path.exists()
 a=J(src);d=dict(a['designs'][0],key='B21_001',origin='B20_001',boost=.05,center=44.)
 t=[0,.10,.20,.30,.40,.49,.56,.62,.67,.72,.76,.80,.84,.88,.92,.96,1.]
 # The seed identifier with the final two decimal positions reserved for shard index.
 nH=[1]*13+[2,2,3,11];nD=[3,3,3,4,6,8,11,14,17,19]+[20]*7
 assert len(t)==17==len(nH)==len(nD)
 seq=[dict(i=i,t=u,s_um=.625*math.exp(u*math.log(d['sigma']/1.25)),n1=h*100000,n2=b*100000,pop=2321+i) for i,(u,h,b) in enumerate(zip(t,nH,nD))]
 p=dict(protocol=digest(note),parent=digest(src),designs=[d],conditions=a['conditions'],M=510,qt=.952,ties=1e-8,block=100000,cal=dict(n0=800000,pop=2320),batches=seq,
        block_seed_rule='100*pop+block_index (0-based)')
 dum(path,p)
def blocks(x,no):
 n=x['n'+str(no)];assert n%100000==0
 for j in range(n//100000):
  yield dict(pop=x['pop']*100+j,n0=100000,n1=100000,n2=100000)
def evaluate(f,d,x,sc,no,s,cut=None):
 scores=[];ids=[]
 for sub in blocks(x,no):
  v=data(f,sub,sc,no,s)
  score=adjusted(v['score'],v['norm'],d['boost'],d['center'])
  assert len(score)==100000 and np.isfinite(score).all()
  scores.append(score if no==0 else score>cut)
  if no==2:ids.append(v['pre'].astype(np.uint8))
 return np.concatenate(scores),np.vstack(ids) if ids else None
def run():
 p=protocol();d=p['designs'][0];v=FullSupport(d)
 folder=R/'observed/B21';folder.mkdir(exist_ok=True,parents=True);t=time.perf_counter()
 print('B21',dev,digest(L/'B21.json'),flush=True)
 base=p['batches'][-1]['s_um'];assert abs(base-v.z.delta*1e6)<1.e-13 and v.z.n==48 and v.z.k==15
 q=[]
 for j,sc in enumerate(p['conditions']):
  file=folder/f'cal_{sc}.npz'
  if not file.exists():store(file,a=evaluate(v,d,p['cal'],sc,0,base)[0])
  z=npz(file);assert len(z.a)==p['cal']['n0']
  q.append(float(np.quantile(z.a,p['qt'],method='higher')))
  if (j+1)%5==0:print('cal',j+1,round(time.perf_counter()-t,2),flush=True)
 cut=max(q)
 for x in p['batches'][::-1]:
  i=x['i'];s=x['s_um']
  for j,sc in enumerate(p['conditions']):
   file=folder/f'test_{i}_{sc}.npz'
   if file.exists():continue
   H=evaluate(v,d,x,sc,1,s,cut)[0];A,I=evaluate(v,d,x,sc,2,s,cut)
   store(file,H=H,A=A,ids=I,threshold=cut)
   if (j+1)%5==0:print('node',i,sc,'shards',(x['n1']+x['n2'])//p['block'],round(time.perf_counter()-t,2),flush=True)
  torch.cuda.empty_cache()
 save=dict(plan=digest(L/'B21.json'),actions=integrity(folder))
 info=K/'B21_动作摘要.json'
 if not info.exists():dum(info,save)
 else:assert J(info)==save
def grade():
 p=protocol();d=p['designs'][0];v=setup20(d);folder=R/'observed/B21';seal=J(K/'B21_动作摘要.json')
 assert seal['plan']==digest(L/'B21.json');checkdir(folder,seal['actions'])
 q=[np.quantile(npz(folder/f'cal_{sc}.npz').a,p['qt'],method='higher') for sc in p['conditions']]
 cut=float(max(q));details=[];segments=[]
 for x in p['batches']:
  i=x['i']
  # Labels are sampled by cases() before drawing any additional support motions.
  truth=np.concatenate([simulate(v,sub,'clean',2).i for sub in blocks(x,2)])+1
  for sc in p['conditions']:
   a=npz(folder/f'test_{i}_{sc}.npz')
   assert a.threshold==cut and a.ids.shape==(x['n2'],3) and len(a.H)==x['n1']and len(a.A)==x['n2']
   good=(a.ids==truth[:,None]).any(1)&a.A
   details.append(dict(key=d['key'],i=i,scenario=sc,s_um=x['s_um'],threshold=cut,**metric(a.H.sum(),good.sum(),len(a.H),len(good),p['M'])))
 for u,w in zip(p['batches'],p['batches'][1:]):
  h=math.log(w['s_um']/u['s_um']);c=97*h*h/8
  assert c>0. and c<.1
  for sc in p['conditions']:
   pair=[r for r in details if r['i'] in (u['i'],w['i'])and r['scenario']==sc];assert len(pair)==2
   a=max(r['ahi'] for r in pair);b=min(r['lo'] for r in pair)
   segments.append(dict(key=d['key'],scenario=sc,i0=u['i'],i1=w['i'],s0=u['s_um'],s1=w['s_um'],h=h,corr=c,pointH=a,pointD=b,high=min(1.,a/(1-c)),low=max(0.,1-(1-b)/(1-c))))
 assert len(details)*2==p['M'] and len(segments)==240
 tab(T/'B21_details.csv',details);tab(T/'B21_segments.csv',segments)
 a=max(segments,key=lambda r:r['high']);b=min(segments,key=lambda r:r['low']);hi=a['high'];lo=b['low']
 row=dict(key=d['key'],p=d['p'],raw=d['scalar_reads'],aux=15,threshold=cut,force_sd=.05,temp_sd=.05,support_sd=2.,budget=15,high=hi,low=lo,
  all15=int(hi<=.05 and lo>=.80),tested=sum(max(x['high']for x in segments if x['scenario']==sc)<=.05 and min(x['low']for x in segments if x['scenario']==sc)>=.80 for sc in p['conditions']),
  H_sc=a['scenario'],H_i0=a['i0'],D_sc=b['scenario'],D_i0=b['i0'],pointH=max(x['ahi']for x in details),pointD=min(x['lo']for x in details))
 tab(T/'B21.csv',[row]);print(row)
if __name__=='__main__':
 if '--register' in sys.argv:register()
 else:
  if '--grade'not in sys.argv:run()
  grade()
