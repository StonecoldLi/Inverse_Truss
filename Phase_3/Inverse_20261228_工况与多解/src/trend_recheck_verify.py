"""Separate the preselected near-boundary cases from the fresh simulation.
Check every block sum, all selected stations, the family correction and independent 10D systems."""
from core import *
from trend_check import ref,dense
from trend_limit import samples,model0,setup,evaluate_set
from trend_recheck import deps
from collections import defaultdict
def verify40():
 plan=J(L/'B40.json');assert plan['inputs']==deps()
 rows0=rows(ROOT/'核查/受压桁架_趋势上界.csv');selected=[v for v in rows0 if float(v['upper'])>=.798]
 assert len(rows0)==9009 and len(selected)==46
 original={(v['sequence'],v['index0']):v for v in rows0 if v['p']=='5'};assert len(original)==6006
 stats=rows(T/'受压桁架_五站加密复核.csv');assert len(stats)==46 and len(set((v['sequence'],v['index0'])for v in stats))==46
 groups=defaultdict(list)
 for v in rows(K/'受压桁架_五站加密分块.csv'):groups[v['sequence'],v['index0']].append(v)
 assert len(groups)==46
 delta=.005/(46*9);rates=np.array([.60,.30,.15,.075,.030,.012,.004,.0015,.0005],dtype=np.longdouble)
 check=[];systems=[];start=time.perf_counter()
 for seq in ['1','2','3']:
  run=[v for v in stats if v['sequence']==seq];state=[v for v in selected if v['sequence']==seq]
  assert len(state)==len(run)
  order=[int(q)for q in run[0]['loads'].split()];z=model0(order);ix=int(seq)-1
  chosen={0,len(run)-1,run.index(max(run,key=lambda v:float(v['old']))),run.index(max(run,key=lambda v:float(v['new'])))}
  for j,(old,v)in enumerate(zip(state,run)):
   key=seq,v['index0'];g=groups[key]
   assert v['loads']==old['loads']and v['stations']==old['stations']and v['index0']==old['index0']
   assert v['old']==old['upper']and float(v['upper'])==min(float(v['old']),float(v['new']))
   assert int(v['fresh_excluded'])==int(float(v['new'])<.7999999)
   assert [int(a['block'])for a in g]==list(range(256))and int(v['bins'])==8
   assert all(int(a['n'])==8192 and float(a['maximum'])>=float(a['mean'])>=0. for a in g)
   n=sum(int(a['n'])for a in g);assert n==int(v['n'])==2097152
   s=np.array([math.fsum(float(w['log'+str(t)]) for w in g)for t in range(1,10)],dtype=np.longdouble)
   m=math.fsum(float(w['mean'])for w in g)/len(g)
   a=.23*(np.exp((s+np.log(np.longdouble(delta)))/n)-1+rates)/rates
   up=float(np.longdouble('1.0300001')-max(a));err=abs(float(v['new'])-up)
   assert abs(m-float(v['mean']))<1.e-11 and err<1.e-11 and abs(float(v['delta'])-delta)<1.e-16
   assert abs(float(v['best_t'])-float(rates[int(a.argmax())]))<1.e-10
   check.append(dict(sequence=seq,index0=v['index0'],n=n,bins=8,blocks=len(g),mean=m,upper=up,error_upper=err))
   if j in chosen:
    s0=list(map(int,v['stations'].split()));d=ref(s0,order);args=setup(z,[s0],-1)
    for b in [2,255]:
     data=samples(5,ix,3230,b,8192)
     warm=evaluate_set(args,data,8)[0];x=warm[0]+np.minimum(.60,warm[1])
     assert abs(float(g[b]['mean'])-x.mean())<1.e-8
     idx=slice(7511,7607);cur=tuple(t[idx]for t in data)
     W,det=dense(d,*cur,8)
     W.sort(axis=1);u=W[:,:72].sum(1)+np.minimum(.6,W[:,72:].sum(1))
     rel=float(np.max(abs(x[idx]-u)/np.maximum(1.,u)))
     assert det>.4 and rel<1.e-7
     systems.append(dict(sequence=seq,index0=v['index0'],block=b,n=len(u),terms=len(u)*8*75,det=det,stat_rel=rel))
  summary=pick(rows(T/'受压桁架_五站复核汇总.csv'),sequence=seq)
  group=[v for v in original.values()if v['sequence']==seq]
  assert len(group)==2002 and int(summary['refined'])==len(state)
  retained=max(float(v['upper'])for v in group if float(v['upper'])<.798)
  assert retained==float(summary['retained'])and max(float(y['upper'])for y in group)==float(summary['original'])
  assert max(float(r['new'])for r in run)==float(summary['fresh'])
  merged=max(retained,max(float(r['upper'])for r in run))
  assert merged==float(summary['upper'])
  print('sequence',seq,len(run),'max',merged,'seconds',round(time.perf_counter()-start,2),flush=True)
 tab(K/'受压桁架_加密概率复核.csv',check);tab(K/'受压桁架_加密十维复核.csv',systems)
 print('block checks',len(check)*256,'terms',sum(t['terms']for t in systems),'max',max(t['stat_rel']for t in systems),flush=True)
if __name__=='__main__':verify40()
