"""B39. Prespecified recalibration for the joint health criterion.
All screening rules use measured records only.  Independent calibration and test populations.
"""
from contact_multi import generate
from grid_long_score import *
from scipy.stats import chi2

def hashes():
 return {s:digest(ROOT/s)for s in ['plans/B39.md','plans/B34.json','plans/B35.json',*['src/'+s+'.py'for s in ('contact_joint','contact_multi','core','conditions','design','nested','grid_long_score','grid_gate','score','condition_score')]]}
def register():
 p=L/'B39.json';assert not p.exists()
 A=J(L/'B34.json');B=J(L/'B35.json')
 designs=[]
 for j,(a,no,n0,n1,n2,f,alpha)in enumerate([(A,'B34_003',1500000,1500000,2000000,.9518,.0001),(B,'B35_003',400000,500000,800000,.953,.0016)]):
  v=pick(a['designs'],key=no)
  d=dict(v,key='B39_'+str(1+j).zfill(3),source=no,n0=n0,n1=n1,n2=n2,conditions=a['conditions'],force_alpha=alpha,
         target=f,rank=math.ceil(f*n0),cal=3201+2*j,pop=3202+2*j,maxmoving=1+3*j)
  assert d['contact']['active']==d['maxmoving']and d['rule']==('gate'if not j else 'all')
  assert (d['rank'],n0)==[(1427700,1500000),(381200,400000)][j]
  designs.append(d)
 dum(p,dict(source=hashes(),designs=designs,M=84,alpha=.035,block=4096))
 print(digest(p),flush=True)

def locked():
 p=J(L/'B39.json');assert p['source']==hashes()
 return p
def screen(z,b):
 q=z.q;assert q==3
 f=((b[:,:q]/.05)**2).sum(1)>chi2.isf(z.d['force_alpha'],q)
 t=((b[:,[q,q+1,-1]]/.05)**2).sum(1)>4.2**2
 supports=(abs(b[:,q+2:-1])>10.)@np.array([1,2,4,8])
 return np.column_stack([f,t,supports]).astype(np.uint8)
def response(z,solver,y,b):
 r=solver.solve(y,b)
 if z.q==4:
  v=r['flags'].copy();v[:,2]=np.array([0,1,2,4,8])[v[:,2]]
  return dict(score=r['score'],ids=r['ids'],flags=v)
 return dict(score=r['score'],ids=r['pre'],flags=screen(z,b))
def sample(z,sc,h):
 d=z.d
 return generate(z,d['n'+str(h)],d['pop']if h else d['cal'],sc,h)if z.q==3 else cases(z,d['n'+str(h)],d['pop']if h else d['cal'],sc,h)
def actual(z,t):
 q=z.q;v=t.phi
 return np.column_stack([(v[:,:q]!=0).any(1),(v[:,[q,q+1,-1]]!=0).any(1),(v[:,q+2:-1]!=0)@np.array([1,2,4,8])]).astype(np.uint8)
def prepare(d):
 z=setting(d);z.noise_width=d['noise_width'];return z
def cutvalue(d,score,ok):
 right=score[ok];r=d['rank']
 if len(right)<r:raise ValueError('Calibration infeasible, insufficient correct conditions')
 return float(np.partition(right,r-1)[r-1])
def run():
 cfg=locked();start=time.perf_counter();folder=R/'observed/B39'
 folder.mkdir(exist_ok=True,parents=True);print('B39',dev,flush=True)
 for d in cfg['designs']:
  key=d['key'];z=prepare(d)
  assert z.q in (3,4)and z.nz==4 and z.k==z.q+7
  s=LongScore(z)if z.q==4 else Reduced(z)
  def outcomes(sc,h):
   t=sample(z,sc,h);pop=d['pop']if h else d['cal'];f=cat([response(z,s,y,b)for y,b in obs(z,t,pop,h,cfg['block'])])
   if h==0:return dict(score=f['score'],ok=(actual(z,t)==f['flags']).all(1))
   return f
  vals=[]
  for sc in d['conditions']:
   path=folder/(key+'_cal_'+sc+'.npz')
   if not path.exists():store(path,**outcomes(sc,0))
   v=npz(path);vals.append(cutvalue(d,v.score,v.ok))
   print(key,'cal',sc,round(time.perf_counter()-start,1),flush=True)
  cut=max(vals);assert np.isfinite(cut);print(key,'threshold',cut,flush=True)
  for sc in d['conditions']:
   path=folder/(key+'_test_'+sc+'.npz')
   if path.exists():continue
   a=outcomes(sc,1);b=outcomes(sc,2)
   store(path,threshold=cut,H=a['score']>cut,D=b['score']>cut,FH=a['flags'],FD=b['flags'],ids=b['ids'],sH=a['score'][:48],sD=b['score'][:48])
   del a,b
   print(key,sc,round(time.perf_counter()-start,1),flush=True)
 path=K/'B39_动作摘要.json';reg=dict(plan=digest(L/'B39.json'),actions=integrity(folder))
 if path.is_file():assert J(path)==reg
 else:dum(path,reg)
def grade():
 cfg=locked();folder=R/'observed/B39';reg=J(K/'B39_动作摘要.json')
 assert reg['plan']==digest(L/'B39.json')
 checkdir(folder,reg['actions']);items=[];rows0=[];loss=[];tail=cfg['alpha']/(2*cfg['M'])
 for d in cfg['designs']:
  key=d['key'];z=prepare(d)
  c=[]
  for sc in d['conditions']:
   v=npz(folder/(key+'_cal_'+sc+'.npz'));c.append(cutvalue(d,v.score,v.ok))
  cut=max(c);vs=[]
  for sc in d['conditions']:
   v=npz(folder/(key+'_test_'+sc+'.npz'));assert cut==v.threshold
   for j in [1,2]:
    n=d['n'+str(j)];t=sample(z,sc,j);lab=actual(z,t)
    flags=v.FH if j==1 else v.FD
    correct=(flags==lab).all(1);alarm=v.H if j==1 else v.D
    if j==1:
     statistics=[('false',alarm),('joint_H',(~alarm)&correct)]
     parts=dict(no_alarm=0,wrong_rod=0,false_alarm=int(alarm.sum()),condition_missed_after_primary=int(np.sum(~alarm&~correct)))
    else:
     hit=alarm&(v.ids==t.i[:,None]+1).any(1)
     statistics=[('hit',hit),('joint_D',hit&correct)]
     parts=dict(no_alarm=int((~alarm).sum()),wrong_rod=int((alarm&~hit).sum()),false_alarm=0,condition_missed_after_primary=int(np.sum(hit&~correct)))
    done=int(statistics[-1][1].sum())
    assert sum(parts.values())+done==n
    loss.append(dict(key=key,scenario=sc,status='H'if j==1 else'D',n=n,**parts,success=done,
        class_mistakes=int((~correct).sum()),wrong_load=int((flags[:,0]!=lab[:,0]).sum()),wrong_temp=int((flags[:,1]!=lab[:,1]).sum()),wrong_support_set=int((flags[:,2]!=lab[:,2]).sum())))
    for measure,events in statistics:
     count=int(events.sum());lo,hi=cp(count,n,tail)
     vs.append(dict(key=key,g=d['g'],p=d['p'],method=d['rule'],scenario=sc,measure=measure,threshold=cut,n=n,count=count,rate=count/n,
        lo=lo,hi=hi,M=cfg['M'],batch_alpha=cfg['alpha'],conditions_correct=int(correct.sum()),
        passed=int(hi<=.05 if measure=='false'else lo>=(.95 if measure=='joint_H'else .80))))
  def worst(name,q='lo'):
   return (max if q=='hi'else min)((u for u in vs if u['measure']==name),key=lambda r:r[q])
  a=worst('false','hi');b=worst('hit');h=worst('joint_H');t=worst('joint_D')
  row=dict(key=key,g=100,p=d['p'],k=d['k'],r=d['r'],eta=.1,raw=d['scalar_reads'],aux=z.k,threshold=cut,high=a['hi'],low=b['lo'],healthy_joint=h['lo'],damage_joint=t['lo'],
    worst_H=a['scenario'],worst_D=b['scenario'],worst_H_joint=h['scenario'],worst_D_joint=t['scenario'],scenarios=len(d['conditions']),
    local=int(a['passed']and b['passed']),joint_all=int(all(y['passed']for y in vs)))
  items.extend(vs);rows0.append(row);print(row,flush=True)
 assert len(items)==cfg['M']
 tab(T/'B39.csv',rows0);tab(T/'B39_rates.csv',items);tab(T/'B39_loss.csv',loss)
if __name__=='__main__':
 if '--register'in sys.argv:register()
 else:
  if '--grade'not in sys.argv:run()
  grade()
