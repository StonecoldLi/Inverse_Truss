"""Recompute all extra thresholds, verdicts, information-bound checks and transfer masks."""
from evaluate import *
from information import calc
from scipy.special import ndtr,ndtri
import ast
sys.path.insert(0,str(DIR/'toolkit'))
from inverse import fingerprint,reading_count
def run():
 results=[];rows=[];actions=0
 for label in ['competition','repeat_dependence','localcal']:
  R=OUT/f'runs/{label}';z=readj(R/'submitted.json');seal=readj(R/'seal.json');start=readj(R/'start.json')
  assert sha(R/'start.json')==z['start'] and sha(R/'submitted.json')==seal['submitted' if label=='competition' else 'submission']
  for k in ['keys','truth','scores']:verify(R/k,'*.npz',z[k])
  ext='issued' if label=='competition' else 'actions';verify(R/ext,'*.npz',seal[ext])
  for f in (R/'scores').glob('*.npz'):
   key=f.stem.split('_')[0] if label=='repeat_dependence' else ''
   g=int(f.stem.split('_')[-1]);a=get(f);q=get(R/f'keys/{g}.npz')
   assert np.array_equal(a.token,q.token)
   if label=='competition':
    o=get(R/f'issued/{g}.npz');b=seal['tau'];eps=start['eps']
    assert np.array_equal(o.lower,a.score>b+eps) and np.array_equal(o.upper,a.score>=b-eps)
    assert np.array_equal(o.guard,a.edgegap<=2*eps) and np.array_equal(o.pre,a.pre)
    actions+=len(a.score)
   else:
    for what in (['pooled','local'] if label=='localcal' else [key]):
     if label=='localcal':
      u=next(t for t in readt(R/'cuts.csv') if int(t['g'])==g and t['calibration']==what)
      b,w=float(u['threshold']),float(u['write_threshold'])
      if what=='local':
       z0=np.sort(a.score[q.cal]);assert [b,w]==[z0[19199],z0[19899]]
      else:
       name,arm,L=start['plan']['design'][u['family']];c=readj(OUT/f'runs/{name}/cuts.json')
       assert [b,w]==[c[arm+'_960']['tau'],c[arm+'_995']['tau']]
     else:
      c=seal['cuts'][key];b,w=c['alarm'],c['strict']
     o=get(R/f'actions/{what}_{g}.npz')
     assert np.array_equal(o.token,a.token) and np.array_equal(o.alarm,a.score>b)
     assert np.array_equal(o.issued,a.pre*o.alarm[:,None])
     assert np.array_equal(o.write,a.lead*((a.dhat>0)&(a.score>w)))
     actions+=len(a.score)
   rows.append(dict(batch=label,g=g,arm=key,n=len(a.score),cal=q.cal.sum()))
  if label in ['competition','repeat_dependence']:
   for method in ([''] if label=='competition' else list(seal['cuts'])):
    arrays=[]
    for g in range(25,35):
     k=method+'_' if method else ''
     arrays.append(get(R/f'scores/{k}{g}.npz').score[get(R/f'keys/{g}.npz').cal])
    x=np.sort(np.concatenate(arrays))
    if label=='competition':
     assert x[94999]==seal['tau']
     t=readt(R/'summary.csv')[0]
     x0=cp(int(t['hit_upper']),int(t['nd']))[1]+math.exp(x[94999])*(.05-cp(int(t['fa_lower']),int(t['nh']))[0])+1.e-8
     assert abs(x0-float(t['competition_upper']))<1e-12
    else:
     cuts=seal['cuts'][method];v=readj(OUT/'runs/raw_frames/cuts.json')
     assert [cuts['alarm'],cuts['strict']]==([x[28799],x[29849]] if cuts['origin']=='614' else [v['equal_960']['tau'],v['equal_995']['tau']])
 p=OUT/'runs/leaveout';s=readj(p/'seal.json')
 verify(p/'actions','*.npz',s['actions']);assert s['cuts']==sha(p/'cuts.csv')
 for name,k in s['arms']:
  u=OUT/'runs'/name;graphs=readj(u/'start.json')['plan']['graphs'];cal={};test={}
  for g in graphs:
   a=get(u/f'inferred/{k}_{g}.npz');cal[g]=a.score[get(u/f'keys/g{g}.npz').cal];test[g]=a
  for g in graphs:
   x=np.sort(np.concatenate([v for i,v in cal.items() if i!=g]));b,w=[x[(h*len(x)+999)//1000-1] for h in [960,995]]
   o=get(p/f'actions/{name}_{k}_{g}.npz');a=test[g]
   assert np.array_equal(o.issued,a.pre*(a.score>b)[:,None]) and np.array_equal(o.write,a.lead*((a.dhat>0)&(a.score>w)))
   assert np.array_equal(a.token,o.token)
 tab(OUT/'audit/extensions.csv',sorted(rows,key=lambda q:(q['batch'],q['g'],q['arm'])))
 arms=readt(OUT/'handoff/designs.csv');M={};local=0;N=0
 for v in arms:
  g=int(v['g']);p=OUT/'handoff'/v['folder'];c=readj(p/'calibration.json');rr=readt(p/'readings_template.csv')
  if g not in M:
   M[g]=readj(OUT/f'handoff/models/G{g}/model.json');N+=len(M[g]['ends1'])
  assert fingerprint(M[g],rr)==c['fingerprint']==v['fingerprint']
  assert reading_count(rr)==int(v['raw']) and all(not row['healthy'] and not row['current'] for row in rr)
  if (p/'calibration_local.json').exists():
   d=readj(p/'calibration_local.json');local+=1
   assert d['fingerprint']==c['fingerprint'] and d['n']==20000
   sel=next(t for t in readt(OUT/'runs/localcal/cuts.csv') if int(t['g'])==g and t['calibration']=='local')
   assert d['alarm']==float(sel['threshold']) and d['strict']==float(sel['write_threshold'])
 assert len(arms)==150 and len(M)==40 and N==54790 and local==40
 # Independent equal-signal symmetric problem has an exact allocation q=.15/m.
 for s0 in [0.,.1,2.,10.,100.]:
  n=12
  v=calc(np.full(n,s0),np.full(n,.5),np.ones(n)/n)
  d=.10+.15*(np.arange(50000)+.5)/50000
  y=ndtr(ndtri(.15/n)+s0*d/(1.-.5*d)).mean()
  assert v['relaxed_lower']<=y<=v['upper']
  results.append(dict(s=s0,n=n,midpoint=y,**v))
 tab(OUT/'audit/symmetric_limits.csv',results)
 def sig(f):
  t=ast.parse((DIR/f).read_text(encoding='utf-8-sig'));return ast.dump(next(i for i in t.body if isinstance(i,ast.FunctionDef) and i.name=='calc'))
 assert sig('src/information.py')==sig('toolkit/information_limit.py')
 v=dict(extra_scores=sum(t['n'] for t in rows),checked_actions=actions,leaveout=len(readt(p0/'cuts.csv')) if (p0:=OUT/'runs/leaveout').is_dir() else 0,graphs=len(M),members=N,masks=len(arms),local_thresholds=local,limits=len(results),passed=True)
 dump(OUT/'audit/extensions.json',v);print(v)
if __name__=='__main__':run()
