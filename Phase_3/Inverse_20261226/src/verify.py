"""External consistency checks within Phase 3, using post-freeze evaluation records only."""
from evaluate import *
from loads import validation
from decision import fields
def frozen_actions():
 rows=[]
 for p in sorted((OUT/'runs').iterdir()):
  if not (p/'sealed.json').exists():continue
  plan=check(p);cuts=readj(p/'cuts.json');summary={a['config']:a for a in readt(p/'summary.csv')};start=readj(p/'start.json')
  mismatch=[f for f,v in start['code'].items() if sha(DIR/'src'/f)!=v]
  for g,v in start['models'].items():assert sha(OUT/f'models/g{g}.npz')==v
  for g,v in start['menus'].items():assert sha(OUT/f'models/layout{g}.json')==v
  n=counts(plan)
  totals={k:np.zeros(6,int) for k in summary};scores={k:[] for k in summary}
  for g,c in zip(plan['graphs'],n):
   truth=get(p/f'truth/g{g}.npz');tm,st,t,d=roster(model_min(g),plan,c)
   assert all(np.array_equal(a,b) for a,b in zip((tm,st,t,d),(truth.token,truth.st,truth.t,truth.d)))
   assert np.array_equal(np.bincount(st),c)
   for k in summary:
    v=one(p,g,k,truth);a=v.a;o=v.o
    for key in ('score','dhat','gap','edgegap'):
     assert np.isfinite(getattr(a,key)).all()
    alarm=a.score>cuts[k+'_960']['tau']
    write=alarm&(a.lead>0)&(a.dhat>0)
    strict=write&(a.score>cuts[k+'_995']['tau'])
    assert np.array_equal(o.alarm,alarm) and np.array_equal(o.issued,a.pre*alarm[:,None])
    assert np.array_equal(o.write,a.lead*write) and np.array_equal(o.dwrite,a.dhat*write) and np.array_equal(o.strict,strict)
    assert ((o.write==0)|(o.issued[:,0]==o.write)).all()
    assert np.all(np.sum(o.issued>0,1)<=3)
    totals[k]+=np.array([v.H.sum(),(v.H&alarm).sum(),v.D.sum(),v.hit.sum(),v.right.sum(),(v.wrong&v.D).sum()])
    scores[k].append(a.score[v.C])
  for k in summary:
   x=np.sort(np.concatenate(scores[k]));assert len(x)==plan['n'][0]
   for u in [960,995]:
    assert x[(u*len(x)+999)//1000-1]==cuts[f'{k}_{u}']['tau']
   assert np.array_equal(totals[k],[int(summary[k][v]) for v in ['nh','fa','nd','hits3','hits1','wrong']])
  rows.append(dict(run=p.name,graphs=len(plan['graphs']),arms=len(summary),case_arm_checks=len(summary)*sum(plan['n']),replayed_truth=True,receipt_ok=True,denominator_ok=True,cut_and_action_ok=True,source_diffs=' '.join(mismatch)))
  print('checked',p.name,rows[-1]['case_arm_checks'],mismatch,flush=True)
  tab(OUT/'audit/seal_check.csv',rows)
 # Other experiments use separate submissions and calculation scripts.
 x=OUT/'runs/learning'
 for v,f in [('predictions','prediction_receipt'),('actions','action_receipt')]:verify(x/v,'*.npz',readj(x/(f+'.json')))
 x=OUT/'runs/active'
 for v in ['request','supplement','decisions']:verify(x/v,'*.npz',readj(x/(v+'.json')))
 x=OUT/'runs/bow';a=readj(x/'receipt.json')
 assert a['submission']==sha(x/'submission.csv') and all(sha(P/p)==v for p,v in a['sources'].items())
 x=OUT/'runs/tangent';verify(x,'scores*.npz',readj(x/'submit.json'));verify(x,'act*.npz',readj(x/'seal.json')['files'])
 x=OUT/'runs/adaptive';verify(x/'issued','*.npz',readj(x/'seal.json')['files'])
 for v,w in readj(x/'inputs.json').items():verify(x/v,'*.npz',w)
 verify(x/'inferred','*.npz',readj(x/'submission.json')['files'])
 for g in range(25,55):
  for k in ['clean','all','other','third']:
   t=one(x,g,k);h=readj(x/'seal.json');assert np.array_equal(t.o.alarm,t.a.score>h['tau'])
   assert np.array_equal(t.o.strict,(t.a.score>h['strict'])&(t.o.write>0))
 for name in ['policy','policyT']:
  x=OUT/'runs'/name;v=readj(x/'validation_seal.json');verify(x,'validation*.npz',v['validation'])
  assert v['source']==sha(x/'sealed.json')
 dump(OUT/'audit/extra_checks.json',dict(other_receipts=['learning','active','bow','tangent','adaptive','policy','policyT'],checks_passed=True,case_methods=sum(u['case_arm_checks'] for u in rows)))
def model_min(g):
 with np.load(OUT/f'models/g{g}.npz') as f:return NS(g=g,role=f['role'])
def fe():
 rows=[]
 for g in [*range(25,55),*range(100,110)]:
  p=OUT/'runs'/('policy' if g<100 else 'policyT');M=model(g);S=validation(M)
  z=one(p,g,'B');e=get(p/f'validation{g}.npz')
  assert np.array_equal(z.y.token,e.token)
  def solve(t,d):
   k=M.k.copy()
   if t>0:k[t-1]*=1.-d
   K=(S.B.T@diags(k)@S.B).tocsc()
   U=splu(K).solve(S.F);N=k[:,None]*(S.B@U);return U,N
  z0=M.free%3==2;u0,n0=solve(0,0)
  for cl,sel in [('correct',z.right&z.o.strict),('wrong',z.D&z.wrong),('defer',z.D&~z.o.strict),('false',z.H&z.o.alarm)]:
   if not np.any(sel):continue
   i=int(np.flatnonzero(sel)[0]);U,N=solve(z.y.t[i]+1,z.y.d[i])
   U1,N1=solve(z.o.write[i],z.o.dwrite[i]);mx=np.zeros(4)
   for l in range(3):
    key=S.S[l]
    for j,(V,W) in enumerate([(u0,n0),(U1,N1),(U1,N1) if z.o.strict[i] else (u0,n0)]):
     d=np.maximum(0,np.maximum(-N[key,l],0)-np.maximum(-W[key,l],0))
     q=np.array([1.e6*np.sqrt(np.mean((U[z0,l]-V[z0,l])**2)),np.sqrt(np.mean((N[key,l]-W[key,l])**2)),d.mean(),d.max()])
     mx=np.maximum(mx,np.abs(q-e.R[i,j,l]))
   assert max(mx)<1.e-4,(g,cl,i,mx)
   rows.append(dict(g=g,scenario=cl,row=i,bar1=z.y.t[i]+1,chosen=z.o.write[i],strict=int(z.o.strict[i]),**dict(zip(fields,mx))))
  tab(OUT/'audit/direct_new_loads.csv',rows)
 print('independent full solves',len(rows),max(t[k] for t in rows for k in fields))
if __name__=='__main__':
 for k in (sys.argv[1:] or ['frozen_actions','fe']):globals()[k]()
