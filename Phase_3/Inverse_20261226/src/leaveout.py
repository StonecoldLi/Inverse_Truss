"""Sensitivity diagnostic for the calibration population only. Never selects an arm."""
from evaluate import *
R=OUT/'runs/leaveout'
cases=[('policy','B'),('policyT','B'),('confirm','P_opt'),('raw_frames','equal')]
cases.extend([(a['batch'],a['config']) for a in readt(OUT/'tables/first_supported.csv') if a['status']=='supported'])
assert len(cases)==10
def issue():
 R.mkdir(exist_ok=False);(R/'actions').mkdir()
 cuts=[];src={}
 for name,key in cases:
  p=OUT/'runs'/name;r=readj(p/'submitted.json')
  verify(p/'keys','*.npz',r['keys']);verify(p/'inferred','*.npz',r['files'])
  src[name]=sha(p/'submitted.json');lst=readj(p/'start.json')['plan']['graphs']
  cal={}
  for g in lst:
   x=get(p/f'keys/g{g}.npz');v=get(p/f'inferred/{key}_{g}.npz')
   assert np.array_equal(x.token,v.token)
   cal[g]=v.score[x.cal]
  for g in lst:
   z=np.sort(np.concatenate([val for h,val in cal.items() if h!=g]));n=len(z)
   a,w=[z[(i*n+999)//1000-1] for i in (960,995)]
   cuts.append(dict(batch=name,arm=key,g=g,n=n,alarm=a,strict=w))
   v=get(p/f'inferred/{key}_{g}.npz')
   alarm=v.score>a;write=(v.lead>0)&(v.dhat>0)&(v.score>w)
   np.savez(R/f'actions/{name}_{key}_{g}.npz',token=v.token,alarm=alarm,issued=alarm[:,None]*v.pre,write=write*v.lead)
 tab(R/'cuts.csv',cuts)
 dump(R/'seal.json',dict(arms=cases,plan=sha(DIR/'plans/13.md'),code=sha(__file__),sources=src,cuts=sha(R/'cuts.csv'),actions=frozen(R/'actions','*.npz')))
def grade():
 seal=readj(R/'seal.json');verify(R/'actions','*.npz',seal['actions'])
 assert seal['cuts']==sha(R/'cuts.csv')
 rows=[];ss=[]
 for name,k in cases:
  p=OUT/'runs'/name;assert sha(p/'submitted.json')==seal['sources'][name]
  graphs=check(p)['graphs'];tail=.05/(4*len(graphs))
  for g in graphs:
   v=one(p,g,k)
   a=get(R/f'actions/{name}_{k}_{g}.npz')
   assert np.array_equal(a.token,v.y.token)
   h=int(v.H.sum());n=int(v.D.sum());x=int((v.H&a.alarm).sum())
   y=int((v.D&np.any(a.issued==(v.y.t+1)[:,None],axis=1)&a.alarm).sum())
   u,w=cp(x,h,tail);lo,hi=cp(y,n,tail)
   rows.append(dict(batch=name,arm=k,g=g,nh=h,fa=x,nd=n,hits3=y,alpha=x/h,R3=y/n,alo=u,ahi=w,lo=lo,hi=hi,point=int(x/h<=.05 and y/n>=.8),joint=int(w<=.05 and lo>=.8),hits_orig=int(v.hit.sum()),fa_orig=int((v.H&v.o.alarm).sum()),alarm_flips=int(((v.D|v.H)&(a.alarm!=v.o.alarm)).sum()),write_flips=int(((v.D|v.H)&(a.write!=v.o.write*v.o.strict)).sum())))
  q=[v for v in rows if (v['batch'],v['arm'])==(name,k)]
  d={f:sum(v[f] for v in q) for f in ['nh','fa','nd','hits3','point','joint','hits_orig','fa_orig','alarm_flips','write_flips']}
  low=min(q,key=lambda x:x['R3']);high=max(q,key=lambda x:x['R3'])
  ss.append(dict(batch=name,arm=k,graphs=len(q),**d,min_R3=low['R3'],max_R3=high['R3'],min_g=low['g'],max_g=high['g'],max_fa=max(x['alpha'] for x in q),alpha=d['fa']/d['nh'],R3=d['hits3']/d['nd']))
 tab(R/'by_graph.csv',rows);tab(R/'summary.csv',ss)
 for q in ss:print(q['batch'],q['arm'],q['point'],q['joint'],q['min_R3'],q['max_R3'],q['R3'],q['max_fa'])
if __name__=='__main__':globals()[sys.argv[1]]()
