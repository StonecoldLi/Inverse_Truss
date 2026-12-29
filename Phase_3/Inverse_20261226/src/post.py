"""Post-freeze estimates for acquired extra channels. No new acquisitions."""
from evaluate import *
from loads import validation
from collections import Counter
def active():
 p=OUT/'runs/active';verify(p/'decisions','*.npz',readj(p/'decisions.json'))
 rows=[];summary=[];comparison=[]
 for g in range(25,55):
  a=get(p/f'decisions/{g}.npz');b=get(p/f'request/{g}.npz');y=get(p/f'ground/{g}.npz')
  assert np.array_equal(a.token,y.token) and np.array_equal(b.token,y.token)
  m=model(g);s=validation(m);D=y.st==2;t=y.t.clip(0)
  avail=np.zeros(len(D),bool);avail[b.u]=True
  hit=np.zeros(len(D),bool);hit[b.u]=np.any((b.i==y.t[b.u,None])&(np.arange(3)<b.used[:,None]),axis=1)
  ct=y.d/(1-y.d*m.rho[t])
  for j,k in enumerate(['original','next','random','active']):
   w=(a.lead[:,j]-1).clip(0);d=a.d[:,j]*a.strict
   ch=d/(1-d*m.rho[w]);v=m.V[m.z].T
   z=np.zeros(len(y.d));n=np.zeros_like(z)
   for l in range(3):
    e=v[w]*(ch*s.N[w,l])[:,None]-v[t]*(ct*s.N[t,l])[:,None]
    z+=np.sqrt(np.mean(e**2,1))*1e6/3
    u=s.S[l];force=(m.k[u,None]*(s.B[u]@m.V));force[np.arange(len(u)),u]-=1.
    N=force.T*s.N[:,l,None]
    ef=N[w]*ch[:,None]-N[t]*ct[:,None]
    n+=np.sqrt(np.mean(ef**2,1))/3
   for kind,i in [('healthy',~D),('damage',D)]:
    rows.append(dict(g=g,method=k,group=kind,n=i.sum(),available=(i&avail).sum(),fixed_r3=(i&hit).sum(),strict=(i&a.strict).sum(),wrote=(i&(d>0)).sum(),mean_reads=12*(i&avail).sum()/i.sum() if j else 0.,z_um=z[i].mean(),N=n[i].mean()))
 for kind in ['healthy','damage']:
  u={}
  for k in ['original','next','random','active']:
   q=[v for v in rows if v['method']==k and v['group']==kind]
   w={i:sum(v[i] for v in q) for i in ['n','available','fixed_r3','strict','wrote']}
   u[k]=np.array([[v[i] for i in ['z_um','N']] for v in q])
   summary.append(dict(method=k,group=kind,**w,extra_average=12*w['available']/w['n'] if k!='original' else 0.,z_um=u[k][:,0].mean(),N=u[k][:,1].mean()))
  for k in ['original','random','next']:
   for j,name in enumerate(['z_um','N']):
    q,l,h=boot(u['active'][:,j]-u[k][:,j],606);comparison.append(dict(group=kind,ref=k,metric=name,delta=q,lo=l,hi=h))
 tab(OUT/'tables/new_station_graph.csv',rows);tab(OUT/'tables/new_station.csv',summary);tab(OUT/'tables/new_station_diff.csv',comparison)
 print(summary[-1])
def other():
 x=OUT/'runs/bow';s=readt(x/'submission.csv');rows=[]
 for v,w in zip(s,readt(x/'cases.csv')):
  assert v['id']==w['id']
  rows.append(dict(mech=w['truth'],first=int(w['hit']) and int(w['member']==v['first']),**{m:int(w['good_'+m]) and int(w['member']==v['first']) for m in ('original','mean','half')}))
 tab(OUT/'tables/bow_first.csv',[dict(group=g,**{k:sum(q[k] for q in rows if q['mech']==g) for k in ['first','original','mean','half']}) for g in ('H','B','BM','M')])
 data=readj(OUT/'audit/source.json')
 dump(OUT/'audit/source_changes.json',{k:sha(P/k) for k,v in data.items() if sha(P/k)!=v})
 print('source changes',readj(OUT/'audit/source_changes.json'))
 errors=[]
 for lab,new in [('shift_precal_failure','shift'),('coupled_bias_precal_failure','coupled_bias'),('active_nominal_mismatch','active')]:
  old=OUT/'runs'/lab
  for sub in ['truth','ground','input','inferred','keys']:
   for f in (old/sub).glob('*.npz'):
    p=OUT/'runs'/new/sub/f.name
    if not p.exists():continue
    errors.append(dict(old=lab,kind=sub,file=f.name,match=sha(f)==sha(p),hash_old=sha(f),hash_new=sha(p)))
 tab(OUT/'audit/restarted.csv',errors)
 print(Counter((e['old'],e['match']) for e in errors))
if __name__=='__main__':other();active()
