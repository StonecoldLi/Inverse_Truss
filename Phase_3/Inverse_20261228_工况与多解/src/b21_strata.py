"""Post hoc decomposition with the original locked B21 decisions. No threshold or prior changes.
Only the high-noise endpoint is subdivided. Aggregate sampling and confidence statements are separate.
"""
from supports import *
from scipy.stats import binom
ROLES=('upper_chord','lower_chord','web')
def labels(role,d):
 c=np.array([ROLES.index(t) for t in role]);j=np.searchsorted([.15,.20],d,side='right')
 return c.astype(int),j
def records():
 cfg=J(L/'B21.json');x=cfg['batches'][-1];assert x['i']==16
 b=cfg['block'];v=setting(cfg['designs'][0]);n=x['n2'];z=[]
 info=J(K/'B21_动作摘要.json');folder=R/'observed/B21'
 assert digest(L/'B21.json')==info['plan'] and n==2000000
 for j in range(n//b):
  record=cases(v,b,x['pop']*100+j,'clean',2)
  z.append((record.i,record.d))
 ids,ds=map(np.concatenate,zip(*z))
 role,band=labels(v.M.role,ds)
 dclass=role[ids]
 groups=[('member',ids,75),('class',dclass,3),('band',band,3),('cell',dclass*3+band,9)]
 m=sum(k for _,_,k in groups)*len(cfg['conditions'])
 r=[];summaries=[];tail=.05/(2*m);ref=rows(T/'B21_details.csv');base=np.linalg.norm(v.T0,axis=1)*.1/(1-.10*v.M.rho)
 for sc in cfg['conditions']:
  f=folder/('test_16_'+sc+'.npz')
  assert digest(f)==info['actions'][f.name]
  s=npz(f);a=s.A;hit=a&(s.ids==ids[:,None]+1).any(1)
  v0=pick(ref,i=16,scenario=sc)
  assert len(hit)==int(v0['nd'])==n and int(v0['hits'])==hit.sum() and float(v0['threshold'])==s.threshold
  rods=[]
  for label,idx,num in groups:
   sums=np.bincount(idx,minlength=num);alarms=np.bincount(idx[a],minlength=num);hits=np.bincount(idx[hit],minlength=num)
   assert sums.sum()==n and hits.sum()==hit.sum() and (hits<=alarms).all()
   for j,(k,aa,c)in enumerate(zip(sums,alarms,hits)):
    member=label=='member';lo,hi=cp(c,k,tail);mi=int(j+1) if member else ''
    name=v.M.role[j] if member else ROLES[j] if label=='class' else ROLES[j//3] if label=='cell'else''
    low=10+(j%3)*5 if label in ('cell','band') else 10
    high=low+5 if label in ('cell','band')else 25
    t1=v.M.c[j]+1 if member else ('','')
    row=dict(scenario=sc,i=16,group=label,member1=mi,start1=t1[0],end1=t1[1],role=name,d_min_pct=low,d_max_pct=high,
     clean_D10=base[j] if member else '',n=k,no_alarm=k-aa,alarm_miss=aa-c,hits=c,rate=c/k,lo=lo,hi=hi,M=m)
    r.append(row)
    if member:rods.append(row)
  weights=np.bincount(role)/len(role)
  basehits=[t for t in r if t['scenario']==sc and t['group']=='class']
  assert len(basehits)==3
  avg=lambda g,key:sum(float(item[key])for item in g)/len(g)
  natural=lambda key:np.array([a[key]for a in basehits])@weights
  # Both estimators target the rod-count-weighted population. Take the intersection of simultaneous intervals.
  mean=avg(rods,'rate');low=max(avg(rods,'lo'),natural('lo'));high=min(avg(rods,'hi'),natural('hi'))
  assert low<=high
  summaries.append(dict(scenario=sc,n=n,alarm=a.sum(),hits=hit.sum(),class_sampling=hit.mean(),member_average=mean,weighted_classes=natural('rate'),
      mix_low=low,mix_high=high,n_member_lt_80=sum(t['hi']<.8 for t in rods),n_member_ge_80=sum(t['lo']>=.8 for t in rods),
      n_member_lt_50=sum(t['hi']<.5 for t in rods),lowest=min(rods,key=lambda t:t['rate'])['member1']))
 assert len(r)==m==1350
 tab(T/'B21_strata.csv',r);tab(T/'B21_mixture.csv',summaries)
 print(summaries[0])
 print([t for t in r if t['scenario']=='clean' and t['group']=='cell'][:1])
if __name__=='__main__':records()
