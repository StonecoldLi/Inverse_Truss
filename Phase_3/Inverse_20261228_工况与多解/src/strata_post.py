"""B22/23 recheck by dense-QR portable inversion, scalar interval tails and alternative bookkeeping.
Reconstruct member and band indices without invoking the batch grading functions.
"""
from supports import *
from invert import invert
from interface_audit import data_for
from scipy.stats import binom
def labels(p,z):
 ans=[];bands=[]
 b=p['block']
 names=np.array([['upper_chord','lower_chord','web'].index(s)for s in z.M.role])
 for seg in p['damage']:
  for j in range(seg['n']//b):
   u=cases(z,b,100*seg['pop']+j,'clean',2)
   d=seg['low']+(seg['high']-seg['low'])*((u.d-.1)/.15)
   assert d.min()>=seg['low'] and d.max()<seg['high']
   ans.append((u.i+1).astype(np.uint8))
   bands.append((3*names[u.i]+(d>=.15)+(d>=.20)).astype(np.uint8))
 return np.concatenate(ans),np.concatenate(bands)
def check(tag):
 p=J(L/(tag+'.json'));folder=R/'observed'/tag;info=J(K/(tag+'_动作摘要.json'))
 assert info['plan']==digest(L/(tag+'.json'))
 checkdir(folder,info['actions'])
 assert len(p['designs'])*10*len(p['conditions'])==p['M']
 details=rows(T/(tag+'_strata.csv'));summary=rows(T/(tag+'.csv'));tail=p['alpha']/(2*p['M'])
 b=p['block'];z=setting(p['designs'][0])
 ids,groups=labels(p,z);size=np.bincount(groups,minlength=9);assert len(ids)==sum(x['n']for x in p['damage'])
 checks=[];record=[];eq=[]
 for d in p['designs']:
  key=d['key'];z=setting(d);z.noise_width=d['noise_width']
  assert abs(z.delta*1.e6-1.375*math.sqrt(2*(.1+.9/8)))<1.e-12
  eq.append(verify(z,80))
  k=math.ceil((p['cal']['n']-1)*p['qt']);threshold=max(np.partition(npz(folder/f'{key}_cal_{sc}.npz').a,k)[k]for sc in p['conditions'])
  entry=pick(summary,key=key)
  assert float(entry['threshold'])==threshold
  high=0.;low=1.;passed=0
  for sc in p['conditions']:
   res=npz(folder/f'{key}_test_{sc}.npz')
   assert threshold==res.threshold and len(res.H)==p['health']['n'] and len(res.ids)==len(ids)
   hit=res.A&((res.ids[:,0]==ids)|(res.ids[:,1]==ids)|(res.ids[:,2]==ids))
   rows0=[x for x in details if x['key']==key and x['scenario']==sc]
   assert len(rows0)==10
   events=np.r_[res.H.sum(),np.bincount(groups[hit],minlength=9)]
   for g,(u,count,n)in enumerate(zip(rows0,events,np.r_[len(res.H),size])):
    assert n==int(u['n']) and count==int(u['count'])
    if g:
     assert u['role']==('upper_chord','lower_chord','web')[(g-1)//3]and int(u['d_min_pct'])==10+5*((g-1)%3)
    elif u['measure']!='fa':raise ValueError(key)
    L0,H0=float(u['lo']),float(u['hi'])
    errs=[0. if count==0 else abs(binom.sf(count-1,n,L0)-tail),0. if count==n else abs(binom.cdf(count,n,H0)-tail)]
    assert max(errs)<5.e-10
    if g==0:high=max(H0,high);passed+=H0<=.05
    else:low=min(L0,low);passed+=L0>=.80
    checks.append(dict(key=key,scenario=sc,index=g,n=n,count=count,lo=L0,hi=H0,max_tail_error=max(errs)))
   offset=0
   for phase,x in [(1,p['health'])]+[(2,seg)for seg in p['damage']]:
    shard=x['n']//b-1;pop=x['pop']*100+shard;v=simulate(z,dict(n1=b,n2=b,pop=pop),sc,phase)
    if phase==2:v.d=x['low']+((v.d-.1)/.15)*(x['high']-x['low'])
    Y,A=next(obs(z,v,pop,phase,4))
    for j,(y,a)in enumerate(zip(Y,A)):
     ix=offset+shard*b+j
     o=invert(data_for(d,y,a));assert not o['support_count_warning'] and threshold==o['threshold']
     assert o['alarm']==(res.H if phase==1 else res.A)[ix]
     if phase==2:
      expect=sorted(int(i)for i in res.ids[ix]if i) if o['alarm']else[]
      assert expect==sorted(r['member1']for r in o['shortlist'])
      assert ids[ix]==v.i[j]+1
      for w in o['shortlist']:assert w['d_hat']is None or .0999999<=w['d_hat']<=.2500001
     record.append(dict(key=key,scenario=sc,phase=phase,row0=ix,alarm=int(o['alarm']),nlist=len(o['shortlist']),matched=1))
    if phase==2:offset+=x['n']
  assert low==float(entry['low']) and high==float(entry['high']) and passed==int(entry['cleared'])
  print(key,len(checks),len(record),max(t['max_tail_error']for t in checks),flush=True)
 assert len(checks)==p['M']
 tab(K/(tag+'_接口复算.csv'),record);tab(K/(tag+'_区间复算.csv'),checks);tab(K/(tag+'_平衡复算.csv'),eq)
if __name__=='__main__':check(sys.argv[1])
