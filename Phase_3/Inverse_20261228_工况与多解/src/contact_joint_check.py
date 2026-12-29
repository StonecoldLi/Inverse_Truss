"""B39 audit. Rebuild the whole calibration correctness sequence and all class decisions
from separate records with direct tests, then check all binomial tails, errors and local API calls."""
from core import *
from scipy.stats import chi2,binom,ncx2
from conditions import verify,obs,cases,setting
from contact_multi import generate
from interface_audit import data_for
from invert import invert
def power():
 data=[]
 for n in [20,26,33]:
  x,w=np.polynomial.legendre.leggauss(n)
  x=(6.+4.*x)**2;w=w/2
  u=(x[:,None,None]+x[None,:,None]+x[None,None,:]).ravel();v=(w[:,None,None]*w[None,:,None]*w[None,None,:]).ravel()
  for alpha in [.0001,.0016]:
   a=chi2.ppf(1.-alpha,3)
   data.append(dict(order=n,load_count=3,tail=alpha,threshold=a,miss=ncx2.cdf(a,3,u)@v))
 assert abs(data[2]['miss']-data[4]['miss'])<1.e-12
 tab(K/'B39_三载力差筛查.csv',data)
 print('screen',data[-2:],flush=True)
def classify(z,label,d,phase,src=None):
 n=len(label.i);q=z.q
 a=rng(934,d['pop']if phase else d['cal'],100,phase);tr=np.zeros((n,3),dtype=np.uint8);pred=tr.copy()
 for j in range(0,n,32768):
  idx=slice(j,j+32768);b=label.phi[idx]
  x=b+a.standard_normal(b.shape)*np.array([.05]*(q+2)+[2.]*4+[.05])
  tr[idx,0]=np.any(abs(b[:,:q])>0,axis=1);tr[idx,1]=np.any(abs(b[:,[q,q+1,-1]])>0,axis=1)
  tr[idx,2]=(b[:,q+2:-1]!=0)@[1,2,4,8]
  pred[idx,0]=chi2.sf((x[:,:q]**2).sum(1)/.0025,q)<d['force_alpha']
  pred[idx,1]=np.linalg.norm(x[:,[q,q+1,-1]],axis=1)>.210
  h=abs(x[:,q+2:-1])
  if q==4:pred[idx,2]=np.where(h.max(1)>10.,2**h.argmax(1),0)
  else:pred[idx,2]=(h>10.)@[1,2,4,8]
 if phase:assert np.array_equal(pred,src)
 ok=(pred==tr).all(1)
 return ok,(pred!=tr).sum(0)
def run():
 c=J(L/'B39.json');s=J(K/'B39_动作摘要.json');assert digest(L/'B39.json')==s['plan'];folder=R/'observed/B39'
 checkdir(folder,s['actions']);assert len(s['actions'])==42
 ref=rows(T/'B39_rates.csv');summary=rows(T/'B39.csv');bad=rows(T/'B39_loss.csv')
 assert len(ref)==84 and len(summary)==2 and len(bad)==42
 intervals=[];tests=[];physics=[];cal=[];tail=.035/168
 for d in c['designs']:
  z=setting(d);key=d['key'];z.noise_width=z.h;n=z.q;physics.append(verify(z,48))
  assert d['contact']['active']==d['maxmoving']and z.h==d['noise_width']
  def get(sc,phase):
   return (generate if n==3 else cases)(z,d['n'+str(phase)],d['pop']if phase else d['cal'],sc,phase)
  cuts=[]
  for sc in d['conditions']:
   h=get(sc,0);ok,wrong=classify(z,h,d,0);v=npz(folder/(key+'_cal_'+sc+'.npz'))
   assert np.array_equal(v.ok,ok)
   trial=math.ceil(d['target']*len(ok))
   cut=np.sort(np.where(ok,v.score,np.inf))[trial-1]
   assert np.isfinite(cut)
   cuts.append(cut);cal.append(dict(key=key,scenario=sc,n=len(ok),correct=int(ok.sum()),rank=trial,cut=cut))
   del h,v
  cut=max(cuts);q=pick(summary,key=key);assert float(q['threshold'])==cut
  for sc in d['conditions']:
   v=npz(folder/(key+'_test_'+sc+'.npz'));assert cut==v.threshold
   for phase in (1,2):
    ll=get(sc,phase);flags=v.FH if phase==1 else v.FD
    ok,w=classify(z,ll,d,phase,flags);alarm=v.H if phase==1 else v.D
    score=v.sH if phase==1 else v.sD
    if phase==1:pre=alarm;full=~alarm&ok;tags=['false','joint_H']
    else:pre=alarm&(v.ids==1+ll.i[:,None]).any(1);full=pre&ok;tags=['hit','joint_D']
    failure=pick(bad,key=key,scenario=sc,status='H'if phase==1 else'D')
    assert [int(failure[i])for i in ['wrong_load','wrong_temp','wrong_support_set','class_mistakes','success']]==[*w,(~ok).sum(),full.sum()]
    assert int(failure['n'])==sum(int(failure[i])for i in ['false_alarm','wrong_rod','no_alarm','condition_missed_after_primary','success'])
    for criterion,event in zip(tags,[pre,full]):
     r=pick(ref,key=key,scenario=sc,measure=criterion);cnt=int(event.sum());N=len(ok)
     assert cnt==int(r['count'])and N==int(r['n'])and ok.sum()==int(r['conditions_correct'])
     err=max(abs(binom.sf(cnt-1,N,float(r['lo']))-tail),abs(binom.cdf(cnt,N,float(r['hi']))-tail))
     assert err<1.e-10
     intervals.append(dict(key=key,scenario=sc,measure=criterion,total=N,count=cnt,tail=tail,tail_error=err))
    Y,A=next(obs(z,ll,d['pop'],phase,12))
    for j,(y,b)in enumerate(zip(Y,A)):
     result=invert(data_for(d,y,b));r=result['condition_screen']
     assert bool(alarm[j])==result['alarm'] and bool(flags[j,0])==r['load']and bool(flags[j,1])==r['temperature']
     assert int(flags[j,2])==sum(1<<z.names[n+2:-1].index(t)for t in r['support_names'])
     assert not r['excluded_from_fit'] or all(result['refitted'][k]==0 for k in r['excluded_from_fit'])
     if phase==2:assert sorted(a['member1']for a in result['shortlist'])==(sorted(int(i) for i in v.ids[j]if i)if alarm[j]else[])
     err=abs(score[j]-result['score']);assert err<1.e-6
     tests.append(dict(key=key,scenario=sc,phase=phase,row0=j,abs_score_error=err,alarm=int(alarm[j]),flags_ok=1,list_ok=1))
    del ll
   print(key,sc,len(tests),flush=True)
  for name,col in [('false','high'),('hit','low'),('joint_H','healthy_joint'),('joint_D','damage_joint')]:
   v1=[r for r in ref if r['key']==key and r['measure']==name]
   val=max(float(t['hi'])for t in v1)if col=='high'else min(float(t['lo'])for t in v1)
   assert val==float(q[col])
  assert int(q['joint_all'])==int(all(int(r['passed'])for r in ref if r['key']==key))
 tab(K/'B39_标定与工况复核.csv',cal);tab(K/'B39_区间与分类复核.csv',intervals)
 tab(K/'B39_接口复算.csv',tests);tab(K/'B39_平衡复算.csv',physics)
 print('B39',len(tests),max(r['abs_score_error']for r in tests),max(r['tail_error']for r in intervals),flush=True)
if __name__=='__main__':power();run()
