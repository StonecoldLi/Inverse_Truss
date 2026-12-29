"""Recompute B27 event counts, power, flags, fitted nuisance parameters and candidate decisions."""
from interface_audit import data_for
from weak_sim import *
from invert import invert
from scipy.stats import binom,poisson
from scipy.special import gammaincc
def power_audit():
 checks=[]
 def central_mixture(k,c,shift):
  # Chi-square mixture with independent, centrally evaluated tails, retaining >1-1e-14 Poisson mass.
  mean=.5*shift*shift
  j=np.arange(int(poisson.ppf(1-1.e-14,mean))+2)
  return (poisson.pmf(j,mean)*gammaincc(.5*k+j,.5*c)).sum()
 for u in rows(T/'B27_power.csv'):
  k=int(u['k']);x=float(u['pct'])/.05;crit=chi2.ppf(.9999,k)
  err=abs(central_mixture(k,crit,x)-float(u['one_sum']))
  t=float(u['critical']);v=norm.cdf(t)-norm.cdf(-t)
  m=1.-(norm.cdf(t-x)-norm.cdf(-t-x))*v**(k-1)
  err=max(err,abs(m-float(u['one_max'])),abs(1.-v**k-.0001))
  checks.append(dict(rule='force',channels=k,parameter=x,max_error=err))
 for u in rows(T/'B27_repeats.csv'):
  n=int(u['channels']);r=int(u['q']);w=u['name'];diff=0.
  for k,q in [('one',1),('previous',r-1),('prob',r)]:
   h=math.sqrt(q)*float(u['shift'])/float(u['error'])
   if w=='Z':
    # Independent Gauss-Legendre calculation of P(correctly choose and flag the active support).
    xx,ww=np.polynomial.legendre.leggauss(96)
    xx=(xx+1)*9.5+5.
    p=9.5*np.sum(ww*(norm.pdf(xx-h)+norm.pdf(xx+h))*(norm.cdf(xx)-norm.cdf(-xx))**(n-1))
   elif w=='T':p=central_mixture(3,4.2**2,h)
   elif w=='sum_F':p=central_mixture(n,chi2.ppf(.9999,n),h)
   else:
    c=norm.ppf((1.+.9999**(1./n))/2)
    p=1.-(norm.cdf(c-h)-norm.cdf(-c-h))*.9999**((n-1.)/n)
   diff=max(diff,abs(p-float(u[k])))
  checks.append(dict(rule=w,channels=n,parameter=r,max_error=diff))
 assert len(checks)==70 and max(x['max_error']for x in checks)<2.e-10
 tab(K/'B27_检出概率复核.csv',checks)
def run():
 power_audit()
 plan=J(L/'B27.json');seal=J(K/'B27_动作摘要.json');folder=R/'observed/B27'
 assert digest(L/'B27.json')==seal['plan'] and len(seal['actions'])==108
 for f,h in seal['actions'].items():assert digest(folder/f)==h
 rates=rows(T/'B27_rates.csv');parts=rows(T/'B27_class.csv');summaries=rows(T/'B27.csv')
 t=.05/(2*len(rates));replay=[];allcounts=[];phys=[]
 for d in plan['designs']:
  a=configure(setting(d));key=d['key'];h=a.q;z=a.nz
  phys.append(verify(a,12))
  assert a.d['repeats']==([14,13,11]if key.endswith('repeat')else [1,1,1])
  assert counts(a).sum()==d['budget']
  pr=pick(summaries,key=key)
  cut=max(np.sort(npz(folder/(key+'_cal_'+sc+'.npz')).score)[math.ceil((plan['n0']-1)*plan['threshold'])]for sc in plan['calibrate'])
  assert cut==float(pr['threshold'])
  worst=np.zeros(4)
  for sc in plan['conditions']:
   obj=npz(folder/(key+'_test_'+sc+'.npz'));assert obj.threshold==cut
   for phase,flags,alarm in [(1,obj.FH,obj.H),(2,obj.FD,obj.D)]:
    n=plan['n'+str(phase)];v=generate(a,n,plan['pop'],sc,phase);phi=v.phi
    assert len(alarm)==n
    neq=np.count_nonzero(phi[:,:h],axis=1)
    mov=np.count_nonzero(phi[:,h+2:-1],axis=1)
    tt=np.count_nonzero(phi[:,[h,h+1,-1]],axis=1)
    assert np.all(neq==(1 if sc in ('one_F','small_mix')else h if sc in ('force','all','drift')else 0))
    assert np.all(mov==int(sc in ('one_Z','small_mix','support','all','drift')))
    assert np.all(tt==(1 if sc in ('one_G','one_T','one_slope','small_mix')else 2 if sc in ('all','temp')else 3 if sc=='drift'else 0))
    if sc in WEAK:
     assert np.max(abs(phi[:,:h]))<=.1 and np.max(abs(phi[:,h+2:-1]))<=5.
     assert np.max(abs(phi[:,[h,h+1,-1]]))<=.10
    ctrl=np.column_stack([neq>0,tt>0,np.where(mov>0,abs(phi[:,h+2:-1]).argmax(axis=1)+1,0)])
    good=flags==ctrl
    sub=pick(parts,key=key,scenario=sc,phase=phase)
    assert all(good[:,j].sum()==int(sub[m]) for j,m in enumerate(['force_right','temp_right','support_right']))
    correct=good.all(1)
    ok=(obj.ids==v.i[:,None]+1).any(1)&alarm if phase==2 else alarm
    full=correct&(ok if phase==2 else ~ok)
    for j,(event,w) in enumerate([('false'if phase==1 else'hit',ok),('joint_H'if phase==1 else'joint_D',full)]):
     u=pick(rates,key=key,scenario=sc,measure=event);i=2*j+phase-1
     y=int(w.sum());assert y==int(u['count']) and n==int(u['n']) and int(u['conditions_correct'])==correct.sum()
     l,r=float(u['lo']),float(u['hi'])
     err=max(abs(binom.sf(y-1,n,l)-t)if y else l,abs(binom.cdf(y,n,r)-t)if y<n else 1.-r)
     assert err<1.e-10
     worst[i]=max(worst[i],r if i==0 else 1.-l)
     allcounts.append(dict(key=key,scenario=sc,measure=event,n=n,count=y,tail_abs_error=err))
    Y,B=next(obs(a,v,plan['pop'],phase,4))
    for j,b in enumerate(B):
     f0=(max(abs(b[:h]/a.tau[:h]))>norm.ppf(.5+.5*.9999**(1/h)) if d['test_load']=='maximum'else chi2.sf(np.linalg.norm(b[:h]/a.tau[:h])**2,h)<.0001)
     t0=np.linalg.norm(b[[h,h+1,-1]])>4.2*a.tau[h]
     s0=abs(b[h+2:-1]);source=1+s0.argmax()if max(s0)>a.tau[h+2]*5 else 0
     assert np.array_equal([f0,t0,source],flags[j])
     c=data_for(d,Y[j],b);x=invert(c);m=x['condition_screen']
     assert m['load']==f0 and m['temperature']==t0 and m['support_name']==(a.names[h+1+source]if source else None)
     assert bool(alarm[j])==x['alarm'] and x['threshold']==cut
     if phase==2 and alarm[j]:assert sorted(o['member1']for o in x['shortlist'])==sorted(int(t0)for t0 in obj.ids[j]if t0)
     if d['rule']!='full':assert all(abs(x['refitted'][name])<1.e-10 for name in m['excluded_from_fit'])
     replay.append(dict(key=key,scenario=sc,phase=phase,index0=j,alarm=int(alarm[j]),size=len(x['shortlist']),verified=1))
    del v
  result=np.r_[worst[0],1.-worst[1:]]
  assert max(abs(result-np.array([float(pr[m])for m in ['high','low','healthy_joint','damage_joint']])))<1.e-12
  print(key,len(replay),len(allcounts),flush=True)
 assert len(replay)==576 and len(allcounts)==288
 tab(K/'B27_平衡复算.csv',phys);tab(K/'B27_接口复算.csv',replay);tab(K/'B27_条件与区间核对.csv',allcounts)
if __name__=='__main__':run()
