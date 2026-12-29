from response_check import full_equilibrium_screen
"""Check both rules against an independent full-equation implementation, verify all event counts and CI tails."""
from interface_audit import data_for
from weak_sim import *
from invert import invert
from scipy.stats import binom
def run():
 plan=J(L/'B32.json');seal=J(K/'B32_动作摘要.json');folder=R/'observed/B32'
 assert digest(L/'B32.json')==seal['plan'] and len(seal['actions'])==108
 for f,h in seal['actions'].items():assert digest(folder/f)==h
 rates=rows(T/'B32_rates.csv');parts=rows(T/'B32_class.csv');summaries=rows(T/'B32.csv')
 t=.05/(2*len(rates));replay=[];allcounts=[];phys=[]
 for d in plan['designs']:
  a=configure(setting(d));key=d['key'];h=a.q;z=a.nz
  phys.append(verify(a,12))
  assert a.d['repeats'][1]==1 and a.d['p']in (2,3)
  assert counts(a).sum()==d['budget']
  pr=pick(summaries,key=key)
  cut=max(np.sort(npz(folder/(key+'_cal_'+sc+'.npz')).score)[math.ceil((plan['n0']-1)*d['quantile'])]for sc in plan['calibrate'])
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
     f0,t0,source=full_equilibrium_screen(a,Y[j],b)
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
 tab(K/'B32_平衡复算.csv',phys);tab(K/'B32_接口复算.csv',replay);tab(K/'B32_条件与区间核对.csv',allcounts)
if __name__=='__main__':run()
