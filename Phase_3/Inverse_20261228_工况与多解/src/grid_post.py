"""Audit the grid monitoring algorithms against a dense-QR single-case implementation.
Counts all test outcomes again, checks the independent records and validates sample-level decisions.
"""
from conditions import *
from interface_audit import data_for
from invert import invert
from scipy.stats import chi2,binom
def check(tag):
 plan=J(L/(tag+'.json'));collection=R/'observed'/tag;seal=J(K/(tag+'_动作摘要.json'))
 assert digest(L/(tag+'.json'))==seal['plan'];checkdir(collection,seal['actions'])
 ref=rows(T/(tag+'_rates.csv'));summary=rows(T/(tag+'.csv'));allcases=[];facts=[];physics=[]
 label=plan['M'];tail=.05/(2*label)
 for d in plan['designs']:
  z=setting(d);z.noise_width=d['noise_width'];n=z.q
  assert z.n==3*d['p']*n and z.k==n+3+z.nz and d['scalar_reads']==384*d['p']
  assert abs(z.delta*1.e6-d['frame_sd']*math.sqrt(2*(d['eta']+(1-d['eta'])/d['r'])))<1.e-12
  key=d['key'];row=pick(summary,key=key)
  physics.append(verify(z,12))
  ridx=math.ceil((plan['n0']-1)*plan['threshold'])
  cut=max(np.sort(npz(collection/(key+'_cal_'+sc+'.npz')).score)[ridx] for sc in plan['conditions'])
  assert float(row['threshold'])==cut
  best=np.zeros(4)
  for sc in plan['conditions']:
   last=npz(collection/(key+'_test_'+sc+'.npz'))
   assert last.threshold==cut
   group=0
   for h in [1,2]:
    total=plan['n'+str(h)]
    lab=cases(z,total,plan['pop'],sc,h)
    actual=np.zeros((total,3),int)
    actual[:,0]=sc in ('force','all','drift')
    actual[:,1]=sc in ('temp','all','drift')
    if sc in ('support','all','drift'):actual[:,2]=np.argmax(abs(lab.phi[:,n+2:-1]),axis=1)+1
    flags=[last.FH,last.FD][h-1]
    right=(actual==flags).all(1)
    alarm=[last.H,last.D][h-1]
    if h==1:full=(~alarm)&right;pre=alarm
    else:pre=alarm&np.any(last.ids==1+lab.i[:,None],axis=1);full=pre&right
    terms=[('false'if h==1 else'hit',pre),('joint_H'if h==1 else'joint_D',full)]
    for j,(measure,v)in enumerate(terms):
     r=pick(ref,key=key,scenario=sc,measure=measure)
     c=int(v.sum())
     assert int(r['n'])==total and c==int(r['count']) and int(r['conditions_correct'])==int(right.sum())
     lo,hi=float(r['lo']),float(r['hi'])
     err=max(abs(binom.sf(c-1,total,lo)-tail) if c else abs(lo),abs(binom.cdf(c,total,hi)-tail) if c<total else abs(hi-1.))
     assert err<1.e-10
     idx=2*j+h-1;best[idx]=max(best[idx],hi if measure=='false'else 1.-lo);group+=1
     facts.append(dict(key=key,scenario=sc,measure=measure,n=total,count=c,wrong_force=(actual[:,0]!=flags[:,0]).sum(),
       wrong_temperature=(actual[:,1]!=flags[:,1]).sum(),wrong_support=(actual[:,2]!=flags[:,2]).sum(),bound_error=err))
    # Generate the first four raw inputs independently and resolve using dense QR, no truth argument.
    Y,A=next(obs(z,lab,plan['pop'],h,4))
    for i,(y,b)in enumerate(zip(Y,A)):
     c=data_for(d,y,b);v=invert(c);f=v['condition_screen']
     assert v['alarm']==alarm[i]and v['threshold']==cut
     if h==2:
      expected=sorted(int(j)for j in last.ids[i]if j)if v['alarm']else[]
      assert expected==sorted(m['member1']for m in v['shortlist'])
     assert f['load']==bool(flags[i,0])and f['temperature']==bool(flags[i,1])
     assert f['support_name']==(z.names[n+1+int(flags[i,2])] if flags[i,2]else None)
     assert f['load']==(chi2.sf(np.dot(b[:n],b[:n])/.05**2,n)<.0001)
     assert f['temperature']==(np.linalg.norm(b[[n,n+1,-1]])>.05*4.2)
     assert f['support']==(abs(b[n+2:-1]).max()>10.)
     assert all(abs(v['refitted'][j])<1.e-12 for j in f['excluded_from_fit'])
     allcases.append(dict(key=key,scenario=sc,phase=h,row0=i,alarm=int(v['alarm']),nlist=len(v['shortlist']),matched=1))
    del lab
   assert group==4
  assert np.max(abs(np.r_[best[0],1.-best[1:]]-np.array([float(row[t]) for t in ('high','low','healthy_joint','damage_joint')])))<1.e-12
  print(key,len(facts),len(allcases),flush=True)
 assert len(facts)==label and len(allcases)==2*label
 tab(K/(tag+'_归因与区间核查.csv'),facts);tab(K/(tag+'_接口复算.csv'),allcases);tab(K/(tag+'_平衡复算.csv'),physics)
if __name__=='__main__':check(sys.argv[1])
