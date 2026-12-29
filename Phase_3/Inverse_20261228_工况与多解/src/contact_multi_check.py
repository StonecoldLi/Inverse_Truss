"""Independent checks for the fixed three-load case, full support-set fit."""
from conditions import *
from contact_multi import locked,generate
from interface_audit import data_for
from invert import invert
from scipy.stats import binom

def run():
 p=locked();folder=R/'observed/B35';a=J(K/'B35_动作摘要.json')
 assert digest(L/'B35.json')==a['plan'] and len(a['actions'])==210
 checkdir(folder,a['actions'])
 loaded=rows(T/'B35_rates.csv');summary=rows(T/'B35.csv');rec=[];selected=[];force=[]
 for d in p['designs']:
  z=setting(d);key=d['key'];z.noise_width=d['noise_width'];force.append(verify(z,36))
  assert z.q==3 and z.k==10 and d['scalar_reads']==378*d['p']
  assert abs(z.delta*1.e6-1.375*math.sqrt(2*(.10+.90/21)))<1.e-12
  j=math.ceil(p['threshold']*(p['n0']-1))
  cut=max(np.sort(npz(folder/(key+'_cal_'+sc+'.npz')).score)[j]for sc in p['conditions'])
  s=pick(summary,key=key);assert cut==float(s['threshold'])
  his=[];los=[]
  for sc in p['conditions']:
   out=npz(folder/(key+'_test_'+sc+'.npz'));r=pick(loaded,key=key,scenario=sc)
   assert float(r['threshold'])==cut==float(out.threshold)
   assert len(out.H)==int(r['nh'])==p['n1'] and len(out.D)==int(r['nd'])==p['n2']
   name,_,suffix=sc.partition('_');cnt=int(suffix or (1 if name in ('support','drift','all')else 0))
   for h in [1,2]:
    n=p['n'+str(h)];v=generate(z,n,p['pop'],sc,h);ph=v.phi[:,z.q+2:-1]
    assert np.all(np.count_nonzero(ph,axis=1)==cnt) and np.max(abs(ph))<=100.
    assert np.all((abs(ph)>=20.)|(ph==0))and np.max(abs(v.phi[:,:z.q]))<=.5
    if h==2:
     assert np.min(v.d)>=.1 and np.max(v.d)<=.25
     correct=out.D & ((out.ids.T-1)==v.i).any(0)
     x=np.count_nonzero(correct)
     assert int(r['hits'])==x and int(r['no_alarm'])==np.count_nonzero(~out.D)
     assert n-x==int(r['alarm_miss'])+int(r['no_alarm'])
    else:
     x=np.count_nonzero(out.H);assert x==int(r['fa'])and np.all(v.d==0.)
    tail=.05/420;l,u=[float(r[k])for k in (('alo','ahi')if h==1 else ('lo','hi'))]
    pe=max(abs(binom.cdf(x,n,u)-tail) if x<n else abs(u-1),abs(binom.sf(x-1,n,l)-tail) if x else abs(l))
    assert pe<1.e-10
    if h==1:his.append(u)
    else:los.append(l)
    rec.append(dict(key=key,scenario=sc,phase=h,count=x,n=n,moved=cnt,probability_error=pe))
    y,b=next(obs(z,v,p['pop'],h,8))
    for i in range(8):
     a=invert(data_for(d,y[i],b[i]));expected=(out.H if h==1 else out.D)[i]
     err=abs(a['score']-float((out.Hfirst if h==1 else out.Dfirst)[i]))
     assert err<1.e-5 and a['alarm']==expected and a['threshold']==cut and not a['support_count_warning']
     assert set(a['active_support_records'])==set(z.names[z.q+2:-1])
     if h==2:
      ids=sorted(j['member1']for j in a['shortlist'])
      assert ids==(sorted(int(i0)for i0 in out.ids[i] if i0)if expected else [])
     selected.append(dict(key=key,scenario=sc,phase=h,row0=i,alarm=int(expected),abs_score_error=err))
  assert float(s['high'])==max(his)and float(s['low'])==min(los)
  assert int(s['all15'])==int(max(his)<=.05 and min(los)>=.80)
  print(key,len(rec),len(selected),flush=True)
 assert len(rec)==210 and len(selected)==1680
 tab(K/'B35_平衡复算.csv',force);tab(K/'B35_接口复算.csv',selected);tab(K/'B35_判据核对.csv',rec)
if __name__=='__main__':run()
