"""Independent check of B20's printed binomial limits and of the Python/NumPy reader."""
from support_precision import *
from invert import invert
from interface_audit import data_for
from scipy.stats import binom
def main():
 p=J(L/'B20.json');folder=R/'observed/B20';record=J(K/'B20_动作摘要.json')
 assert digest(L/'B20.json')==record['plan'];checkdir(folder,record['actions'])
 a=rows(T/'B20_details.csv');pair=rows(T/'B20_paired.csv');tail=.05/(2*p['M'])
 out=[];check=[]
 for d in p['designs']:
  key=d['key'];z=setup20(d)
  for sc in p['conditions']:
   x=pick(a,key=key,scenario=sc);r=npz(folder/key/(sc+'_held.npz'))
   if key!='B20_001':
    diff=pick(pair,key=key,scenario=sc);v=pick(a,key='B20_001',scenario=sc)
    assert int(x['hits'])-int(v['hits'])==int(diff['gain'])-int(diff['loss'])
    assert int(x['fa'])-int(v['fa'])==int(diff['more_fp'])-int(diff['less_fp'])
   assert abs(float(x['threshold'])-r.threshold)<1.e-10
   e=max(abs(binom.cdf(int(x['fa']),p['n1'],float(x['ahi']))/tail-1),abs(binom.sf(int(x['hits'])-1,p['n2'],float(x['lo']))/tail-1))
   assert e<1.e-7,e
   check.append(dict(key=key,scenario=sc,tail_diff=e))
   for phase in (1,2):
    u=simulate(z,p,sc,phase)
    Y,A=next(obs(z,u,p['pop'],phase,2))
    for j,(y,b)in enumerate(zip(Y,A)):
     res=invert(data_for(d,y,b));s=(r.h if phase==1 else r.u)[j]
     err=abs(res['score']-s)
     assert err<1.e-6 and res['alarm']==(s>r.threshold) and not res['support_count_warning']
     if phase==2:
      want=sorted(int(v)for v in r.pre[j]if v)if res['alarm']else[]
      assert want==sorted(k['member1']for k in res['shortlist'])
     out.append(dict(key=key,scenario=sc,phase=phase,row0=j,score_diff=err,matched=1))
 print(len(out),max(a['score_diff']for a in out),len(check),max(a['tail_diff']for a in check))
 tab(K/'B20_接口复算.csv',out);tab(K/'B20_区间复算.csv',check)
if __name__=='__main__':main()
