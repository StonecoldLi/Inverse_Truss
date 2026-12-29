"""Independent replay of the interval bounds and of portable decisions at three log-scale values."""
from core import *
from conditions import cases,obs,setting
from interface_audit import data_for
from invert import invert
from scipy.stats import binom

def recheck():
 p=J(L/'B14.json')
 summary=rows(T/'B14.csv');data=rows(T/'B14_six.csv')
 tail=.05/(2*684)
 assert len(data)==342 and len(summary)==3
 accounts=[]
 for d in p['designs']:
  n=d['p'];k=d['key'];s=pick(summary,key=k)
  lo=[];hi=[];err=[];nh=0;nd=0
  for i in range(19):
   for sc in p['conditions']:
    a=pick(data,key=k,i=i,scenario=sc)
    sig=1.25/2*((1.375/1.25)*math.sqrt(1.7))**(i/18)
    assert abs(float(a['s_um'])-sig)<1.e-13
    h=int(a['fa']);l=int(a['hits']);u=int(a['nh']);v=int(a['nd']);nh+=u;nd+=v
    upper=float(a['ahi']);lower=float(a['lo'])
    err.extend([abs(binom.cdf(h,u,upper)/tail-1),abs(binom.sf(l-1,v,lower)/tail-1)])
    hi.append(upper);lo.append(lower)
  gap=(2*24*n+1)*(math.log(1.10*math.sqrt(1.7))/18)**2/8
  a=max(hi)/(1.-gap);b=(min(lo)-gap)/(1.-gap)
  assert abs(a-float(s['high']))+abs(b-float(s['low']))<1.e-12 and int(s['all6'])==int(a<=.05 and b>=.8)
  assert max(err)<1.e-7,max(err)
  accounts.append(dict(key=k,nh=nh,nd=nd,max_relative_tail_error=max(err),upper=a,lower=b,passed=int(s['all6'])))
 tab(K/'B14_连续界复算.csv',accounts)
 print(accounts,flush=True)
def main():
 recheck();checks=[]
 for n in (2,3):
  folder=R/f'observed/B14_{n}'
  f=K/f'B14_{n}_动作摘要.json'
  p=J(L/'B14.json');des=[d for d in p['designs']if d['p']==n];seq=p['batches'][str(n)]
  seal=J(f);assert digest(L/'B14.json')==seal['plan']
  for i in (0,9,18):
   s=seq[i]
   a=setting(dict(des[0],sigma=s['s_um']*2));a.noise_width=9
   for sc in p['conditions']:
    path=folder/f'test_{i}_{sc}.npz';assert digest(path)==seal['actions'][path.name]
    ref=npz(path)
    for part,label in [(1,'H'),(2,'D')]:
     t=cases(a,s['n'+str(part)],s['pop'],sc,part)
     y,b=next(obs(a,t,s['pop'],part,6))
     for d in des:
      for j in range(6):
       c=data_for(d,y[j]*s['s_um']*2/d['sigma'],b[j]);r=invert(c)
       k=label+d['key']
       diff=abs(getattr(ref,k+'_first')[j]-r['score'])
       alarm=getattr(ref,k)[j]
       assert diff<1.e-5 and r['alarm']==alarm,(n,i,sc,k,diff)
       if part==2:
        expected=[int(u)for u in ref.ids[j]if u]if alarm else[]
        assert expected==[u['member1']for u in r['shortlist']],(n,i,sc,k,expected)
       checks.append(dict(key=d['key'],i=i,scenario=sc,part=label,row0=j,alarm=int(alarm),abs_score_error=diff,matched=True))
  print(n,len(checks),flush=True)
 tab(K/'B14_接口复算.csv',checks)
 print(len(checks),max(u['abs_score_error']for u in checks))
if __name__=='__main__':main()
