"""Check the published two-sided intervals using direct binomial tails rather than Beta inverse.
Does not read observed actions. Re-examines tabulated counts, denominators and family sizes.
"""
from pathlib import Path
from collections import defaultdict
import argparse,csv,math
import numpy as np
from scipy.stats import binom
D=Path(__file__).resolve().parents[1]
def read(f):
 with f.open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
def audit():
 cases=defaultdict(list)
 def add(f,i,x,h,n,m,lo='lo',hi='hi',rate='rate',alpha=.05):
  if not x[lo] and not x[hi]:return
  k,y=int(x[h]),int(x[n])
  if y==0:
   assert k==0 and float(x[lo])==0 and float(x[hi])==1
   return
  l,u=float(x[lo]),float(x[hi])
  assert 0<=k<=y and 0.<=l<=k/y<=u<=1.,(f,i)
  if rate:assert abs(float(x[rate])-k/y)<2.e-12,(f.name,i,x[rate],k,y)
  cases[f.name,h,n,m,alpha].append((i,k,y,l,u))
 for f in [*sorted((D/'结果').glob('*.csv')),D/'示例/设备参数重标/rates.csv']:
  s=f.stem
  if 'test' in s.lower()or 'pilot' in s.lower() or s in ('B14_2_six','B14_3_six'):continue
  a=read(f)
  for i,x in enumerate(a,2):
   def c(*args):add(f,i,x,*args)
   if {'M','nh','fa','nd','hits','alo','ahi','hi','lo'}<=set(x):
    m=int(x['M']);c('fa','nh',m,'alo','ahi','alpha');c('hits','nd',m,'lo','hi','R3')
    assert int(x['joint'])==int(float(x['ahi'])<=.05 and float(x['lo'])>=.8),(s,i)
   elif s in ('B24_rates','B25_rates','B26_rates','B27_rates','B28_rates','B32_rates','B34_rates','B39_rates'):
    c('count','n',int(x['M']),'lo','hi','rate',float(x.get('batch_alpha',.05)))
    assert int(x['M'])==len(a)
    assert int(x['passed'])==int(float(x['hi'])<=.05 if x['measure']=='false'else float(x['lo'])>=(.95 if x['measure']=='joint_H'else .8))
   elif s in ('受压桁架_同步区间','受压桁架_最终联合区间'):
    m=int(x['tested']);a0=float(x['batch_alpha'])
    c('false','nH',m,'loH','hiH',None,a0);c('hits','nD',m,'loD','hiD',None,a0)
    assert int(x['passed'])==int(float(x['hiH'])<=.05 and float(x['loD'])>=.80)
   elif s=='网架_跨批区间':
    c('count','n',int(x['M']),'lo','hi','rate',.05/3)
    assert int(x['passed'])==int(float(x['hi'])<=.05 if x['measure']=='false'else float(x['lo'])>=(.95 if x['measure']=='joint_H'else .8))
   elif s in ('B24_paired_intervals','B28_paired_intervals'):c('count','n',int(x['M']))
   elif s=='B21_strata':c('hits','n',int(x['M']))
   elif s in ('B22_strata','B23_strata'):
    c('count','n',int(x['M']),'lo','hi','rate',float(x['budget']))
    assert int(x['M'])==len(a) and int(x['passed'])==int(float(x['hi'])<=.05 if x['measure']=='fa' else float(x['lo'])>=.8)
   elif s in ('A7','A8'):c('target','n',len(a),'lo','hi','rate',.05 if s=='A7'else.0495)
   elif s=='C2':c('target','n',36,'lo','hi','target_rate')
   elif s in ('C2b','C2c','C2d'):
    c('target','n',{'C2b':60,'C2c':224,'C2d':160}[s])
    if s!='C2b':c('wrong','den',2*len(a),'risk_lo','risk_hi','risk')
   elif s in ('C3','C4'):
    c('target','n',64 if s=='C3' else 96)
    if s=='C4':c('both','n',24,'joint_lo','joint_hi','joint')
   elif s=='C3_actions' and x['policy']!='none':
    c('wrong','den',64,'lo','hi','wrong_rate');c('bad','den',48,'bad_lo','bad_hi','bad_rate')
   elif s=='C4_actions':c('bad','den',96)
   elif s in ('C1_G35_risk','C1_G100_risk'):c('wrong','den',32)
   elif s in ('C1_G35_sets','C1_G100_sets'):c('inset','n',1,'lo','hi','coverage')
   elif s=='C1b':c('wrong','den',20)
   elif s=='C1c_coverage':c('both','n',6,'lo','hi','fraction')
   elif s in ('C1c','C1d','C1e'):c('bad','den',{'C1c':16,'C1d':24,'C1e':20}[s],'lo','hi','risk')
   elif s in ('EB','EC','ED'):
    m=int(x['M']);c('target','n',m)
    c('bad','den',m,'risk_lo','risk_hi','risk')
   elif s=='E':c('wrong','den',108,'low','high','risk')
 result=[];errors=[]
 for (filename,h,n,m,alpha),vals in cases.items():
  nums,k,y,l,u=np.asarray(vals).T;tail=alpha/(2*m)
  # Lower limit L solves P_L(X >= k) = tail and upper U solves P_U(X <= k) = tail.
  low=np.where(k==0,abs(l),abs(binom.sf(k-1,y,l)-tail))
  high=np.where(k==y,abs(u-1),abs(binom.cdf(k,y,u)-tail))
  err=np.maximum(low,high);j=err.argmax()
  # Near 1 a single representable step can change a tail by more than 1e-10.
  # Check both adjacent floats against the target, keeping raw residuals in the export.
  dl=np.where(k==0,abs(l),np.maximum(0.,np.maximum(binom.sf(k-1,y,np.nextafter(l,0.))-tail,tail-binom.sf(k-1,y,np.nextafter(l,1.)))))
  du=np.where(k==y,abs(1-u),np.maximum(0.,np.maximum(binom.cdf(k,y,np.nextafter(u,1.))-tail,tail-binom.cdf(k,y,np.nextafter(u,0.)))))
  gap=np.maximum(dl,du)
  result.append(dict(source=filename,events=h,denominator=n,items=m,alpha_family=alpha,n_intervals=len(k),tail=tail,
       max_after_float_bracket=gap.max(),max_abs_tail_error=err[j],line_at_max=int(nums[j]),successes=int(k[j]),den=int(y[j]),lower=l[j],upper=u[j]))
  if not np.isfinite(err).all()or gap.max()>1.e-10:errors.append(result[-1])
 for bad in errors:print('mismatch',bad)
 assert result and not errors
 print('input tables',len({d['source']for d in result}),'intervals',sum(d['n_intervals']for d in result),'max abs tail error',max(d['max_abs_tail_error']for d in result))
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path);a=p.parse_args()
 data=audit()
 if a.out:
  with a.out.open('w',encoding='utf-8-sig',newline='')as f:
   w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
