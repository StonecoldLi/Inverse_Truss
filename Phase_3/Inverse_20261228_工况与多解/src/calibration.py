"""Repeated measurements of stable references before planning. All inputs in micrometres.
Assumption for simultaneous limits: independent, identically distributed Gaussian paired
blocks for each channel. Inter-channel independence is not required for these marginal limits.
This script does not assert a load rating or change any inference threshold.
"""
from pathlib import Path
from argparse import ArgumentParser
from collections import defaultdict
import numpy as np
from scipy.stats import chi2,t
import math,csv,json
def read_blocks(path):
 with Path(path).open(encoding='utf-8-sig',newline='')as fp:
  rr=csv.DictReader(fp)
  fields=['channel','block','state','repeat1','value_um','reference_um']
  if rr.fieldnames!=fields:raise ValueError('Required CSV columns in order: '+','.join(fields))
  raw=defaultdict(dict)
  for row in rr:
   c=row['channel'].strip();i=row['block'].strip();q=row['state'].strip();j=int(row['repeat1'])
   z=float(row['value_um'])-float(row['reference_um'])
   if not c or not i or q not in ('healthy','current') or j<1 or not np.isfinite(z) or (i,q,j)in raw[c]:
    raise ValueError('Missing, duplicated or invalid observation in '+repr(row))
   raw[c][i,q,j]=z
 if not raw:raise ValueError('Empty input')
 out={};common=None
 for c,col in raw.items():
  blocks=list(dict.fromkeys(j for j,u,v in col));r=max(j for i,u,j in col)
  if len(blocks)<2 or r<2:raise ValueError('Variance calculations need two or more pairs of blocks and at least two repeats per state.')
  if common is None:common=blocks
  if set(blocks)!=set(common) or len(col)!=len(common)*2*r:raise ValueError('Incomplete frames or unpaired blocks in '+c)
  out[c]=np.array([[[col[i,q,j]for j in range(1,r+1)]for q in ('healthy','current')]for i in common])
 return common,out
def ratio(a,b):return float(a/b)if b>0 else None
def correlation(a,b):
 x=a-a.mean();y=b-b.mean()
 return ratio(x@y,np.linalg.norm(x)*np.linalg.norm(y))
def report(data,sd,eta):
 if not (np.isfinite([sd,eta]).all()and sd>0 and 0<=eta<=1):raise ValueError('Check the assumed sigma and equal-correlation coefficient.')
 blocks,values=data;tail=.05/(4*len(values));deltas={};answer=[]
 for channel,y in values.items():
  n,_,r=y.shape;means=y.mean(2);d=means[:,1]-means[:,0]
  deltas[channel]=d
  sw2=y.var(2,ddof=1).mean()
  # Variance between block averages after removal of each state's mean.
  sb2=means.var(0,ddof=1).mean()
  sig2=sb2+(1.-1./r)*sw2;cov=sb2-sw2/r
  df=n-1;actual=np.std(d,ddof=1);bias=np.mean(d)
  margin=t.isf(tail,df)*actual/math.sqrt(n)
  lo=actual*math.sqrt(df/chi2.isf(tail,df));hi=actual*math.sqrt(df/chi2.ppf(tail,df))
  target=sd*math.sqrt(2*(1+(r-1)*eta)/r)
  findings=[]
  if abs(bias)>margin:findings.append('偏差区间不含零')
  if lo>target:findings.append('配对误差高于假定值')
  elif hi<=target:findings.append('配对误差上限在假定值以内')
  else:findings.append('配对误差区间跨越假定值')
  if sw2==0. or actual==0.:findings.append('零散差，先排查数据重复和量化')
  answer.append(dict(channel=channel,blocks=n,r=r,within_sd_um=math.sqrt(sw2),single_frame_sd_um=math.sqrt(sig2),
     eta_raw=ratio(cov,sig2),pair_sd_um=float(actual),pair_sd_interval_um=[float(lo),float(hi)],target_pair_sd_um=target,
     mean_difference_um=float(bias),bias_interval_um=[float(bias-margin),float(bias+margin)],
     state_average_corr=correlation(means[:,0],means[:,1]),lag1_corr=correlation(d[:-1],d[1:])if n>2 else None,notes=findings))
 names=list(values);mx=0.;arg=None
 # Pairwise empirical dependence is a diagnostic, not a simultaneous hypothesis test.
 for j,a in enumerate(names):
  for b in names[:j]:
   coeff=correlation(deltas[a],deltas[b])
   if coeff is not None and (arg is None or abs(coeff)>abs(mx)):arg=[a,b];mx=coeff
 return dict(assumed_sd_um=sd,assumed_eta=eta,n_channels=len(values),ordered_blocks=blocks,
   max_abs_pair_corr=dict(channels=arg,coefficient=mx)if arg else None,
   scope='相同稳定目标复测。每通道各块间独立正态时，均值与标准差的边际区间经并集校正后同时覆盖至少 95%。通道间、状态间或时间相关须另核对。未检出差异不能认定符合模型。',
   method='去除已知参考量。各状态分开计算块均值方差，W 为块内样本方差均值，B 为块均值样本方差均值。单帧方差估计 B+(1−1/r)W。等相关系数用 (B−W/r) 除以单帧方差，保留负估计。配对标准差直接按各块的当前均值减健康均值求取。',results=answer)
if __name__=='__main__':
 a=ArgumentParser(description=__doc__);a.add_argument('csv');a.add_argument('--sd',type=float,required=True);a.add_argument('--eta',type=float,required=True)
 a.add_argument('--out',type=Path,required=True);p=a.parse_args()
 v=report(read_blocks(p.csv),p.sd,p.eta)
 with p.out.open('x',encoding='utf-8')as f:json.dump(v,f,indent=2,allow_nan=False,ensure_ascii=False)
 print('channels',len(v['results']),'written to',p.out.name)
