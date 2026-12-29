"""Compare the same 384 displacement scalars per station, without comparing unlike precision or support assumptions.
Each trial keeps its original decision. For choosing among grid schemes with attribution, also issue
a common set of intervals with .05/3 per locked batch. No outcome arrays are required here.
"""
from core import *
from collections import defaultdict
import argparse
TAGS=('B24','B25','B26')
FNT=ROOT/'结果'
def identity(v):return int(v['g']),int(v['k']),float(v['eta'])
def across(base,preview=False):
 scores=[];allcases=[];details=[]
 station={x['key']:x for x in rows(base/'B29_schedule.csv')}
 for tag in TAGS:
  if preview and not (base/f'{tag}.csv').is_file():continue
  plan=J(L/(tag+'.json'))
  test=rows(base/f'{tag}.csv');rates=rows(base/f'{tag}_rates.csv')
  M=plan['M'];assert len(test)*24==M==len(rates)
  for u in test:
   d=pick(plan['designs'],key=u['key']);assert tuple(plan['conditions'])==('clean','force','temp','support','all','drift')
   assert all(d[v]==int(u[v]) for v in ('g','p','k','r'))
   assert d['P_kN']==9.95 and d['frame_sd']==1.25 and d['axes']=='XYZ'
   assert set(d['load_nodes1']).isdisjoint(d['stations1']) and d['k']*d['r']==64
   group={}
   for name in ('false','hit','joint_H','joint_D'):
    v=[]
    for sc in plan['conditions']:
     w=pick(rates,key=d['key'],scenario=sc,measure=name)
     count,n=int(w['count']),int(w['n']);assert n==plan['n1'if name in ('joint_H','false')else'n2']
     lo,hi=cp(count,n,.05/(6*M));assert lo<=float(w['lo']) and hi>=float(w['hi'])
     passed=int(hi<=.05 if name=='false'else lo>=(.95 if name=='joint_H'else .80))
     q=dict(key=d['key'],scenario=sc,measure=name,count=count,n=n,rate=count/n,lo=lo,hi=hi,M=M,alpha_batch=.05/3,passed=passed)
     allcases.append(q);v.append(q)
    group[name]=max(v,key=lambda x:x['hi']) if name=='false' else min(v,key=lambda x:x['lo'])
   a,b,c,h=[group[t] for t in ('false','hit','joint_H','joint_D')]
   ok=int(a['passed'] and b['passed']);joint=int(ok and c['passed']and h['passed'])
   assert joint<=int(u['joint6'])<=int(u['all6'])and ok<=int(u['all6'])
   st=station[d['key']]
   assert st['loads']==' '.join(map(str,d['load_nodes1'])) and int(st['k'])==d['k'] and int(st['g'])==d['g']
   if int(u['all6']):assert int(st['necessary'])<=d['p']
   scores.append(dict(given_load_necessary=st['necessary'],given_load_excluded=st['all_excluded'],
    given_load_upper=st['upper'],key=d['key'],g=d['g'],k=d['k'],r=d['r'],eta=d['eta'],p=d['p'],fit=u['rule'],raw=u['raw'],aux=u['aux'],
    batch_pass=u['all6'],batch_joint=u['joint6'],pass6=ok,joint=joint,H_upper=a['hi'],D_lower=b['lo'],joint_H_lower=c['lo'],joint_D_lower=h['lo'],
    H_sc=a['scenario'],D_sc=b['scenario'],joint_H_sc=c['scenario'],joint_D_sc=h['scenario'],schedule=tag))
  print(tag,len(test),sum(t['joint']for t in scores if t['schedule']==tag),'joint (cross-batch)')
 return scores,allcases
def best(seq,valid,rate):
 return min([v for v in seq if str(v[valid])=='1'],key=lambda t:(int(t['p']),-float(t[rate]),t['key']),default=None)
def group(s,p,preview=False,base=FNT):
 bounds=rows(base/'B24_bound.csv')+rows(base/'B25_bound.csv')
 improvement={identity(x):x for x in rows(base/'B29_limits.csv')}if (base/'B29_limits.csv').is_file()else{}
 if not preview:assert len(improvement)==12
 allplans=[v for v in rows(base/'可调用方案索引.csv') if v['target']in ('六工况','网架联合') and int(v['g'])in (25,35,45)
  and float(v['nominal_cap_kN'])==9.95 and float(v['frame_sd_um'])==1.25 and int(v['k'])*int(v['r'])==64
  and float(v['peak_actual_kN'])<=10. and v['axes']=='XYZ'and int(v['common_nodes'])==0]
 rank=defaultdict(list);families=defaultdict(list)
 for z in s:rank[identity(z)].append(z)
 for a in allplans:
  assert int(a['raw'])==384*int(a['p']) and float(a['force_record_sd_pct'])==.05 and float(a['temp_record_sd_K'])==.05 and float(a['support_record_sd_um'])==2.
  families[identity(a)].append(a)
 if not preview:assert {x['key']for x in allplans if x['target']=='网架联合'}=={x['key']for x in s}
 wanted={(g,k,e)for g in (25,35,45)for k in (2,4,8,16,32,64)for e in ((0.,.10)if k!=64 else (0.,))}
 assert len(bounds)==len(wanted)==33 and set(identity(x)for x in bounds)==wanted
 assert set(rank)<=wanted and set(families)<=wanted
 data=[]
 for u in sorted(bounds,key=identity):
  a=identity(u);g,k,e=a;n={25:115,35:72,45:120}[g]
  lim=n-k;lb=int(u['necessary']);ub=float(u['upper']);excluded=lb>lim
  assert int(u['excluded_through'])==lb-1<=lim and ub<.80
  old=lb;bound_source=u['file'];why='assignment'
  if a in improvement:
   r=improvement[a]
   assert int(r['previous_excluded'])==old-1
   lb=int(r['necessary']);excluded=lb>lim;ub=float(r['upper']);why=r['method']
   assert old<=lb and lb-1<=lim and ub<.8 and excluded==bool(int(r['excluded_all']))
   if why!='assignment':bound_source='结果/B29_limits.csv'
  tagged=rank[a];eligible=families[a]
  batch=best(eligible,'meets','R3_lower');bj=best(tagged,'batch_joint','joint_D_lower')
  stricter=best(tagged,'joint','joint_D_lower')
  for b in (batch,bj,stricter):
   if b:assert lb<=int(b['p'])<=lim
  if not preview:assert (old>lim)==bool(not tagged)
  if excluded:assert not (stricter or bj or batch)
  if excluded:message='全部可用站仍排除'
  elif stricter:message='已确定最少站数'if int(stricter['p'])==lb else '有可行上界'
  elif bj:message='仅分批联合检验通过'
  else:message='受检联合方案未通过' if tagged else '待核算'
  q=dict(g=g,k=k,r=int(u['r']),eta=e,n=n,available=lim,aux=k+3+{25:22,35:26,45:4}[g],excluded_through=lb-1,upper=ub,
   all_excluded=int(excluded),necessary=''if excluded else lb,n_local=len(eligible),n_joint=len(tagged),status=message,
   best_local=batch['p']if batch else'',local_key=batch['key']if batch else'',batch_joint=bj['p']if bj else'',batch_key=bj['key']if bj else'',
   joint=stricter['p']if stricter else'',joint_rate_pct=100*stricter['p']/n if stricter else'',raw=stricter['raw']if stricter else'',
   key=stricter['key']if stricter else'',H_upper=stricter['H_upper']if stricter else'',D_lower=stricter['D_lower']if stricter else'',
   joint_H_lower=stricter['joint_H_lower']if stricter else'',joint_D_lower=stricter['joint_D_lower']if stricter else'',bound_file=bound_source,bound_method=why,initial_necessary=old,
   chosen_load_necessary=max(lb,int(stricter['given_load_necessary']))if stricter else'')
  assert all(int(v['aux'])==q['aux'] for v in eligible+tagged)
  data.append(q)
 tab(p/'网架_等读数站数界限.csv',data)
 for g in (25,35,45):
  print('G'+str(g),' '.join(f"{v['k']}/{v['eta']:g}:{v['necessary']}-{v['joint']}" if not v['all_excluded']else f"{v['k']}/{v['eta']:g}:X" for v in data if v['g']==g))
 return data
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--new',type=Path,help='new directory for the three CSV files')
 p.add_argument('--preview',action='store_true')
 v=p.parse_args();folder=v.new or T
 if v.preview:assert v.new
 if v.new:folder.mkdir(parents=True,exist_ok=False)
 s,a=across(FNT,v.preview)
 data=group(s,folder,v.preview)
 tab(folder/'网架_跨批区间.csv',a);tab(folder/'网架_联合指标复核.csv',s)
 print(len(s),len(a),len(data))
if __name__=='__main__':main()
