from base import *
from collections import Counter
p=P/'stage_2/S2-04/work'
a=readt(p/'recovery.csv')
cols='scope g j method pool member pre issued gate unique top3 wrong_first member_hat d_hat d L1 online_ms screen_ms in_pool'.split()
q=[{k:r[k] for k in cols} for r in a if r['scope'] in ('primary','strong','healthy')]
print(set(r['scope'] for r in a))
res=[]
for s in ('primary','strong','healthy'):
 methods=sorted(set(r['method'] for r in q if r['scope']==s))
 ref={(r['g'],r['j']):r for r in q if r['scope']==s and r['method']=='closed'}
 for m in methods:
  rows=[r for r in q if r['scope']==s and r['method']==m]
  z=Counter(); shrink=[];wrong=[];shr=[];correct=[];total=0
  for r in rows:
   u=ref[r['g'],r['j']];assert u['pool']==r['pool'] and r['gate']==u['gate']
   pub=r['member_hat']!='';tr=r['member'];hit=tr in r['pool'].split('|')
   first=r['pre'].split('|')[0]==tr
   z['pool']+=hit;z['pre_correct']+=first;z['in_but_not_first']+=hit and not first;z['out']+=not hit
   z['gate_loss_if_first']+=first and not pub
   z['gate']+=int(r['gate']);z['issued_hit']+=int(r['top3'] or 0)
   yes=pub and r['member_hat']==tr
   z['right']+=yes;z['wrong']+=pub and not yes
   z['wrong_out']+=pub and not hit;z['wrong_in']+=pub and hit and not yes
   if pub and not yes:wrong.append(float(r['d_hat']))
   if pub and not yes and u['member_hat']==r['member_hat']:
    dif=float(u['d_hat'])-float(r['d_hat']);shrink.append(dif);shr.append(dif>1e-7)
   if yes:correct.append(abs(float(r['d_hat'])-float(r['d'])))
   total+=float(u['L1'] or 0)-float(r['L1'] or 0)
  avg=lambda y:np.mean(y) if len(y) else ''
  res.append(dict(scope=s,method=m,n=len(rows),**z,wrong_d=avg(wrong),right_mae=avg(correct),wrong_same=len(shr),shrunk=sum(shr),same_shrink_sum=sum(shrink),net_L1_gain_sum=total,L1=avg([float(r['L1']) for r in rows]),cpu_ms=np.median([float(r['online_ms']) for r in rows])))
tab(OUT/'tables/legacy.csv',res)
tab(OUT/'audit/legacy_detail.csv',q)
dump(OUT/'audit/legacy_sources.json',{f:sha(p/f) for f in ('recovery.csv','gradients.csv','directions.csv')})
for r in res:
 if r['scope']=='primary' and r['method'] in ('closed','0a-P5','B11-S5'):print(r)
