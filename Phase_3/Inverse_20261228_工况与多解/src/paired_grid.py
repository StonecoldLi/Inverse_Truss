"""Post-hoc paired contrasts of screening and full fitting on the *same* inputs.
Δ is a difference of marginal binomial probabilities, not an independent-sample contrast.
"""
from core import *
def run():
 ref=rows(T/'B24_rates.csv');pairs=rows(T/'B24_paired.csv');assert len(pairs)==18
 tests=4*len(pairs);tail=.05/(2*tests)
 events=[];estim=[]
 for u in pairs:
  g,p,sc=u['g'],u['p'],u['scenario']
  for t,field,name in [('D','hit','hit'),('H','fa','false')]:
   n=int(u['n_'+t]);dif=[]
   for rule,rel in [('gate','gate_only_'),('full','full_only_')]:
    key=f'B24_G{g}_p{p}_'+rule
    b=pick(ref,key=key,scenario=sc,measure=name);assert int(b['n'])==n
    cond=rel+field;c=int(u[cond]);lo,hi=cp(c,n,tail)
    events.append(dict(g=g,p=p,scenario=sc,measure=cond,n=n,count=c,rate=c/n,lo=lo,hi=hi,M=tests))
    dif.append((c,lo,hi,int(b['count'])))
   a,b=dif;assert a[0]-b[0]==a[3]-b[3] and a[0]+b[0]<=n
   lo=a[1]-b[2];hi=a[2]-b[1]
   estim.append(dict(g=g,p=p,scenario=sc,measure=name,n=n,gate_only=a[0],full_only=b[0],effect=(a[0]-b[0])/n,lo=lo,hi=hi,
                     direction='positive'if lo>0 else'negative'if hi<0 else'uncertain'))
 tab(T/'B24_paired_intervals.csv',events);tab(T/'B24_gain.csv',estim)
 for name in ['hit','false']:
  r=[u for u in estim if u['measure']==name]
  print(name,Counter(u['direction']for u in r),min(u['lo']for u in r))
if __name__=='__main__':run()
