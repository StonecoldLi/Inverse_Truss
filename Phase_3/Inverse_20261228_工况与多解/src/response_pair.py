"""B28 matched differences. Confidence intervals simultaneous across the paired event family only."""
from weak_sim import *
def main():
 p=J(L/'B28.json');base=R/'observed/B28';info=J(K/'B28_动作摘要.json')
 assert digest(L/'B28.json')==info['plan'];checkdir(base,info['actions'])
 rates=rows(T/'B28_rates.csv');pairs=[];audit=[];M=96
 for g in (35,100):
  A,B=[pick(p['designs'],g=g,rule=r)for r in ('independent','assisted')]
  for k in ('stations1','load_nodes1','repeats','r','frame_sd','eta','down_kN','noise_width','budget'):assert A[k]==B[k]
  z=configure(setting(A))
  for sc in p['conditions']:
   w=[npz(base/(d['key']+'_test_'+sc+'.npz'))for d in [A,B]]
   for phase,label in [(1,'joint_H'),(2,'joint_D')]:
    n=p['n'+str(phase)];v=generate(z,n,p['pop'],sc,phase)
    hdr=dict(g=g,scenario=sc,measure=label,n=n)
    result=[]
    for d,pred in zip([A,B],w):
     cond=((pred.FH if phase==1 else pred.FD)==classes(z,v)).all(1)
     right=cond & (~pred.H if phase==1 else pred.D&(pred.ids==v.i[:,None]+1).any(1))
     assert int(pick(rates,key=d['key'],scenario=sc,measure=label)['count'])==right.sum()
     result.append(right)
    old,new=result
    a=int((new&~old).sum());b=int((old&~new).sum());ca=cp(a,n,.05/(2*M));cb=cp(b,n,.05/(2*M))
    lo=ca[0]-cb[1];hi=ca[1]-cb[0]
    pairs.append(dict(**hdr,assisted_only=a,independent_only=b,both=(new&old).sum(),neither=(~new&~old).sum(),
           change=(a-b)/n,lo=lo,hi=hi,sign=int(lo>0)-int(hi<0)))
    for name,k,c in [('assisted_only',a,ca),('independent_only',b,cb)]:
     audit.append(dict(**hdr,event=name,count=k,rate=k/n,lo=c[0],hi=c[1],M=M))
 assert len(audit)==M
 tab(T/'B28_gain.csv',pairs);tab(T/'B28_paired_intervals.csv',audit)
 for g in [35,100]:
  for small in [False,True]:
   print(g,small,Counter(x['sign']for x in pairs if x['g']==g and (x['scenario']in WEAK)==small))
if __name__=='__main__':main()
