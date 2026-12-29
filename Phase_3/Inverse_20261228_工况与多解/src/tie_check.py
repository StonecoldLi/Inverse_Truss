"""Frozen original tests vs more conservative tie handling on the exact same observations."""
from score import tt,npy,finish,torch,dev,Solver,cat
from sample import *
from design import parse
from channels import templates
from tie_rule import thin
from invert import A_tags
def run_one(d,p):
 tag=d['key'].split('_')[0];n=p['nD'];g=d['g'];pop=p['pop']
 path=R/'observed'/tag/(d['key']+'.npz')
 assert digest(path)==J(K/(tag+'_动作摘要.json'))['actions'][path.name]
 with np.load(path)as f:th=float(f['threshold']);old=f['Dpre'];score=f['Dscore'];lead=f['Dlead']
 if tag in ('A9','A11','A12'):
  m=stage(g);TT=templates(m,d);bb=8192
 else:
  m,s,l,P,axes,sig,r=parse(d);TT=fullT(m,s,l,P,axes,sig,r);bb=batchsize(TT)
 solver=Solver(TT,m.rho,m.w);j,dd=truth(m,n,pop,g)
 def action(Y):
  v,_=solver.logs(tt(Y)@solver.T.T)
  z,idx=map(npy,torch.topk(v,4,sorted=True))
  y=finish(z,idx);new,winner=thin(z,idx)
  return dict(n=new,l=winner,orig=y['pre'],score=y['score'])
 a=cat([action(y)for y in observe(TT,m.rho,n,j,dd,[pop,g,2],bb)])
 err=abs(a['score']-score).max();change=((score>th)!=(a['score']>th)).sum()
 assert err<1.e-5
 hit=(old==(j+1)[:,None]).any(1)&(score>th)
 new=(a['n']==(j+1)[:,None]).any(1)&(a['score']>th)
 s=pick(rows(T/(tag+'.csv')),key=d['key']);assert hit.sum()==int(s['hits']) and th==float(s['threshold'])
 b=metric(int(s['fa']),new.sum(),int(s['nh']),n,p['M'])
 return dict(key=d['key'],g=g,n=n,max_err=err,alarm_change=change,orig_rerank=(old!=a['orig']).any(1).sum(),
    new_rerank=(old!=a['n']).any(1).sum(),unique_old=((lead==j+1)&(score>th)).sum(),unique_new=((a['l']==j+1)&(score>th)).sum(),
    lost=(hit&~new).sum(),gained=(new&~hit).sum(),hits=hit.sum(),hits8=new.sum(),original=s['joint'],lo8=b['lo'],pass8=b['joint'])
if __name__=='__main__':
 st=time.perf_counter();log=[]
 for tag in A_tags:
  p=J(L/(tag+'.json'));group=[]
  for k,d in enumerate(p['designs']):
   r=run_one(d,p);group.append(r)
   if k%10==0:print(dev,r['key'],r['lost'],r['max_err'],round(time.perf_counter()-st,1),flush=True)
  log+=group;tab(K/'并列识别复算.csv',log)
  print(tag,len(group),'lost',sum(i['lost']for i in group),'changed pass',sum(int(i['original'])!=i['pass8']for i in group),flush=True)

