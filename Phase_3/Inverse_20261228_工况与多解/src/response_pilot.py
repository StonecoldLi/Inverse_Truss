"""Exploration only. Prespecified trial results are recorded separately."""
from weak_sim import *
from response_score import Assisted,torch
def make(g,r=(10,1,2),f=3.68,t=8.,s=4.55,remove=5.5,guard=None):
 d=pick(J(L/'B27.json')['designs'],key=f'B27_G{g}_single')
 d.update(repeats=list(r),cut_F=f,cut_Z=s,cut_T=t,remove=remove,rule='response',test_load='maximum',
   force_sd=.05/math.sqrt(r[0]),temp_sd=.05/math.sqrt(r[1]),support_sd=2./math.sqrt(r[2]),budget=8*r[0]+3*r[1]+(d['budget']-11)*r[2])
 if guard is not None:d.update(guard=guard)
 return d
def test(g,n,pop,r,s,f,t,remove,score=False,valid=True,guard=None):
 d=make(g,r,f,t,s,remove,guard);z=configure(setting(d));o=Assisted(z)
 def run(sc,phase):
  v=generate(z,n,pop,sc,phase);arr=[]
  for j,(Y,B)in enumerate(obs(z,v,pop,phase,768)):
   if valid and not j:
    a=o.preliminary(Y[:1],B[:1])
    b=o.gate.single(Y[0],B[0])
    assert np.allclose(a.statistics,b.statistics) and np.allclose(a.improvement,b.improvement) and np.array_equal(a.tags,b.tags)
   arr.append(o.predict(Y,B)if score else (np.zeros(len(Y)),np.zeros((len(Y),3)),o.preliminary(Y,B).tags))
  raw,pre,flag=(np.concatenate(k)for k in zip(*arr))
  return v,raw,pre,flag
 cut=max(np.quantile(run(sc,0)[1],.961,method='higher')for sc in scenarios)if score else None
 a=[]
 for sc in ALL:
  for phase in (1,2):
   v,x,pred,F=run(sc,phase)
   correct=F==classes(z,v)
   ok=correct.all(1)
   trial=dict(g=g,guard=guard,pop=pop,n=n,qF=r[0],qT=r[1],qZ=r[2],tF=f,tT=t,tZ=s,remove=remove,phase=phase,scenario=sc,
      F=correct[:,0].mean(),T=correct[:,1].mean(),Z=correct[:,2].mean(),all=ok.mean(),cut=cut)
   if score:
    success=x<=cut if phase==1 else (x>cut)&(v.i[:,None]+1==pred).any(1)
    trial.update(single=success.mean(),joint=(ok&success).mean())
   a.append(trial)
  print(g,sc,[(v['phase'],*[round(float(v.get(j,0)),4)for j in ('F','T','Z','all','single','joint')])for v in a[-2:]],flush=True)
 return a
if __name__=='__main__':
 n=int(sys.argv[1]);pop=int(sys.argv[2]);a=[]
 for g in ([int(sys.argv[3])]if int(sys.argv[3])else [35,100]):
  a.extend(test(g,n,pop,[int(sys.argv[4]),1,int(sys.argv[5])],float(sys.argv[6]),float(sys.argv[7]),float(sys.argv[8]),float(sys.argv[9]),'--score'in sys.argv,guard=float(sys.argv[10])if len(sys.argv)>10 and sys.argv[10]!='--score'else None))
 tab(K/('B28_辅助试算_'+str(pop)+'.csv'),a)
