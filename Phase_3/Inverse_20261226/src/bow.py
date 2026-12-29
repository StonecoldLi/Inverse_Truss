"""G35 issued-channel diagnostic. Only Z72 and 34 visible midpoints."""
from evaluate import cp
from base import *
from collections import Counter
from streams import rng
import importlib.util
A=P/'stage_2/S2-05/work';B=P/'stage_1/T05b';D=OUT/'runs/bow'
def readIssued():
 def f(path):return [q for q in readt(A/path) if q['layout']=='Z72']
 pre=f('shortlist.csv');req=f('requests.csv');local=f('local.csv')
 assert len(pre)==len(local)==1344
 allowed={(int(q['id']),int(m),int(m==q['fine'])) for q in pre for m in q['pre'].split('|')}
 assert allowed=={(int(q['id']),int(q['member']),int(q['V'])) for q in req if int(q['G'])}
 def grant(k):
  allow={(i,m) for i,m,flag in allowed if k=='G' or flag}
  with np.load(A/(k+'.npz'),allow_pickle=False) as pack:
   lookup={tuple(row):n for n,row in enumerate(pack['keys'])}
   ix=sorted(allow);val=pack['values'][[lookup[j] for j in ix]]
   assert np.isfinite(val).all()
   return dict(zip(ix,val))
 G=grant('G');V=grant('V')
 assert len(G)==4032 and len(V)==1344
 opt={int(q['id']):np.fromstring(q['amp_mm'],sep='|') for q in readt(A/'optical_submission.csv') if q['visible_n']=='34' and q['method']=='mid1' and int(q['valid'])}
 assert len(opt)==1344 and all(len(v)==34 for v in opt.values())
 return pre,{int(q['id']):q for q in local},G,V,opt
def analyze(probe,first,line,raw,T):
 i=first-1
 fit=(line[1]+(line[0]+line[2])/np.sqrt(2))/2
 mag=np.linalg.norm(fit);e=fit/max(mag,1e-9)
 xy=np.array([e[0],-e[0],e[1],-e[1]])
 y=(raw[:,1:]-raw[:,0:1]).mean(0)
 k=(y[:,[0,2]]-y[:,[1,3]])*.5
 avg=y[:,:4].mean(1);meter=y[:,4]
 codes=[int(v) for v in probe.split(',') if v and int(v)>0]
 info=dict(mag=mag,eps_y=k[0,0],eps_z=k[0,1],secondary_y=k[1,0],secondary_z=k[1,1],angle_deg=np.degrees(np.arccos(np.clip(np.max(abs(k@e)/np.maximum(1e-10,np.linalg.norm(k,axis=1))),0,1))))
 kinds=lambda v:('B' if v<6 else 'BM' if v%6 else 'M')
 if len({kinds(v) for v in codes})<2 or mag<.20:return 'R','R',info
 inv=np.array([[2.,-1.],[-1.,2.]])/3  # two differences with common baseline
 def chi(v,sd):return float(v.T@inv@v)/(.19*sd**2)
 scores=[{},{}]
 for h in codes:
  di,ri=divmod(h,6)
  x,q,m,c,F,o=[T[name][i,di,ri,:,1] for name in ('dx_mm','quarter_mm','mid_mm','center_ue','flex_ue','offset')]
  film=(c[:,None]+F[:,None]*xy)/(1-o[:,None]*xy)
  # G-level profile uses the same C06 geometry as the local measurements.
  a0=chi(avg-film.mean(1),5*math.sqrt(.1+.9/4))+chi(meter-x,.02)
  a0+=np.sum((np.array([q[0],m[0],q[0]])-line@e)**2)/.05**2
  cur=k-.5*(film[:,[0,2]]-film[:,[1,3]])
  # Half-differences in two axes include L vs W covariance. Extra variance for the estimated bend direction.
  par=cur@e;orth=cur@np.array([-e[1],e[0]])
  a1=chi(par,5*math.sqrt(.9/2))
  cov=.19*25*.45*np.array([[2.,1.],[1.,2.]])+np.outer(F,F)*.05**2/(2*mag**2)
  a1+=float(orth@np.linalg.solve(cov,orth))
  for j,sc in enumerate([a0,a0+a1]):
   u=kinds(h);scores[j][u]=min(scores[j].get(u,np.inf),sc)
 def decide(s,n):
  order=sorted(s,key=s.get);gap=s[order[1]]-s[order[0]];info['gap'+n]=gap;info['min'+n]=s[order[0]]
  return order[0] if gap>2*np.log(10) else 'R'
 return decide(scores[0],'0'),decide(scores[1],'1'),info
def infer():
 D.mkdir(exist_ok=False)
 pre,local,G,V,opt=readIssued()
 with np.load(B/'profiles.npz',allow_pickle=False) as a:T={k:a[k] for k in ('dx_mm','quarter_mm','mid_mm','center_ue','flex_ue','offset')}
 order=np.array(readj(A/'config.json')['order'][:34])
 rows=[]
 for q in pre:
  i=int(q['id']);v=local[i];j=int(v['first'] or 0);first=int(q['fine']);pt=v['pred']
  assert q['pre']==v['pre'] and int(v['fine'])==first
  p0=p1=pt;info={}
  eligible=bool(int(v['alarm']) and pt=='R' and j>0 and j==first)
  if eligible:
   probes={int(s.split(':')[0]):s.split(':')[2] for s in v['probes'].split('|')}
   p0,p1,info=analyze(probes[j],j,G[i,j],V[i,j],T)
  ids=list(map(int,q['pre'].split('|')));amp=opt[i]/.05
  high=order[np.argsort(-amp,kind='stable')][np.sort(amp)[::-1]>5.]
  new=list(dict.fromkeys(list(high)+ids))[:3]
  rows.append(dict(id=i,alarm=int(v['alarm']),first=j,fine=first,issued=v['top'],original=pt,mean=p0,half=p1,eligible=int(eligible),pre=q['pre'],new='|'.join(map(str,new)),best=float(q['best']),fused=max(float(q['best']),float(amp.max())),**info))
 tab(D/'submission.csv',rows)
 src=[A/k for k in ('shortlist.csv','requests.csv','G.npz','V.npz','local.csv','optical_submission.csv','nominal.npz','calibration.npz','nodekern.py','config.json')]+[B/'profiles.npz']
 dump(D/'receipt.json',dict(code=sha(__file__),submission=sha(D/'submission.csv'),plan=sha(DIR/'plans/03.md'),sources={str(k.relative_to(P)):sha(k) for k in src},G=len(G),V=len(V)))
def calibrate():
 sys.path.insert(0,str(A));import nodekern
 with np.load(A/'nominal.npz') as f:X,b,_=nodekern.make(f,'Z72')
 with np.load(A/'calibration.npz') as f:cal=f['Z72']
 z=rng(701,1);q=rng(701,2);S=[]
 for i in range(100):S.append((z.standard_normal((200,X.shape[1]))@X.T+b).max(1))
 test=np.concatenate(S);a=np.max(q.rayleigh(size=(len(cal),34)),1);h=np.max(q.rayleigh(size=(len(test),34)),1)
 out={}
 for k,c,v in [('Z',cal,test),('fusion',np.maximum(cal,a),np.maximum(test,h))]:
  rank=math.ceil(.96*len(c));tau=np.sort(c)[rank-1];fa=(v>tau).sum()
  out[k]=dict(tau=tau,n=len(v),fa=fa,ci=cp(fa,len(v)))
 dump(D/'cuts.json',out)
def grade():
 assert readj(D/'receipt.json')['submission']==sha(D/'submission.csv')
 cuts=readj(D/'cuts.json')
 y={int(q['id']):q for q in readt(A/'scored.csv') if q['layout']=='Z72' and q['method']=='local'}
 records=[];conf=Counter()
 for v in readt(D/'submission.csv'):
  i=int(v['id']);r=y[i];tr=r['member'];cls=r['mech'];bow=cls in ('B','BM')
  pre=tr in v['pre'].split('|');new=tr in v['new'].split('|')
  orig=v['original'];assert orig==r['pred'] and pre==bool(int(r['prehit'] or 0))
  old=int(v['alarm']);ih=tr in v['issued'].split('|') and bool(old) and cls!='H'
  assert ih==bool(int(r['hit3'] or 0))
  row=dict(id=i,truth=cls,member=tr,pre=int(pre),new=int(new),gain=int(new and not pre),loss=int(pre and not new),old_alarm=old,Z=int(float(v['best'])>cuts['Z']['tau']),fusion=int(float(v['fused'])>cuts['fusion']['tau']),eligible=int(v['eligible']),fine_ok=int(tr==v['fine']),hit=int(ih))
  row.update(Zhit=row['Z']*int(pre),Fhit=row['fusion']*int(new))
  for m in ['original','mean','half']:
   a=v[m];row[m]=a
   row['good_'+m]=int(ih and a==cls);row['bad_'+m]=int(ih and a not in ('R',cls));row['abstain_'+m]=int(ih and a=='R')
   conf[m,cls,a if ih else 'outside']+=1
  records.append(row)
 tab(D/'cases.csv',records);tab(D/'confusion.csv',[dict(rule=k,truth=j,decision=l,n=v) for (k,j,l),v in conf.items()])
 a=[]
 for lab in ('H','M','B','BM','B+BM','M+B+BM'):
  x=[r for r in records if r['truth'] in lab.split('+')]
  e={k:sum(q[k] for q in x) for k in x[0] if k!='id' and isinstance(x[0][k],int)}
  for k in ('Zhit','Fhit','Z','fusion','good_original','good_mean','good_half'):
   e[k+'_lo'],e[k+'_hi']=cp(e[k],len(x))
  a.append(dict(group=lab,n=len(x),**e))
 tab(D/'summary.csv',a);print(a[4])
 assert a[4]['pre']==206 and a[4]['good_original']==109 and a[4]['abstain_original']==97
if __name__=='__main__':infer();calibrate();grade()
