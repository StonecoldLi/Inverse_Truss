"""EC. Paired follow-up experiment on the number of repeated observations per end.
No true location, slip side or severity is passed to accept, which consumes only recorded values.
"""
from local_trial import layout
from local_joint import *
from collections import defaultdict
def config(test=False,register=False):
 path=L/'EC.json'
 modes=[f'R{i}'for i in range(1,9)]
 v=dict(g=[100,35],n=768 if test else 100000,pop=2410 if test else 2411,level=.96,chunk=512,M=96,
     source=digest(L/'EB.json'),protocol=digest(L/'EC.md'),modes=modes,params={k:list(MODES[k])for k in modes})
 if register:
  assert not test and not path.exists()
  dum(path,v)
 if not test:assert J(path)==v
 return v
def stream(z,p,phase):
 t=layout(z,p,phase)
 a,c=[rng(p['pop'],z.g,phase,l)for l in [1,3]]
 for start in range(0,p['n'],p['chunk']):
  ix=slice(start,start+p['chunk']);i=t.i[ix];d=t.d[ix];end=t.end[ix];n=len(i)
  x=d/(1.-z.rho[i]*d)
  y=x[:,None]*z.T[i]+a.standard_normal((n,z.T.shape[1]))
  m=initial(z,y);w=base(z,m,None)
  active=((m.j==i[:,None])[:,:,None] & (end[:,None,None]==np.arange(2)))[:,:,:,None]
  sig=active*x[:,None,None,None]*z.slip[i,None,None,:]
  s=np.zeros_like(sig)
  for r,mode in enumerate(p['modes'],1):
   s+=c.standard_normal(sig.shape)*1.25*np.sqrt(2)
   for k in ([1,2] if phase==2 else [0]):
    yield start,k,mode,y,m,w,s/r+(sig if k==2 else 0.)
def inferall(z,p,phase):
 v=defaultdict(list)
 for start,k,mode,y,m,w,obs in stream(z,p,phase):
  if mode=='R1'and k!=2:v['ask'].append((m.j+1).astype('i2'))
  a=accept(z,m,w,mode,obs)
  for key,val in a.items():
   if key=='score'or (phase!=0 and key in ('member','kind','dhat','strong')):
    v[f'{k}_{mode}_{key}'].append(val)
 return {key:np.concatenate(val)for key,val in v.items()}
def run(p,tag):
 folder=R/'observed'/tag;folder.mkdir(exist_ok=True,parents=True)
 t=time.perf_counter()
 for g in p['g']:
  z=settingEB(g)
  for phase in range(3):
   f=folder/f'G{g}_{phase}.npz'
   if not f.exists():store(f,**inferall(z,p,phase))
   print(g,phase,round(time.perf_counter()-t,2),flush=True)
 v=dict(plan=digest(L/('EC.json'if tag=='EC'else'EC.md')),actions=integrity(folder))
 path=K/(tag+'_动作摘要.json')
 if not path.exists():dum(path,v)
 assert J(path)==v
def metricrow(t,k,j,d,ask,cut,tail):
 n=len(d);alarm=t.score>cut
 right=(t.member==j)&(t.kind==k) if k else np.zeros(n,dtype=bool)
 draw=(ask==j[:,None]).any(1)
 assert not np.any(right&~draw)
 write=alarm&t.strong
 target=(alarm&right)if k else alarm
 hit=int(target.sum());lo,hi=cp(hit,n,tail)
 delta=abs(t.dhat-d)
 bad=write&(~right|(delta>.05));nb=int(bad.sum());den=int(write.sum())if k else n
 low,high=cp(nb,den,tail)if den else(0.,1.)
 good=alarm&right
 x=dict(n=n,threshold=cut,requested=draw.sum()if k else'',alarms=alarm.sum(),target=hit,rate=hit/n,
   lo=lo,hi=hi,meet=int(lo>=.8 if k else hi<=.05),first_correct=((t.member==j)&alarm).sum()if k else'',
   mae_pp=100*delta[good].mean()if good.any()else'',writes=write.sum(),bad=nb,den=den,risk=nb/den if den else'',
   risk_lo=low,risk_hi=high,risk_pass=int(den>0 and high<=.05),wrong_model=(write&~right).sum(),
   large_error=(write&right&(delta>.05)).sum()if k else'')
 return x,target
def grade(p,tag):
 folder=R/'observed'/tag;seal=J(K/(tag+'_动作摘要.json'))
 checkdir(folder,seal['actions']);assert digest(L/('EC.json'if tag=='EC'else'EC.md'))==seal['plan']
 tail=.05/(2*p['M']);out=[];paired=[];rules={}
 for g in p['g']:
  z=settingEB(g);true=layout(z,p,2);previous={}
  cal,H,tests=[vars(npz(folder/f'G{g}_{j}.npz'))for j in range(3)]
  for r,mode in enumerate(p['modes'],1):
   cut=float(np.quantile(cal[f'0_{mode}_score'],p['level'],method='higher'))
   rules[f'{g}_{mode}']=dict(g=g,mode=mode,threshold=cut,cost=r*96)
   for k,form in enumerate(('healthy','body','connection')):
    sample=H if not k else tests;pref=f'{k}_{mode}_'
    t=NS(**{key[len(pref):]:v for key,v in sample.items()if key.startswith(pref)})
    v,target=metricrow(t,k,true.i+1,true.d,sample['ask'],cut,tail)
    out.append(dict(g=g,p=len(z.s),mode=mode,r=r,extra=r*96,form=form,**v,M=p['M']))
    if r>1 and k:
     paired.append(dict(g=g,r=r,form=form,n=p['n'],gain=(~previous[k]&target).sum(),loss=(previous[k]&~target).sum()))
    previous[k]=target
   print(g,r,*[round(q['lo']if j else q['hi'],5)for j,q in enumerate(out[-3:])],all(v['meet']and v['risk_pass']for v in out[-3:]))
 assert len(out)*2==p['M']
 tab(T/f'{tag}.csv',out);tab(T/f'{tag}_paired.csv',paired)
 if tag=='EC':
  path=rule_file('EC_rules.json',True);h=dict(plan=seal['plan'],rules=rules)
  if not path.exists():dum(path,h)
  assert J(path)==h
if __name__=='__main__':
 if '--register'in sys.argv:config(register=True)
 else:
  test='--test'in sys.argv
  p=config(test=test);tag='ECtest'if test else'EC'
  if '--grade'not in sys.argv:run(p,tag)
  grade(p,tag)
