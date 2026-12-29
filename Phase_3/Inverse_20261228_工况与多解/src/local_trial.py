"""EB data generation, sealing and scoring. local_joint consumes only measured values and a nominal model."""
from local_joint import *
from collections import defaultdict
def config(test):
 source=L/'EB.md';file=L/'EB.json'
 m=['U','E','A','B','C','D','F']
 q=dict(pop=2400 if test else 2401,n=256 if test else 30000,chunk=256,g=[100,35],
   level=.96,protocol=digest(source),source=digest(L/'B5.json'),modes=m,params={i:list(MODES[i])for i in m},M=84,
   auxiliary='known mechanical loading, no temperature or support changes')
 if not test:
  assert file.is_file() and J(file)==q
 return q
def register():
 q=config(True);q.update(n=30000,pop=2401)
 file=L/'EB.json'
 if not file.is_file():dum(file,q)
 assert J(file)==q
def layout(z,p,part):
 gen=rng(p['pop'],z.g,part,0);n=p['n']
 m=gen.choice(z.m,n,p=z.w);d=gen.uniform(.10,.25,n);end=gen.integers(2,size=n)
 if part!=2:d[:]=0.
 return NS(i=m,d=d,end=end)
def generate(z,p,part):
 t=layout(z,p,part);n=p['n']
 a,b,c=[rng(p['pop'],z.g,part,j)for j in [1,2,3]]
 for start in range(0,n,p['chunk']):
  ix=slice(start,start+p['chunk']);i=t.i[ix];d=t.d[ix];e=t.end[ix];h=len(i)
  scale=d/(1-z.rho[i]*d)
  # Both forms have identical global response and trigger identical requests.
  y=scale[:,None]*z.T[i]+a.standard_normal((h,z.T.shape[1]))
  m=initial(z,y);j=m.j
  strain=scale[:,None,None]*z.N[i,None,:]*z.strain_map[j][:,:,None]
  axial=z.H[j,i[:,None]][:,:,None]*strain+2.5*b.standard_normal((h,3,8))
  act=(j==i[:,None])[:,:,None]
  eps1=axial;eps2=axial-act*strain
  signal=act[:,:,None,:]*(np.arange(2)[None,None,:,None]==e[:,None,None,None])*scale[:,None,None,None]*z.slip[i,None,None,:]
  n1,n2=c.standard_normal((2,h,3,2,8))
  s1=n1*(1.25*math.sqrt(.5));s2=(n1+n2)*(1.25/math.sqrt(8))
  for kind in ([0]if part!=2 else[1,2]):
   eps=eps2 if kind==2 else eps1
   shift=signal if kind==2 else 0.
   obs=dict(B=s1+shift,C=s2+shift,D=4*s1+shift)
   obs['A']=obs['C'][:,:,:1,:];obs['F']=obs['B']
   yield start,kind,y,m,eps,obs
def inferall(z,p,part):
 outputs=defaultdict(list)
 for _,kind,y,m,E,U in generate(z,p,part):
  b=base(z,m,None);e=base(z,m,E)
  outputs[f'ask_{kind}'].append((m.j+1).astype('i2'))
  for mode in p['modes']:
   item=accept(z,m,(e if MODES[mode][0]else b),mode,U.get(mode))
   if mode=='U':assert (item['kind']==0).all()
   for k,v in item.items():
    if part!=0 or k=='score':outputs[f'{kind}_{mode}_{k}'].append(v)
 out={k:np.concatenate(v)for k,v in outputs.items()}
 if part==2:assert np.array_equal(out['ask_1'],out['ask_2'])
 return out
def run(test):
 p=config(test);tag='EBtest'if test else'EB'
 path=R/'observed'/tag;path.mkdir(exist_ok=True,parents=True)
 t=time.perf_counter()
 for g in p['g']:
  z=settingEB(g)
  for phase in range(3):
   f=path/f'G{g}_{phase}.npz'
   if not f.is_file():store(f,**inferall(z,p,phase))
   print(g,phase,round(time.perf_counter()-t,2),flush=True)
 h=dict(plan=digest(L/('EB.md' if test else'EB.json')),actions=integrity(path))
 seal=K/(tag+'_动作摘要.json')
 if not seal.exists():dum(seal,h)
 else:assert J(seal)==h
def grade(test):
 p=config(test);tag='EBtest' if test else'EB'
 path=R/'observed'/tag;seal=J(K/(tag+'_动作摘要.json'))
 checkdir(path,seal['actions']);assert digest(L/('EB.md' if test else'EB.json'))==seal['plan']
 tail=.05/(2*p['M']);rows0=[];pairs=[];rules={}
 for g in p['g']:
  z=settingEB(g);n=p['n'];labels=layout(z,p,2)
  cal,H,D0=[vars(npz(path/f'G{g}_{j}.npz'))for j in range(3)]
  for mode in p['modes']:
   cut=float(np.quantile(cal['0_'+mode+'_score'],p['level'],method='higher'))
   raw=int(2*8*3*(MODES[mode][0]*8+MODES[mode][1]*MODES[mode][2]))
   rules[f'{g}_{mode}']=dict(g=g,mode=mode,threshold=cut,cost=raw)
   for k,form in enumerate(('healthy','body','connection')):
    data=H if k==0 else D0;j=labels.i+1;d=labels.d
    t=NS(**{name[len(mode)+3:]:v for name,v in data.items()if name.startswith(f'{k}_{mode}_')})
    alarm=t.score>cut;draw=(data[f'ask_{k}']==j[:,None]).any(1)
    right=(t.member==j) & (t.kind==k) if k else np.zeros(n,dtype=bool)
    assert not ((~draw)&right).any()
    emit=alarm&t.strong
    target=alarm&right if k else alarm
    hit=int(target.sum());lo,hi=cp(hit,n,tail)
    delta=abs(t.dhat-d)
    bad=emit&(~right|(delta>.05));nb=int(bad.sum())
    den=int(emit.sum()) if k else n
    low,high=cp(nb,den,tail)if den else (0.,1.)
    good=alarm&right
    rows0.append(dict(g=g,p=len(z.s),mode=mode,extra=raw,form=form,n=n,threshold=cut,
      requested=draw.sum()if k else'',alarms=alarm.sum(),target=hit,rate=hit/n,lo=lo,hi=hi,meet=int(lo>=.8 if k else hi<=.05),
      first_correct=((t.member==j)&alarm).sum()if k else'',mae_pp=100*delta[good].mean()if good.any()else'',
      writes=emit.sum(),bad=nb,den=den,risk=nb/den if den else'',risk_lo=low,risk_hi=high,risk_pass=int(den>0 and high<=.05),
      wrong_model=(emit&~right).sum(),large_error=(emit&right&(delta>.05)).sum()if k else'',M=p['M']))
    if k:
     if mode=='E':
      if k==1:bench={}
      bench[k]=target.copy()
     if mode not in ('U','E'):
      for end in (0,1):
       use=labels.end==end
       pairs.append(dict(g=g,mode=mode,form=form,end=end,n=use.sum(),hits=(target&use).sum(),gain=(use&target&~bench[k]).sum(),loss=(use&bench[k]&~target).sum()))
   print(g,mode,' '.join('%.4f'%r['rate'] for r in rows0[-3:]),[int(r['writes']) for r in rows0[-3:]],flush=True)
 assert 2*len(rows0)==p['M']
 tab(T/f'{tag}.csv',rows0);tab(T/f'{tag}_paired.csv',pairs)
 if not test:
  file=rule_file('EB_rules.json',True)
  x=dict(plan=seal['plan'],rules=rules)
  if not file.exists():dum(file,x)
  else:assert J(file)==x
if __name__=='__main__':
 if '--register'in sys.argv:register()
 else:
  test='--test'in sys.argv
  if '--grade'not in sys.argv:run(test)
  grade(test)
