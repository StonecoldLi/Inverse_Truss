from bowscore import *
from bowcases import forms,config,case_data,raw,basis,frozen
from score import cat,cut96
choices=[3,12,24,48,96,168,252,336]
methods=['U','three4']+[f's{n}'for n in choices]+['r48','r168','wide','confirm','full']
def conf():
 p=config(False)
 p.update(pop=76,ncal=30000,nH=30000,nD=15000,batch=64,M=len(methods)*4,modes=methods)
 return p
def membership(y,fixed):
 order=torch.argsort(y,1,descending=True)
 rank=torch.argsort(order,1)
 return rank,tt(np.argsort(fixed)).long()[None,:]
def geoterm(f,G,sd):
 value=torch.linalg.vector_norm(tt(G),dim=2)
 return B0(value[:,:,None]*(f.G[None]/sd**2))-.5*(f.G[None]/sd)**2
def class_l(f,u):
 return torch.stack([torch.logsumexp(u[:,:,f.ids[k]],2)for k in (1,2,3)],dim=2)
def decide(table,J=None):
 if J is None:
  J=torch.topk(torch.logsumexp(table,2),3,dim=1).indices
  table=table[torch.arange(len(J),device=dev)[:,None],J]
 best,j=table.flatten(1).max(1)
 rod=torch.gather(J,1,(j//3)[:,None])[:,0]
 return dict(score=npy(best),form=npy(1+j%3).astype(np.int8),rod=npy(rod).astype(np.int16),short=npy(J).astype(np.int16))
def analyze(f,y,sv,request,precise,order):
 p=f.p;b=len(y)
 ix=torch.arange(b,device=dev)[:,None]
 base=(tt(y)@f.T.T).reshape(b,f.m,-1)+f.pr
 l0=class_l(f,base);u=decide(l0);ans={'U':u}
 J=tt(u['short']).long()
 g,e=request(u['short'])
 mu,half,_,_=f.local(J,g,e,p['sgeo'])
 ans['three4']=decide(class_l(f,base[ix,J]+mu+half),J)
 risk=torch.logsumexp(l0[:,:,1:],2)
 ranks,rnd=membership(risk,order)
 geo=geoterm(f,precise,p['sgeo'])
 l1=class_l(f,base+geo[:,:,f.gix])
 for m in methods:
  if m[0]in ('s','r') and m[1:].isdigit():
   k=int(m[1:]);mask=(rnd if m[0]=='r'else ranks)<k
   ans[m]=decide(torch.where(mask[:,:,None],l1,l0))
 w=geoterm(f,sv,p['swide'])
 ans['wide']=decide(class_l(f,base+w[:,:,f.gix]))
 jj=ans['wide']['short'];J=tt(jj).long()
 _,e=request(jj)
 dual=1/math.sqrt(1/p['swide']**2+1/p['sgeo']**2)
 avg=(sv[np.arange(b)[:,None],jj]/p['swide']**2+precise[np.arange(b)[:,None],jj]/p['sgeo']**2)*dual**2
 mu,_,gg,both=f.local(J,avg,e,dual)
 ans['confirm']=decide(class_l(f,base[ix,J]+gg),J)
 ans['full']=decide(class_l(f,base[ix,J]+mu+both),J)
 return {m+'_'+k:v for m,d in ans.items()for k,v in d.items()}
def part(z,lib,f,p,stage,order):
 t=case_data(z,lib,p,stage);start=time.perf_counter();rows=[]
 for i in range(0,len(t.i),p['batch']):
  b=min(len(t.i),i+p['batch']);sl=slice(i,b)
  y,sv,req=raw(z,lib,t,p,stage,i,b)
  # Additional virtual readings made available only on indices selected by the observation rule.
  fine=rng(p['pop'],z.g,stage,6,i).standard_normal((b-i,z.m,2))*p['sgeo']
  true=t.i[sl];r=lib.r[t.c[sl]]
  fine[np.arange(len(true)),true,:]+=t.dir[sl]*((r*z.L[true]*1.e3)[:,None])
  o=analyze(f,y,sv,req,fine,order)
  if stage==0:o={k:v for k,v in o.items() if k.endswith('_score')}
  rows.append(o)
  if i%(p['batch']*200)==0:print(stage,i,len(t.i),round(time.perf_counter()-start,2),flush=True)
 return cat(rows)
def run_survey():
 cfg=L/'C2b.json';p=conf();folder=R/'observed/C2b';folder.mkdir(exist_ok=True)
 if cfg.exists():assert p==J(cfg)
 else:dum(cfg,p)
 checkdir(R/'beam',p['tables'])
 z=basis(frozen(35,'lean'));f=Bow(z,npz(R/'beam/design.npz'),p)
 lib=npz(R/'beam/cases.npz')
 order=rng(p['pop'],35,90).permutation(z.m)
 dum(T/'C2b_random_order1.json',order+1)
 for stage in (0,1):
  path=folder/f'pred{stage}.npz'
  if not path.exists():
   a=part(z,lib,f,p,stage,order);store(path,**a)
  if stage==0:
   a=vars(npz(path));threshold={m:cut96(a[m+'_score'])for m in methods}
   dum(folder/'cuts.json',threshold)
 dum(K/'C2b_动作摘要.json',dict(plan=digest(cfg),actions=integrity(folder)))
def grade():
 cfg=L/'C2b.json';p=J(cfg);folder=R/'observed/C2b'
 seal=J(K/'C2b_动作摘要.json');assert seal['plan']==digest(cfg)
 checkdir(folder,seal['actions']);z=basis(frozen(35,'lean'))
 t=case_data(z,npz(R/'beam/cases.npz'),p,1);o=vars(npz(folder/'pred1.npz'))
 lim=J(folder/'cuts.json');rows=[]
 for mode in methods:
  cost={'U':0,'three4':96,'wide':672,'confirm':678,'full':774}
  read=cost[mode]if mode in cost else 2*int(mode[1:])
  score=o[mode+'_score'];assert np.isfinite(score).all()
  alarm=score>lim[mode];correct=alarm&(t.i==o[mode+'_rod'])&(t.kind==o[mode+'_form'])
  inside=(o[mode+'_short']==t.i[:,None]).any(1)
  for j,y in enumerate(forms):
   v=t.kind==j;n=v.sum();target=((correct if j else alarm)&v).sum()
   lo,hi=cp(target,n,.05/(2*p['M']))
   rows.append(dict(mode=mode,added=read,truth=y,n=n,threshold=lim[mode],alarm=alarm[v].sum(),
        entered=inside[v].sum() if j else '',target=target,rate=target/n,lo=lo,hi=hi,pass_target=int(lo>=.8 if j else hi<=.05)))
 tab(T/'C2b.csv',rows)
 print('table sealed',len(rows))
if __name__=='__main__':run_survey();grade()

