"""Freeze prospective layouts -> simulate and infer -> seal actions -> score against truth.
CLI modes in reproduce.py. All identity fields in design files are 1 based."""
from core import *
from design import *
from score import Solver,cut96,test,cat,dev
from sample import *
def layout(d):
 return {k:d[k] for k in ['g','P_kN','load_nodes1','down_kN','stations1','axes','sigma','r','k','p','n','scalar_reads']}
def name(d):
 return dict(g=d['g'],P=d['P_kN'],sigma=d['sigma'],axes=d['axes'],k=d['k'],r=d['r'],p=d['p'],n=d['n'],channels=len(d['axes'])*d['p'],raw=d['scalar_reads'],overlap=len(set(d['stations1'])&set(d['load_nodes1'])),peak=max(d['down_kN']),floor=min(d['down_kN']))
def manifest(tag):return L/f'{tag}.json'
def freeze(tag,pop,ncal,nH,nD,designs):
 assert not manifest(tag).exists()
 records=[dict(key=f'{tag}_{i+1:03}',compare=cmp,origin=origin,**layout(d))for i,(cmp,origin,d) in enumerate(designs)]
 for z in records:
  m,s,l,P,axes,sd,r=parse(z);c=Design(m,P,sd,axes,r,len(l))
  assert layout(c.asdict(s,l))==layout(z)
  assert min(z['down_kN'])>0 and len(l)==z['k']
 plan=dict(tag=tag,pop=pop,ncal=ncal,nH=nH,nD=nD,M=2*len(records),tail=.05/(4*len(records)),quantile=.96,method='higher',alpha=.05,R3=.80,designs=records)
 dum(manifest(tag),plan)
 print('locked',tag,len(records),'rates',plan['M'],digest(manifest(tag)))
def lockMin():
 from pilot import stem
 m=stage(100);z=Design(m,10.,1.25,'XYZ')
 enum=J(R/'enum/pilot.json');sep=[d for d in enum['trials'] if d['pop']==14 and not set(d['stations1'])&set(d['load_nodes1'])]
 dis=max(sep,key=lambda x:x['r3'])
 s=J(T/'enum_G100_P10_s1.25_XYZ_p1.json');s0,l0=indices(m,s)
 def pickmain(a,sd=1.25):return J(R/'pilot'/(stem(10,sd,a,100)+'.json'))['main']
 cases=[('one','max_bound',z.asdict(s0,l0)),('two','pilot_enum',enum['main']),('disjoint','pilot_disjoint',dis),
        ('three','pilot',pickmain('XYZ')),('sixZ','pilot',pickmain('Z')),('sigma5','pilot',pickmain('XYZ',5.))]
 freeze('Amin',21,500000,500000,500000,cases)
def getfolder(tag):
 f=R/'observed'/tag;f.mkdir(exist_ok=True,parents=True);return f
def infer_one(d,plan,folder):
 m,s,l,P,axes,sig,r=parse(d);g=d['g'];pop=plan['pop']
 TT=fullT(m,s,l,P,axes,sig,r);bb=batchsize(TT)
 solver=Solver(TT,m.rho,m.w)
 # Noise and damage streams are independent; common random numbers across designs of same family on each g.
 j,dd=truth(m,plan['nD'],pop,g)
 def calc(idx,n,j=None,dd=None,detail=0):
  h=hashlib.sha256();out=[]
  for Y in observe(TT,m.rho,n,j,dd,[pop,g,idx],bb):
   h.update(memoryview(Y).cast('B'))
   out.append(solver.solve(Y,detail=detail))
  return cat(out),h.hexdigest()
 cal,h0=calc(0,plan['ncal']);threshold=cut96(cal['score'])
 H,h1=calc(1,plan['nH']);D,h2=calc(2,plan['nD'],j,dd,1)
 ans=dict(cal=cal['score'],threshold=threshold,y_sha=np.array([h0,h1,h2]),Hscore=H['score'],Hlead=H['lead'],Dscore=D['score'],Dpre=D['pre'],Dlead=D['lead'],Ddhat=D['dhat'],Dprob=D['prob'][:,0])
 # Decision file contains no labels. Independent grade reconstructs labels only after file sealing.
 return store(folder/(d['key']+'.npz'),**ans)
def score_family(tag):
 f=getfolder(tag);p=J(manifest(tag));hs={}
 print('scoring',tag,dev,digest(manifest(tag)))
 for z in p['designs']:
  file=f/(z['key']+'.npz');t0=time.perf_counter()
  audit=f/(z['key']+'.sha')
  if not file.exists():
   h=infer_one(z,p,f)
   audit.write_text(h+' '+digest(manifest(tag)),encoding='ascii')
   print(z['key'],z['g'],z['compare'],z['p'],round(time.perf_counter()-t0,2),flush=True)
  h1,h2=read(audit).split()
  assert h1==digest(file) and h2==digest(manifest(tag))
  hs[file.name]=h1
 dum(K/(tag+'_动作摘要.json'),dict(inputs=digest(manifest(tag)),actions=hs))
def grade(tag):
 f=getfolder(tag);p=J(manifest(tag));ref=J(K/(tag+'_动作摘要.json'));assert ref['inputs']==digest(manifest(tag))
 out=[];split=[];paired=[];states={}
 for z in p['designs']:
  file=f/(z['key']+'.npz')
  assert digest(file)==ref['actions'][file.name]
  a=npz(file);g=z['g'];q=a.threshold.item()
  assert all(np.isfinite(arr).all() for arr in (a.cal,a.Hscore,a.Dscore,a.Ddhat,a.Dprob))
  assert q==cut96(a.cal) and [len(a.cal),len(a.Hscore),len(a.Dscore)]==[p['ncal'],p['nH'],p['nD']]
  m=base_model(g);m.w=weight(m.role)
  i,d=truth(m,p['nD'],p['pop'],g)
  fa=(a.Hscore>q);alarm=a.Dscore>q;hits=alarm&(a.Dpre==i[:,None]+1).any(1);first=alarm&(a.Dlead==i+1)
  assert np.all(~first|hits)
  row=dict(key=z['key'],compare=z['compare'],origin=z['origin'],**name(z),threshold=q,**metric(fa.sum(),hits.sum(),len(fa),len(hits),p['M']),alarmD=alarm.mean(),first=first.mean(),d_mae_true1=(100*abs(d[first]-a.Ddhat[first])).mean()if first.any()else '',pid=p['pop'])
  out.append(row)
  for role in [*np.unique(m.role),'d10_15','d15_20','d20_25']:
   ok=(d<.15) if role=='d10_15'else ((d>=.15)&(d<.20)) if role=='d15_20'else d>=.20 if role=='d20_25'else m.role[i]==role
   split.append(dict(key=z['key'],group=role,n=ok.sum(),alarm=alarm[ok].sum(),hits=hits[ok].sum(),R3=hits[ok].mean(),first=first[ok].sum()))
  if z['compare'].startswith('vs') or tag=='Amin':
   if g in states:
    for key,(h0,h1) in states[g].items():
     if tag=='Amin' or h0['compare'].startswith('vs'):
      gain=(hits&~h1).sum();loss=(h1&~hits).sum()
      paired.append(dict(g=g,key_before=key,key_after=z['key'],gain=gain,loss=loss,n=len(hits),delta=(gain-loss)/len(hits)))
   states.setdefault(g,{})[z['key']]=(row,hits)
 tab(T/(tag+'.csv'),out);tab(T/(tag+'_groups.csv'),split)
 if paired:tab(T/(tag+'_paired.csv'),paired)
 print(tag,'pass',sum(x['joint']for x in out),'of',len(out))
if __name__=='__main__':
 for action in sys.argv[1:]:
  if action=='lockMin':lockMin();continue
  a,t=action.split(':');{'infer':score_family,'grade':grade}[a](t)

