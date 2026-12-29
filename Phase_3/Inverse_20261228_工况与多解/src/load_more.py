"""Equal-reading comparison of two more loads versus one additional XYZ station on the short truss."""
from copy import copy
from ccases import *
from multiscore import run,select_station,cat,torch,dev
from cgrade import evaluation
ways=('initial','station','load2','both','all10')
def config(test):
 p=counts();p.update(pop=70 if test else 69,cal={'100':100 if test else 6000},test={'100':160 if test else 12000},ways=list(ways))
 return p
def extended(z,l):
 w=copy(z)
 w.N=np.concatenate((z.N,z.m0.N1[np.asarray(l,dtype=int)].T*10),axis=1)
 w.q=w.N.shape[1]
 return w
def add_loads(z,W,sites,cand,block=128):
 # Choose by dispersion of predictions, never access calibration class or test loads.
 chosen=[]
 for j in range(0,len(sites),block):
  k=slice(j,j+block);val=W['vals'][k];scores=np.exp(val-val[:,0,None]);scores/=scores.sum(1)[:,None]
  ix,p=pseudo(z,z.catalog[W['top'][k]],W['d'][k],z.m0.N1[cand].T*10)
  mat=z.W[ix[:,:,:,None],sites[k][:,None,None,:],:]
  y=np.einsum('biul,biujt->biljt',p,mat)
  mean=np.einsum('bi,biljt->bljt',scores,y)
  gain=np.einsum('bi,biljt->bl',scores,(y-mean[:,None])**2)
  chosen.append(cand[np.argsort(-gain,axis=1,kind='stable')[:,:2]])
 return np.sort(np.concatenate(chosen),axis=1)
def readout(z,t,p,part,sites,loads,initial,station=None):
 # Matrix of supplied readings assembled in load-major order. Independent fresh errors for extra loads.
 n=len(sites);q=loads.shape[1];h=sites.shape[1]*3
 if station is None:y=initial.reshape(n,z.q,-1)
 else:y=np.concatenate((initial.reshape(n,z.q,-1),station.reshape(n,z.q,-1)),axis=2)
 if not q:return y.reshape(n,-1)
 iy,v=pseudo(z,t.I,t.d,z.m0.N1.T*10)
 w=z.W[iy[:,:,None],sites[:,None,:],:]
 c=np.take_along_axis(v,loads[:,None,:],axis=2)
 r=np.einsum('biq,bijd->bqjd',c,w).reshape(n,q,h)
 gen=rng(p['pop'],z.g,int(part=='cal'),10)
 eps=gen.standard_normal((n,q,9))[:,:,:h]
 return np.concatenate((y,r+eps),axis=1).reshape(n,-1)
def fit(z,Y,sites,loads,cut):
 designs=np.c_[sites,loads];h=sites.shape[1]
 choose,rev=np.unique(designs,axis=0,return_inverse=True)
 out=[];ids=[]
 for j,d in enumerate(choose):
  idx=np.flatnonzero(rev.reshape(-1)==j)
  w=extended(z,d[h:]);out.append(run(w,Y[idx],d[:h],cut));ids.append(idx)
 order=np.argsort(np.concatenate(ids))
 return {k:v[order] for k,v in cat(out).items()}
def reference(z,y,sites,loads,I):
 v=np.empty(len(y));h=sites.shape[1]
 unique,rev=np.unique(np.c_[sites,loads],axis=0,return_inverse=True)
 for j,d in enumerate(unique):
  a=np.flatnonzero(rev.reshape(-1)==j);w=extended(z,d[h:])
  w.s=d[:h]
  v[a]=ref_fits(w,y[a],I[a])
 return v
def execute(tag,test=False):
 root=R/'observed'/tag;root.mkdir(exist_ok=True)
 cfg=root/'plan.json' if test else L/'C1b.json';p=config(test)
 if cfg.exists():assert J(cfg)==p
 else:dum(cfg,p)
 start=time.perf_counter();z=basis(frozen(100,'lean'));h=heldout(z)
 cand=np.setdiff1d(np.arange(z.Nsite),np.r_[h.points,z.l])
 assert len(cand)==10 and min(z.m0.limit[cand])>=10.
 print('locked',tag,digest(cfg),dev,cand)
 for part in ('cal','test'):
  t=cases(z,p,part);n=len(t.I)
  initial=observe(z,t,p,part)
  first=np.tile(z.s,(n,1));empty=np.empty((n,0),int)
  cutfile=root/'thresholds.json'
  if part=='test':cuts=J(cutfile)
  else:cuts={}
  for way in ways:
   file=root/f'{part}_{way}.npz'
   if not file.exists():
    s=first if way not in ('both','station')else np.c_[first,loc]
    if way=='all10':l=np.tile(cand,(n,1))
    elif way in ('load2','both'):l=add_loads(z,base if way=='load2' else add,s,cand)
    else:l=empty
    y=readout(z,t,p,part,s,l,initial,station if way in ('station','both')else None)
    o=fit(z,y,s,l,cuts.get(way))
    store(file,sites=s,loads=l,Y=y,**o)
    del y,o
   o=vars(npz(file))
   if way=='initial':
    base={k:o[k]for k in ('top','vals','d')};loc=select_station(z,base);station=observe(z,t,p,part,loc)
   if way=='station':add={k:o[k]for k in ('top','vals','d')}
   if part=='cal':
    true=reference(z,o['Y'],o['sites'],o['loads'],t.I)
    gaps=o['vals'][:,0]-true;assert gaps.min()>-1.e-6
    cuts[way]=[max(0.,float(np.sort(gaps[t.typ==k])[math.ceil((p['cal']['100']+1)*p['coverage'][k])-1]))for k in range(3)]
   print(part,way,n,len(np.unique(np.c_[o['sites'],o['loads']],axis=0)),round(time.perf_counter()-start,1),flush=True)
   del o
  if part=='cal':dum(cutfile,cuts)
 dum(K/(tag+'_动作摘要.json'),dict(config=digest(cfg),actions=integrity(root)))
 return root,cfg

def evaluate(tag,root,cfg):
 ref=J(K/(tag+'_动作摘要.json'));checkdir(root,ref['actions'])
 assert ref['config']==digest(cfg)
 p=J(cfg);z=basis(frozen(100,'lean'));h=heldout(z);t=cases(z,p,'test');cuts=J(root/'thresholds.json')
 out=[];match={};paired=[]
 for way in ways:
  o=vars(npz(root/f'test_{way}.npz'));s=o['sites'];l=o['loads']
  assert not set(l.ravel())&set(np.r_[z.l,h.points])
  assert np.all(s[:,:len(z.s)]==z.s) and np.all(l>=0)
  actual=reference(z,o['Y'],s,l,t.I)
  winner=z.catalog[o['top'][:,0]];q=reference(z,o['Y'],s,l,winner)
  assert np.max(abs(q-o['vals'][:,0]))<1e-6
  inside=o['vals'][:,0]-actual<=np.asarray(cuts[way])[z.card[t.index]]+1.e-8
  actions=evaluation(z,t,o,h)
  for rule in ('best','shared'):
   a=actions[rule]
   if rule=='shared':assert (~a['wrong']|~inside).all()
   for i,label in enumerate(classes):
    mask=t.typ==i;n=int(mask.sum())
    wrote=a['written'][mask].sum();wrong=a['wrong'][mask].sum();total=wrote if i else n
    lo,hi=cp(wrong,total,.05/40) if total and rule=='shared'else('','')
    row=dict(strategy=way,p=s.shape[1],k=z.q+l.shape[1],raw=24*s.shape[1]*(z.q+l.shape[1]),rule=rule,truth=label,
      n=n,wrote=wrote,wrong=wrong,den=total,rate=wrong/total if total else'',lo=lo,hi=hi,exact=a['full'][mask].sum(),recovered=a['full'][mask].mean(),
      coverage=inside[mask].mean(),set_median=np.median(o['size'][mask]),z_um=np.sqrt(a['eu'][mask].mean()),N=np.sqrt(a['en'][mask].mean()))
    out.append(row)
   if rule=='shared':match[way]=a['full']
 for i,c in enumerate(classes):
  mask=t.typ==i
  for a,b in [('station','load2'),('station','both'),('load2','all10')]:
   paired.append(dict(truth=c,before=a,after=b,n=mask.sum(),gain=(mask&~match[a]&match[b]).sum(),loss=(mask&match[a]&~match[b]).sum()))
 tab(T/(tag+'.csv'),out);tab(T/(tag+'_paired.csv'),paired)
 print('verified',len(out),flush=True)
if __name__=='__main__':
 test='test'in sys.argv[1:];tag='CloadTest'if test else'C1b'
 root,cfg=execute(tag,test)
 evaluate(tag,root,cfg)

