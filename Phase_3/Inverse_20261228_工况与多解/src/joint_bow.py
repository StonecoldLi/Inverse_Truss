"""C2c. Nested measurements, likelihood over all locations and mechanisms, calibrated singleton repair."""
from core import *
from bowcases import config as baseline,case_data,forms,basis,frozen,heldout,forecast
from score import torch,tt,npy,dev,cut96,cat
from scipy.special import i0e
from bowscore import B0
def plan(quick):
 p=baseline()
 p.update(pop=80 if quick else 79,ncal=30000 if not quick else 500,ncalD=6000 if not quick else 160,
    nH=30000 if not quick else 500,nD=16000 if not quick else 180,ps=[10,12,15,18]if not quick else[12],
    hs=[48,72,96,120,144,168,192],batch=64,modes=['position_and_mechanism'],coverage=[.99,.975,.975,.975],M=224)
 return p
def latent(z,a,p,part):
 tmp=dict(p)
 if part==2:tmp.update(nH=p['ncal'],nD=p['ncalD'])
 return case_data(z,a,tmp,part)
def sensor(z,a,p,t,part,s,b):
 # Independent streams, shared across station prefixes. No response at the three held-out loads.
 no=rng(p['pop'],35,part,19);ng=rng(p['pop'],35,part,20)
 for j in range(0,len(t.i),b):
  h=slice(j,j+b);i=t.i[h];c=t.c[h];n=len(i)
  W=z.W[:,z.s[:s]].reshape(z.m,-1)
  x=a.X[c,i,:z.q]
  y=(x[:,:,None]*W[i,None,:])+no.standard_normal((n,z.q,len(z.s)*3))[:,:,:s*3]
  fine=ng.standard_normal((n,z.m,2))*p['sgeo']
  fine[np.arange(n),i]+=t.dir[h]*(a.r[c]*z.L[i]*1.e3)[:,None]
  yield y,fine,h
class Scorer:
 def __init__(self,z,b,p,s):
  assert np.all(np.bincount(b.kind)[1:]==[7,13,91])
  self.z=z;self.s=s;self.p=p
  self.W=tt(z.W[:,z.s[:s]].reshape(z.m,-1))
  self.ind=[tt(np.flatnonzero(b.kind==i)-1).long()for i in (1,2,3)]
  self.X=tt(np.ascontiguousarray(b.X[1:,:,:z.q].transpose(1,2,0)))
  self.s0=tt(np.log(z.w[:,None]/(3*np.bincount(b.kind)[b.kind[1:]][None,:])))-.5*(self.X**2).sum(1)*(self.W**2).sum(1)[:,None]
  r,it=np.unique(b.r[1:],return_inverse=True)
  self.amp=tt(z.L[:,None]*1.e3*r);self.shape=tt(it.ravel()).long()
 def collapse(self,x):
  scores=[];points=[]
  for ix in self.ind:
   y=x[:,:,ix];val,idx=y.max(2)
   scores.append(val+torch.log(torch.exp(y-val[:,:,None]).sum(2)))
   points.append(ix[idx]+1)
  return torch.stack(scores,2),torch.stack(points,2)
 def predict(self,y,fine):
  m=self.z.m;size=len(y);p=self.p
  V=(tt(y).reshape(-1,self.s*3)@self.W.T).reshape(size,self.z.q,m)
  ll=self.s0+(V.permute(2,0,1)@self.X).transpose(0,1)
  a,ia=self.collapse(ll)
  benefit=torch.logsumexp(a[:,:,1:],2)
  rank=benefit.argsort(dim=1,descending=True).argsort(dim=1)
  # Virtual geometry is read only on the chosen subset for that h. Remaining likelihood is unchanged.
  r=torch.linalg.vector_norm(tt(fine),dim=2)
  sig=p['sgeo']
  g=B0((r[:,:,None]/sig**2)*self.amp)-.5*(self.amp/sig)**2
  aa,ib=self.collapse(ll+g[:,:,self.shape])
  val=[];rod=[];point=[]
  for h in p['hs']:
   choose=rank[:,:,None]<h
   current=torch.where(choose,aa,a)
   loc=torch.where(choose,ib,ia)
   v,j=torch.topk(current,2,dim=1)
   val.append(v.transpose(1,2));rod.append(j.transpose(1,2));point.append(torch.gather(loc,1,j).transpose(1,2))
  return dict(val=npy(torch.stack(val,1)),rod=npy(torch.stack(rod,1)).astype(np.int16),
    point=npy(torch.stack(point,1)).astype(np.int16),rank=npy(rank).astype(np.int16))
def references(z,b,p,s,y,g,h,i,L,rank):
 # Standalone true-label scorer, called only after all ranks and proposals are frozen.
 label=np.maximum(1,L)
 v=z.W[:,z.s[:s]].reshape(z.m,-1)[i]
 X=b.X[1:,i,:z.q].transpose(1,0,2)
 dot=np.einsum('bqp,bp->bq',y,v)
 ll=np.einsum('bkq,bq->bk',X,dot)-.5*(X*X).sum(2)*(v*v).sum(1)[:,None]
 ll+=np.log(z.w[i,None]/(3*np.bincount(b.kind)[b.kind[1:]])[None,:])
 ll[b.kind[1:][None]!=label[:,None]]=-np.inf
 amp=b.r[None,1:]*z.L[i,None]*1.e3;sig=p['sgeo']
 prod=amp*np.linalg.norm(g[np.arange(len(i)),i],axis=1)[:,None]/sig**2
 ff=ll+np.log(i0e(prod))+prod-.5*(amp/sig)**2
 v0=logsumexp(ll,1);v1=logsumexp(ff,1)
 hit=rank[np.arange(len(i)),i,None]<np.array(p['hs'])[None,:]
 return np.where(L[:,None]==0,0.,np.where(hit,v1[:,None],v0[:,None]))
def score(p,z,b,a,s,part,folder):
 f=Scorer(z,b,p,s);t=latent(z,a,p,part)
 file=folder/f'p{s}_part{part}.npz'
 if not file.exists():
  st=time.perf_counter();out=[]
  for y,g,h in sensor(z,a,p,t,part,s,p['batch']):
   out.append(f.predict(y,g))
   if h.start%(p['batch']*300)==0:print(s,part,h.start,len(t.i),round(time.perf_counter()-st,2),flush=True)
  data=cat(out);del out
  assert np.isfinite(data['val']).all()
  store(file,**data);del data
 return file

def assessed(p,z,b,a,s,part,file):
 o=vars(npz(file));t=latent(z,a,p,part)
 v=[]
 for y,g,h in sensor(z,a,p,t,part,s,512):
  v.append(references(z,b,p,s,y,g,h,t.i[h],t.kind[h],o['rank'][h]))
 ref=np.concatenate(v)
 v1=o['val'][:,:,:,0];best=v1.max(2)
 n=len(t.i);j=np.arange(n)[:,None];m=np.arange(len(p['hs']))[None,:]
 cls=v1.argmax(2)
 rod=o['rod'][j,m,cls,0];point=o['point'][j,m,cls,0]
 gap=np.maximum(0,best)-ref
 assert np.min(gap)>-1e-5
 assert (b.kind[point]==cls+1).all()
 return NS(t=t,raw=o['val'],best=best,cls=cls+1,rod=rod,point=point,gap=gap)
def calibrate(p,z,b,a,s,path):
 o=assessed(p,z,b,a,s,2,path)
 tau=np.quantile(o.best[o.t.kind==0],.96,axis=0,method='higher')
 cuts=[]
 for k,prob in enumerate(p['coverage']):
  v=o.gap[o.t.kind==k]
  cuts.append(np.maximum(0,np.sort(v,axis=0)[math.ceil(prob*(len(v)+1))-1]))
 return dict(limit=tau,cut=np.stack(cuts,1),sha=digest(path))
def verify(p,z,b,a,s,path,record):
 o=assessed(p,z,b,a,s,1,path);t=o.t;h=heldout(z)
 tau=np.array(record['limit']);q=np.array(record['cut'])
 out=[]
 for j,hh in enumerate(p['hs']):
  best=o.best[:,j];val=o.raw[:,j]
  alarm=best>tau[j];k=o.cls[:,j];i=o.rod[:,j];point=o.point[:,j]
  correct=(i==t.i)&(k==t.kind)
  val0=np.maximum(0,best)
  # At most two retained scores per type are needed to decide uniqueness.
  contender=(val0[:,None,None]-val<=q[j,1:,None]+1.e-8)
  update=(val0>q[j,0]+1.e-8)&(contender.sum((1,2))==1)
  assert (~update|alarm).all()
  included=o.gap[:,j]<=q[j,t.kind]+1.e-8
  assert (~(update&~correct)|(~included)).all()
  e=[[],[],[],[],[],[]]
  for u in range(0,len(t.i),768):
   v=slice(u,u+768)
   U,N=forecast(z,h,t.i[v],t.c[v],a);Um,Nm=forecast(z,h,i[v],point[v],b)
   for s0,(x,y) in enumerate([(U,N),(U-alarm[v,None,None]*Um,N-alarm[v,None,None]*Nm),(U-update[v,None,None]*Um,N-update[v,None,None]*Nm)]):
    e[2*s0].append((x*x).mean((1,2)));e[2*s0+1].append((y*y).mean((1,2)))
  e=np.stack([np.concatenate(x) for x in e],1)
  for k0,name in enumerate(forms):
   keep=t.kind==k0;n=keep.sum();na=alarm[keep].sum()
   target=na if k0==0 else (alarm&correct&keep).sum()
   low,high=cp(target,n,.05/(2*p['M']))
   bad=(update&keep&~correct).sum();nw=(update&keep).sum()
   den=n if k0==0 else nw
   lo,hi=cp(bad,den,.05/(2*p['M'])) if den else(0.,1.)
   good=correct&update&keep
   out.append(dict(p=s,h=hh,raw=96*s+2*hh,form=name,n=n,alarm=na,threshold=tau[j],target=target,rate=target/n,lo=low,hi=high,
         meet=int(low>=.80 if k0 else high<=.05),set_coverage=included[keep].mean(),q=q[j,k0],updates=nw,write_rate=nw/n,wrong=bad,den=den,
         risk=bad/den if den else'',risk_lo=lo,risk_hi=hi,write_ok=int(den>0 and hi<=.05),forced_wrong=na-(target if k0 else 0),
         d_MAE_pp=(100*abs(a.d[t.c[good]]-b.d[point[good]])).mean() if good.any() and k0&1 else'',
         r_MAE_permille=(1000*abs(a.r[t.c[good]]-b.r[point[good]])).mean()if good.any()and k0&2 else'',
         **dict(zip(('U0_um','N0_N','Uforce_um','Nforce_N','Ugate_um','Ngate_N'),np.sqrt(e[keep].mean(0))))))
 return out
def main(quick):
 tag='CgeomTest' if quick else'C2c';folder=R/'observed'/tag;folder.mkdir(exist_ok=True,parents=True)
 p=plan(quick);cfg=folder/'plan.json'if quick else L/'C2c.json'
 if cfg.exists():assert J(cfg)==p
 else:dum(cfg,p)
 checkdir(R/'beam',p['tables'])
 z=basis(frozen(35,'plus'));a=npz(R/'beam/cases.npz');b=npz(R/'beam/design.npz')
 print(tag,dev,digest(cfg))
 out=[]
 for s in p['ps']:
  cal=score(p,z,b,a,s,2,folder)
  th=folder/f'p{s}_cuts.json'
  if not th.exists():dum(th,calibrate(p,z,b,a,s,cal))
  record=J(th);assert record['sha']==digest(cal)
  test=score(p,z,b,a,s,1,folder)
  seal=folder/f'p{s}_seal.json'
  sig={x.name:digest(x) for x in [cal,th,test]}
  if not seal.exists():dum(seal,sig)
  assert J(seal)==sig
  out+=verify(p,z,b,a,s,test,record)
  print('checked',s,len(out))
  tab(T/(tag+'.csv'),out)
 dum(K/(tag+'_动作摘要.json'),dict(plan=digest(cfg),actions=integrity(folder)))
if __name__=='__main__':main('test'in sys.argv[1:])

