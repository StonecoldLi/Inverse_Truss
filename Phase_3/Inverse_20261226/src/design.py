"""Finite design menu. No observations, evaluation tables, or labels."""
from base import *
import torch
torch.set_num_threads(3)
dev='cuda' if torch.cuda.is_available() else 'cpu'
def gpu(x):return torch.as_tensor(x,device=dev,dtype=torch.float64)
def arr(t):return t.detach().cpu().numpy()
def orders(M,b,p,grp):
 n=len(M.z); f=M.N[:,[0,b]];nf=(f**2).sum(1)
 a=.10/(1-.10*M.rho)
 en=np.bincount(M.c.ravel(),np.repeat(nf/(4*M.k),2),minlength=len(M.x))
 E=np.argsort(-en[M.free[M.z]//3],kind='stable')
 inc=(M.V[M.xyz]**2).sum(1)*(a*a*nf/2/1.25e-6**2)
 Sord=np.argsort(-(inc@M.w),kind='stable')
 d=gpu(inc); W=gpu(np.stack([M.w]+[g/g.sum() for g in grp],1))
 out=dict(E=E,S=Sord)
 for name in ('D','W'):
  acc=torch.ones(d.shape[1],dtype=d.dtype,device=dev); taken=np.zeros(n,bool);seq=[]
  for _ in range(p):
   scores=arr(torch.log1p(d/acc)@W) if name=='D' else arr(torch.log(d+acc)@W)
   if name=='D':
    scores[taken,0]=-np.inf;best=int(scores[:,0].argmax())
   else:
    scores[taken]=-np.inf
    best=int(np.lexsort(np.c_[-np.sort(scores[:,1:],axis=1),-scores[:,0]][:,::-1].T)[0])
   taken[best]=True; seq.append(best);acc+=d[best]
  out[name]=np.r_[seq,Sord[~taken[Sord]]]
 return out
def objective(M,ix,b,grp):
 V=gpu(M.V[M.xyz[ix].ravel()].T.copy())/(math.sqrt(2)*1.25e-6)
 N=gpu(M.N[:,[0,b]].copy()); corr=(V@V.T)*(N@N.T)
 norm=torch.diagonal(corr).clone();assert norm.min().item()>0
 r=gpu(M.rho);lo=.10/(1-.10*r);hi=.25/(1-.25*r)
 out=0; data={};n=len(r)
 for pct,amp in enumerate([.1,.175,.25]):
  a=amp/(1-amp*r);z=a[:,None]*corr
  c=torch.clip(z/norm,lo,hi);d0=norm*a*a
  q=d0[:,None]+c*(c*norm-2*z);q.fill_diagonal_(torch.inf)
  m,idx=q.min(1)
  # Re-evaluate close neighbours directly using two loads, including near cancellations.
  i,j=torch.where(q<=m[:,None]+1e-10*(1+d0[:,None]+m[:,None]))
  dij=[]
  for aa,bb in zip(i.split(4096),j.split(4096)):
   dif=sum(((V[aa]*(N[aa,k]*a[aa])[:,None]-V[bb]*(N[bb,k]*c[aa,bb])[:,None])**2).sum(1) for k in range(2))
   dij.append(dif)
  q2=torch.cat(dij);m2=torch.full_like(m,torch.inf);m2.scatter_reduce_(0,i,q2,'amin')
  assert torch.all(abs(m2-m)<1e-7*(1+d0+m))
  zmin=torch.minimum(d0,m2); out=out+torch.log1p(zmin)/3
  sel=q2<=m2[i]+1.e-12*(1+m2[i])
  data[f'n{pct}']=np.stack([arr(i[sel])+1,arr(j[sel])+1,arr(q2[sel]),arr(c[i[sel],j[sel]])],1)
  data[f'd{pct}']=np.stack([arr(d0),arr(m2)],1)
  del z,q,c
 o=arr(out)
 return float(o@M.w),[float(o[h].mean()) for h in grp],data
def mixed(M,idx,b):
 f=(M.N[:,[0,b]]**2).sum(1)*(.1/(1-.1*M.rho))**2/2
 rows=M.xyz[idx].ravel()
 d=M.V[rows]**2*(f/1.25e-6**2)
 s=strain(M,M.lower,M.V)**2*(f/1e-6**2)
 a=idx.repeat(3)*3+np.tile(np.arange(3),len(idx))
 delete=[];used=set()
 for i in np.lexsort((a,d@M.w)):
  if i//3 not in used:delete.append(i);used.add(i//3)
  if len(delete)>=4:break
 sub={}
 tie=sorted(range(len(s)),key=lambda q:sorted(tuple(t) for t in M.x[M.c[M.lower[q]]]))
 for name in ('S','G'):
  x=d.sum(0);picked=[];hist=[]
  for i in delete:
   x=np.maximum(0,x-d[i])
   gain=np.log1p(s/(1+x))@M.w
   v=s@M.w if name=='S' else gain
   j=max((j for j in tie if j not in picked),key=v.__getitem__)
   picked.append(j);hist.append([int(rows[i]),int(M.lower[j]),gain[j],np.log1p(d[i]/(1+x))@M.w])
   x=x+s[j]
  sub[name]=hist
 return sub
def design(g):
 M=model(g); p=(35*len(M.z)+99)//100
 grp=[M.group==s for s in ('upper_chord','lower_chord','end_web','inner_web')]
 assert all(q.any() for q in grp)
 rows=[]; ar={};t=time.time()
 for b in range(1,7):
  for name,seq in orders(M,b,p,grp).items():
   val,gs,extras=objective(M,seq[:p],b,grp)
   key=f'{b}{name}';ar[key]=seq
   for k,v in extras.items():ar[key+k]=v
   rows.append(dict(g=g,b=b,load=M.load[b],rule=name,objective=val,worst=min(gs),upper=gs[0],lower=gs[1],end=gs[2],inner=gs[3],prefix=tag(seq[:p])))
  print(g,b,round(time.time()-t,2),flush=True)
 def choose(rs):
  z=sorted(rs,key=lambda e:(-round(e['objective'],12),-e['worst']))
  return z[0],z[0]['objective']-z[1]['objective']
 J,jgap=choose(rows[4:]);Popt,pgap=choose(rows[:4])
 b=J['b'];sj=ar[f"{b}"+J['rule']];sp=ar['1'+Popt['rule']]
 sub=mixed(M,sj[:p],b)
 energy=(M.F*M.U).sum(0)*.5
 D=dict(g=g,p=p,j=b,load=M.load[b],J=J['rule'],Popt=Popt['rule'],Jgap=jgap,Pgap=pgap,orderJ=sj,orderP=sp,sub=sub,energy_J=energy[b],energy_R=energy[1],escale=np.sqrt(energy[1]/energy[b]),shared=len(set(sj[:p])&set(range(p))),seconds=time.time()-t)
 np.savez_compressed(OUT/f'models/menu{g}.npz',**ar)
 dump(OUT/f'models/layout{g}.json',D);tab(OUT/f'audit/menu{g}.csv',rows)
 return {k:v for k,v in D.items() if k not in ('orderJ','orderP','sub')}
if __name__=='__main__':
 dump(OUT/'audit/design_start.json',dict(date=time.strftime('%FT%T%z'),code=sha(__file__),base=sha(DIR/'src/base.py'),plan=sha(DIR/'plans/01.md'),models={g:sha(OUT/f'models/g{g}.npz') for g in range(25,35)}))
 rows=[]
 for g in range(25,35):
  rows.append(design(g));tab(OUT/'tables/design.csv',rows);print(rows[-1],flush=True)
