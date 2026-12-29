"""Location selection trial. Only the generator and grader can see the actual support."""
from evaluate import *
from locations import setup
from samples import nominal
from support import Structure, modes, choices
from plans import save
R=OUT/'runs/adaptive'
arms=['clean','all','other','third']; graphs=list(range(25,55))
def make():
 R.mkdir(exist_ok=False)
 spec={k:dict(shift='' if k=='clean' else k,project='first') for k in arms}
 save('adaptive',609,graphs,30000,spec,primary=arms)
 plan=readj(OUT/'plans/adaptive.json')
 for sub in ['input','truth','inferred','issued','keys']:(R/sub).mkdir()
 dump(R/'start.json',dict(plan=plan,code={a.name:sha(a) for a in [Path(__file__),DIR/'toolkit/support.py',DIR/'src/invert.py',DIR/'src/locations.py',DIR/'plans/11.md']}))
 for g,nn in zip(graphs,counts(plan)):
  M=model(g);token,st,t,d=roster(M,plan,nn);n=len(st)
  X=config(M,{});noise0=noise(M,plan,n,[X]);T=template(M,X);named={}
  for h in arms:
   c=config(M,spec[h]);Q,alt,meta=setup(M,c,T)
   named[h]=-1 if not alt else int(meta['support'])
   v=[]
   for i in range(0,n,512):
    ix=slice(i,min(n,i+512));Y=released(M,c,noise0,ix,t[ix],d[ix],alt)
    if alt:
     w=np.flatnonzero(st[ix]==0)
     if len(w):Y[w]=released(M,c,noise0,i+w,t[ix][w],d[ix][w])
    v.append(Y)
   np.savez(R/f'input/{h}_{g}.npz',token=token,Y=np.concatenate(v));del v,Y
  np.savez(R/f'keys/{g}.npz',token=token,cal=st==0)
  np.savez(R/f'truth/g{g}.npz',token=token,st=st,t=t,d=d,**named)
  print('generate',g,flush=True)
 dump(R/'inputs.json',{k:frozen(R/k,'*.npz') for k in ['input','truth','keys']})
def solve():
 from invert import Solver
 verify(R/'input','*.npz',readj(R/'inputs.json')['input'])
 for g in graphs:
  M=model(g);s=Structure(nominal(M));c=config(M,{})
  rows=[dict(load=M.load[l],kind='node',id1=M.free[i]//3+1,axis='XYZ'[M.free[i]%3],unit='um',sd_frame=1.25) for l in c.ld for i in c.rows]
  Q,h,fixed=modes(s,rows);T=project(template(M,c),Q)
  assert np.max(abs((Q.T@h).ravel()))<1.e-8
  # Labels are used only to locate the data file. Every packet calls the same transform.
  for j in arms:
   a=get(R/f'input/{j}_{g}.npz');n=len(a.Y);pick,en,t=choices(a.Y,h)
   pred={};shift=np.where(pick<0,-1,fixed[pick])
   for k in np.unique(pick):
    ix=np.flatnonzero(pick==k)
    A=T if k<0 else project(T,h[k])
    solver=Solver(A,M.rho,M.w)
    for a0 in range(0,len(ix),512):
     sel=ix[a0:a0+512]
     z=solver.solve(a.Y[sel])
     for key,v in z.items():
      if key not in pred:pred[key]=np.empty((n,*v.shape[1:]),dtype=v.dtype)
      pred[key][sel]=v
    del A,solver
   assert all(np.isfinite(v).all() for v in pred.values())
   np.savez_compressed(R/f'inferred/{j}_{g}.npz',token=a.token,shift=shift,energy=en,**pred)
  print('score',g,len(fixed),t,flush=True)
 dump(R/'submission.json',dict(files=frozen(R/'inferred','*.npz'),start=sha(R/'start.json'),inputs=sha(R/'inputs.json')))
def issue():
 a=readj(R/'submission.json')
 verify(R/'inferred','*.npz',a['files'])
 verify(R/'keys','*.npz',readj(R/'inputs.json')['keys'])
 scores=[]
 for g in graphs:
  z=get(R/f'keys/{g}.npz')
  u=get(R/f'inferred/clean_{g}.npz');scores.extend(u.score[z.cal].tolist())
  for k in arms:
   f=get(R/f'inferred/{k}_{g}.npz')
   assert np.array_equal(z.token,f.token) and np.max(abs(f.score[z.cal]-u.score[z.cal]))<1.e-8
 x=np.sort(scores);assert len(x)==30000
 tau=x[28799];strict=x[29849]
 for g in graphs:
  for k in arms:
   u=get(R/f'inferred/{k}_{g}.npz')
   alarm=u.score>tau;write=alarm&(u.lead>0)&(u.dhat>0)
   np.savez(R/f'issued/{k}_{g}.npz',token=u.token,alarm=alarm,issued=alarm[:,None]*u.pre,write=write*u.lead,dwrite=write*u.dhat,strict=write&(u.score>strict))
 dump(R/'seal.json',dict(tau=tau,strict=strict,files=frozen(R/'issued','*.npz'),submitted=sha(R/'submission.json')))
def grade():
 verify(R/'issued','*.npz',readj(R/'seal.json')['files'])
 verify(R/'truth','*.npz',readj(R/'inputs.json')['truth'])
 rows=[];summary=[]
 for k in arms:
  for g in graphs:
   z=one(R,g,k);actual=getattr(z.y,k)
   sel=z.a.shift==actual
   rows.append(dict(config=k,g=g,sel_H=sel[z.H].sum(),sel_D=sel[z.D].sum(),**stats(z)))
  v=[i for i in rows if i['config']==k]
  a={j:sum(i[j] for i in v) for j in v[0] if j not in ('g','config')}
  assert a['nh']==a['nd']==30000
  summary.append(dict(config=k,**a,**metrics(a,.05/16)))
 tab(R/'by_graph.csv',rows);tab(R/'summary.csv',summary)
 print([(a['config'],a['fa'],a['hits3']) for a in summary])
if __name__=='__main__':globals()[sys.argv[1]]()
