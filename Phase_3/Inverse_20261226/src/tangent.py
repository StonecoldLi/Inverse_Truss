"""A post-hoc explanatory arm, with a separate receipt for 801 input only."""
from evaluate import cp,boot,one
from config import *
from loads import validation
X=OUT/'runs/learning';R=OUT/'runs/tangent'
graphs=list(range(25,55))
def score():
 import invert
 invert.dev='cpu'
 R.mkdir(exist_ok=False)
 dump(R/'start.json',dict(code=sha(__file__),source=sha(X/'study.json'),original=sha(X/'action_receipt.json'),plan=sha(DIR/'plans/10.md')))
 for g in graphs:
  M=model(g);c=config(M,{});Y=get(X/f'inputs/{g}.npz')
  phys=template(M,c);solver=invert.Solver(phys,np.zeros(len(M.k)),M.w)
  a=solver.solve(Y.Y)
  np.savez(R/f'scores{g}.npz',token=Y.token,score=a['score'],pre=a['pre'],lead=a['lead'],d=a['dhat'])
 dump(R/'submit.json',{p.name:sha(p) for p in R.glob('scores*.npz')})
def issue():
 assert readj(R/'submit.json')=={p.name:sha(p) for p in R.glob('scores*.npz')}
 vals=[]
 for g in graphs:
  a=get(R/f'scores{g}.npz');q=get(X/f'roster/{g}.npz');assert np.array_equal(a.token,q.token);vals.append(a.score[q.cal])
 z=np.concatenate(vals);assert len(z)==6000
 tau=np.sort(z)[5759]
 for g in graphs:
  a=get(R/f'scores{g}.npz');alarm=a.score>tau
  np.savez(R/f'act{g}.npz',token=a.token,alarm=alarm,issued=a.pre*alarm[:,None],pick=a.lead*alarm,d=a.d*alarm*(a.lead>0))
 dump(R/'seal.json',dict(tau=tau,submit=sha(R/'submit.json'),files={p.name:sha(p) for p in R.glob('act*.npz')}))
def evaluate():
 assert readj(R/'seal.json')['files']=={p.name:sha(p) for p in R.glob('act*.npz')}
 rows=[];comp=[]
 for g in graphs:
  M=model(g);v=M.V[M.z].T;s=validation(M);y=get(X/f'private/{g}.npz');D=y.st==2;H=y.st==1
  a=get(R/f'act{g}.npz');assert np.array_equal(y.token,a.token)
  hit=D&(a.issued==y.t[:,None]+1).any(1);right=D&(a.pick==y.t+1);w=(a.pick-1).clip(0);t=y.t.clip(0)
  ct=y.d/(1-y.d*M.rho[t]);ca=a.d/(1-a.d*M.rho[w])
  z=[]
  for j in range(3):
   e=v[w]*(ca*s.N[w,j])[:,None]-v[t]*(ct*s.N[t,j])[:,None];z.append(np.sqrt(np.mean(e*e,1))*1e6)
  dloss=np.where(right,abs(a.d-y.d),a.d+y.d)
  rows.append(dict(g=g,health=H.sum(),damage=D.sum(),fa=a.alarm[H].sum(),hits=hit.sum(),ok=right.sum(),abs=dloss[right].sum(),L1=dloss[D].mean(),z=np.mean(np.array(z)[:,D])))
  for k in ['B','direct_frozen','direct_U11','direct_D11','direct_J11']:
   b=get(X/f'actions/{k}_{g}.npz');h=D&(b.issued==y.t[:,None]+1).any(1)
   comp.append(dict(g=g,k=k,delta=(hit.sum()-h.sum())/D.sum(),gain=(hit&~h).sum(),loss=(h&~hit).sum()))
 tab(R/'graphs.csv',rows);tab(R/'pairs.csv',comp)
 q={k:sum(z[k] for z in rows) for k in ['health','damage','fa','hits','ok','abs']}
 q.update(R3=q['hits']/q['damage'],R3ci=cp(q['hits'],q['damage']),alpha=q['fa']/q['health'],Aci=cp(q['fa'],q['health']),mae=q['abs']/q['ok'],L1=np.mean([z['L1'] for z in rows]),z=np.mean([z['z'] for z in rows]))
 for k in sorted({w['k'] for w in comp}):q['vs_'+k]=boot([w['delta'] for w in comp if w['k']==k],801)
 dump(R/'metrics.json',q);print(q)
if __name__=='__main__':globals()[sys.argv[1]]()
