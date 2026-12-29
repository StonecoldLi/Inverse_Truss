"""Evaluation joins cases only after per-arm actions are sealed."""
from execute import *
from scipy.stats import beta
def cp(k,n,tail=.025):
 if not n:return [np.nan,np.nan]
 return (float(beta.ppf(tail,k,n-k+1)) if k>0 else 0.,float(beta.isf(tail,k+1,n-k)) if n>k else 1.)
def mean(q):return np.mean(q) if len(q) else np.nan
def boot(x,key=1):
 x=np.asarray(x);vals=x[rng(key,80).integers(len(x),size=(10000,len(x)))].mean(1)
 return x.mean(),*np.quantile(vals,[.025,.975])
def check(r):
 z=readj(r/'sealed.json')
 assert sha(r/'submitted.json')==z['submit'] and sha(r/'cuts.json')==z['cuts']
 a=readj(r/'submitted.json');assert sha(r/'start.json')==a['start']
 for sub,key in [('inferred','files'),('keys','keys'),('truth','truth'),('channel','mask')]:verify(r/sub,'*.json' if sub=='channel' else '*.npz',a[key])
 verify(r/'issued','*.npz',z['issued'])
 return readj(r/'start.json')['plan']
def one(r,g,label,y=None):
 if y is None:y=get(r/f'truth/g{g}.npz')
 with np.load(r/f'inferred/{label}_{g}.npz') as f:
  a=NS(**{k:f[k] for k in f.files if k!='soft'})
 with np.load(r/f'issued/{label}_{g}.npz') as f:
  o=NS(**{k:f[k] for k in f.files if k!='soft'})
 assert np.array_equal(a.token,y.token) and np.array_equal(o.token,y.token)
 D=y.st==2;Hh=y.st==1;C=y.st==0;tr=y.t+1
 hit=(o.issued==tr[:,None]).any(1)&D&o.alarm;pre=(a.pre==tr[:,None]).any(1)&D
 right=(o.write==tr)&D;wrong=(o.write>0)&~right
 assert np.array_equal(hit,pre&o.alarm)
 loss=np.where(right,abs(y.d-o.dwrite),y.d+o.dwrite)
 return NS(a=a,o=o,y=y,D=D,H=Hh,C=C,hit=hit,pre=pre,right=right,wrong=wrong,loss=loss)
def stats(z):
 a,o,y,D,H=z.a,z.o,z.y,z.D,z.H
 return dict(nh=H.sum(),fa=o.alarm[H].sum(),nd=D.sum(),alert=o.alarm[D].sum(),hits3=z.hit.sum(),hits1=z.right.sum(),wrong=z.wrong[D].sum(),pre=z.pre.sum(),correct_strict=(z.right&o.strict).sum(),wrong_strict=(z.wrong&D&o.strict).sum(),health_strict=o.strict[H].sum(),defer=(D&~(o.write>0)).sum(),sum_l1=z.loss[D].sum(),sum_right_ae=z.loss[z.right].sum(),covered=((a.lo<=y.d)&(y.d<=a.hi)&z.right).sum() if hasattr(a,'lo') else np.nan,sum_width=(a.hi-a.lo)[z.right].sum() if hasattr(a,'lo') else np.nan)
def metrics(d,tail):
 n=d['nd'];h=d['nh'];k=d['hits3'];a=d['fa'];c=d['hits1']
 l,u=cp(a,h,tail);ll,uu=cp(k,n,tail)
 return dict(alpha=a/h,alo=l,ahi=u,R3=k/n,lo=ll,hi=uu,R1=c/n,point=int(a/h<=.05 and k/n>=.8),joint=int(u<=.05 and ll>=.8),tail=tail,l1=d['sum_l1']/n,mae=d['sum_right_ae']/c if c else np.nan,ci_cov=d['covered']/c if c else np.nan,ci_width=d['sum_width']/c if c else np.nan)
def evaluate(name):
 r=OUT/'runs'/name; plan=check(r);labels=list(plan['spec']);rows=[];pairs=[];su=[];comp=[];t=plan['key'];pri=plan.get('primary',[])
 for g in plan['graphs']:
  y=get(r/f'truth/g{g}.npz');zs={}
  for k in labels:
   z=one(r,g,k,y);zs[k]=z
   d=stats(z);cost=readj(r/f'channel/{k}_{g}.json')['mask']
   rows.append(dict(g=g,config=k,stations=cost['station_count'],cost=cost['raw_cost'],**d,**metrics(d,.025)))
  for k,ref in plan.get('pairs',[[kk,labels[0]] for kk in labels[1:]]):
   z,b=zs[k],zs[ref]
   gain=z.hit&~b.hit;lost=b.hit&~z.hit
   pairs.append(dict(g=g,method=k,reference=ref,n=z.D.sum(),both=(z.hit&b.hit).sum(),gain=gain.sum(),loss=lost.sum(),neither=(z.D&~z.hit&~b.hit).sum(),delta=(gain.sum()-lost.sum())/z.D.sum(),prior_gain=(gain&~b.pre&b.o.alarm).sum(),gate_gain=(gain&b.pre&~b.o.alarm).sum(),both_gain=(gain&~b.pre&~b.o.alarm).sum(),prior_loss=(lost&~z.pre&z.o.alarm).sum(),gate_loss=(lost&z.pre&~z.o.alarm).sum(),both_loss=(lost&~z.pre&~z.o.alarm).sum()))
 for k in labels:
  a=[x for x in rows if x['config']==k]
  d={v:sum(u[v] for u in a) for v in stats(z)}
  assert (d['nh'],d['nd'])==tuple(plan['n'][1:])
  tail=plan.get('tail',.05/(4*len(pri)) if k in pri else .025)
  su.append(dict(config=k,**d,**metrics(d,tail),graph_r3=mean([u['R3'] for u in a]),graph_fa=mean([u['alpha'] for u in a]),graph_point=sum(u['point'] for u in a),mean_cost=mean([u['cost'] for u in a]),mean_p=mean([u['stations'] for u in a])))
 for k,ref in dict.fromkeys((x['method'],x['reference']) for x in pairs):
  a=[x for x in pairs if x['method']==k and x['reference']==ref]
  m,l,h=boot([x['delta'] for x in a],t)
  comp.append(dict(method=k,ref=ref,delta=m,lo=l,hi=h,**{v:sum(u[v] for u in a) for v in ('n','both','gain','loss','neither','prior_gain','gate_gain','both_gain','prior_loss','gate_loss','both_loss')}))
 for lab,v in [('by_graph',rows),('paired_graph',pairs),('contrasts',comp),('summary',su)]:tab(r/f'{lab}.csv',v)
 print(name,'evaluated',[(u['config'],round(u['alpha'],4),round(u['R3'],4)) for u in su],flush=True)
if __name__=='__main__':evaluate(sys.argv[1])

