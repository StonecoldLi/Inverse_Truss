"""C1c. Interval-aware writes issued using only observations and frozen C1 decisions."""
from confidence import *
from ccases import basis,frozen,classes,counts,cases,predictions,heldout,observe,response
def observations(g):
 path=R/'observed/C1';seal=J(K/f'C1_G{g}_动作摘要.json')
 for label in ('Y','active'):
  f=f'G{g}_test_{label}.npz';assert digest(path/f)==seal['actions'][f]
 return npz(path/f'G{g}_test_Y.npz').Y,npz(path/f'G{g}_test_active.npz')
def predict(z,y,o):
 I=z.catalog[o.top[:,0]];k=(I<z.m).sum(1);dam=o.d[:,0]
 proposed=(o.size==1)&o.alarm
 assert not np.any(proposed&(k==0))
 low=np.zeros_like(dam);high=np.zeros_like(dam);kept=np.zeros_like(proposed)
 for kind in (1,2):
  mask=proposed&(k==kind)
  if not mask.any():continue
  lo,hi,ok=estimate(z,y[mask],I[mask,:kind],o.loc[mask],o.extra[mask])
  low[mask,:kind]=lo;high[mask,:kind]=hi;kept[mask]=ok
 predict=(I<z.m)&proposed[:,None]
 valid=predict&kept[:,None]&(abs(dam-low)<=.05)&(abs(dam-high)<=.05)
 return dict(I=I,d=dam,unique=predict,tight=valid,low=low,high=high,nonempty=kept)
def issue():
 folder=R/'observed/C1c';folder.mkdir(parents=True,exist_ok=True)
 for g in [100,35]:
  dest=folder/f'G{g}.npz';z=basis(frozen(g,'lean'));y,o=observations(g)
  if not dest.exists():store(dest,**predict(z,y,o))
  print('predicted',g,digest(dest),flush=True)
 ref=dict(plan=digest(L/'C1c.md'),actions=integrity(folder),mesh=MESH)
 f=K/'C1c_动作摘要.json'
 if f.exists():assert ref==J(f)
 else:dum(f,ref)
def measure(z,p,t,tag):
 valid=getattr(p,tag);I=np.where(valid,p.I,z.m);D0=np.where(valid,p.d,0.)
 has=valid.any(1);eq=(I[:,:,None]==t.I[:,None,:])&valid[:,:,None]
 wrong=(valid&~eq.any(2)).any(1)
 true=np.where(eq,t.d[:,None,:],0.).sum(2)
 far=((abs(D0-true)>.05)&eq.any(2)).any(1)
 bad=wrong|far
 exact=~bad&(valid.sum(1)==(t.I<z.m).sum(1))
 h=heldout(z);var=[];errN=[]
 for a in range(0,len(I),1024):
  s=slice(a,a+1024);u,n=predictions(z,h,t.I[s],t.d[s]);v,f=predictions(z,h,I[s],D0[s])
  var.append(((u-v)**2).mean((1,2)));errN.append(((n-f)**2).mean((1,2)))
 eu=np.concatenate(var);en=np.concatenate(errN)
 data=[]
 for k,typ in enumerate(classes):
  j=t.typ==k;n=int(j.sum());count=int(has[j].sum());den=n if k==0 else count
  fail=int(bad[j].sum())
  lo,hi=cp(fail,den,.05/32) if den else(0.,1.)
  data.append(dict(g=z.g,form=typ,policy=tag,n=n,writes=count,wrong=int(wrong[j].sum()),far=int(far[j].sum()),
   bad=fail,den=den,risk=fail/den if den else'',lo=lo,hi=hi,writefraction=count/n,pass5=int(den>0 and hi<=.05),
   complete=int(exact[j].sum()),fraction=exact[j].mean(),u_um=math.sqrt(eu[j].mean()),n_N=math.sqrt(en[j].mean())))
 return data
def check(z,y,o,t,p,ins):
 result=[];detail=[]
 for q in range(1,4):
  typ=classes[q];idx=np.where(t.typ==q)[0]
  m=1 if q==1 else 2
  err=[];rad=[];eps=[]
  for start in range(0,len(idx),512):
   a=idx[start:start+512]
   c=reduce(z,t.I[a,:m],y[a],o.loc[a],o.extra[a]);d=distance(c,t.d[a,:m]);err.extend(d);rad.append(c.radius)
   # Recompute projected error from direct exact increments at the true parameter.
   p0=y[a]-response(z,t.I[a],t.d[a],z.s)
   p1=o.extra[a]-response(z,t.I[a],t.d[a],(o.loc[a],))
   r=reduce(z,t.I[a,:m],p0,o.loc[a],p1)
   eps.append(np.max(abs(np.linalg.norm(r.y,axis=1)-d)))
  assert max(eps)<1.e-6 and max(rad)==min(rad)
  dim=np.asarray(err)<=rad[0]
  num=int((dim&ins[idx]).sum());lo,hi=cp(num,len(idx),.05/12)
  right=p.unique[idx,0]&(p.I[idx]==t.I[idx]).all(1)
  keep=right&p.nonempty[idx]
  j=idx[keep]
  assert not (right&dim&~keep).any()
  dif=(100*(p.high[j,:m]-p.low[j,:m])).ravel()
  incl=((p.low[j,:m]<=t.d[j,:m]+1.e-9)&(p.high[j,:m]>=t.d[j,:m]-1.e-9)).all(1)
  assert (~dim[keep]|incl).all()
  result.append(dict(g=z.g,form=typ,n=len(idx),inset=int(ins[idx].sum()),inregion=int(dim.sum()),both=num,fraction=num/len(idx),lo=lo,hi=hi,
    radius=rad[0],direct_error=max(eps),right_unique=int(right.sum()),right_unique_nonempty=len(j),envelope_contains=int(incl.sum()),
    width_median_pp=float(np.median(dif)) if len(j)else"",width90_pp=float(np.quantile(dif,.90)) if len(j)else""))
 return result
def grade():
 from ccases import ref_fits
 folder=R/'observed/C1c'
 seal=J(K/'C1c_动作摘要.json');assert seal['plan']==digest(L/'C1c.md')
 checkdir(folder,seal['actions'])
 risk=[];reg=[]
 for g in [100,35]:
  z=basis(frozen(g,'lean'));t=cases(z,counts(),'test')
  y,o=observations(g);a=npz(folder/f'G{g}.npz')
  assert np.array_equal(y,observe(z,t,counts(),'test'))and np.array_equal(o.extra,observe(z,t,counts(),'test',o.loc))
  cuts=J(R/f'observed/C1/G{g}_cuts.json')['active']['cut']
  val=ref_fits(z,y,t.I,o.loc,o.extra)
  ins=o.vals[:,0]-val<=np.asarray(cuts)[z.card[t.index]]+1.e-8
  reg+=check(z,y,o,t,a,ins)
  for policy in ['unique','tight']:
   total=measure(z,a,t,policy);risk+=total
   print('double',g,policy,total[2],flush=True)
 tab(T/'C1c.csv',risk);tab(T/'C1c_coverage.csv',reg)
if __name__=='__main__':
 for w in sys.argv[1:]or ['issue','grade']:
  {'issue':issue,'grade':grade}[w]()
