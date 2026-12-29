"""Re-open sealed decisions after all cases are inferred, evaluate against physical truth."""
from c4trial import *
from outsider import held_three
from ccases import heldout
def evaluate_one(z,cfg,folder,sc):
 rule=J(folder/'rule.json');o=npz(folder/(sc+'_test.npz'))
 t=truth(z,cfg,sc,'test');y,b=observe(z,cfg,sc,'test')
 assert hash_input(y,b)==o.digest
 f,d=score3(z,project3(z,y,b),cfg['loops'],t.index[:,None])
 sd=scales(z,t.index,d[:,0])
 prod=np.max(abs(d[:,0]-t.d)/sd,1)
 amp=prod<=np.asarray(rule['width'])[t.typ]
 delta=o.value-f[:,0]
 inside=delta<=np.asarray(rule['cut'])[t.typ]+1.e-8
 assert delta.min()>-1.e-5
 ok=np.array([(sc in ('force','all','drift')),(sc in ('temp','all','drift')),(sc in ('support','all','drift'))])
 correct=o.marked==ok
 assert np.array_equal(labels4(z,b),o.marked)
 full=np.where(t.typ>0,o.alarm&(o.win==t.index),~o.alarm)
 both=correct.all(1)&full
 h=heldout(z);U,N=held_three(z,h,t);I=z.catalog[o.win]
 a0=(U**2).mean(1);b0=(N**2).mean(1)
 summ=[];results=[];loads=[];compare=[]
 for j,label in enumerate(cfg['forms']):
  k=t.typ==j;n=k.sum()
  x=(full[k] if j else o.alarm[k]).sum()
  lo,hi=cp(x,n,.05/(2*cfg['M']))
  a,c=cp(both[k].sum(),n,.05/(2*cfg['MC']))
  err=abs(t.phi[k]-o.theta[k]).mean(0)
  summ.append(dict(scenario=sc,form=label,n=n,alerts=o.flag[k].sum(),alarm=o.alarm[k].sum(),target=x,rate=x/n,lo=lo,hi=hi,
    meets=int(lo>=.8 if j else hi<=.05),in_set=inside[k].sum(),amplitude=amp[k].sum(),cover=(amp[k]&inside[k]).sum(),
    median_size=np.median(o.size[k]),max_size=o.size[k].max(),force_ok=correct[k,0].sum(),temp_ok=correct[k,1].sum(),
    support_ok=correct[k,2].sum(),all_aux=correct[k].all(1).sum(),both=both[k].sum(),joint=both[k].mean(),joint_lo=a,joint_hi=c,
    joint_meets=int(a>=.8),F_MAE_pp=err[:8].mean(),T_MAE_K=err[8],G_MAE_K=err[9],S_MAE_um=err[10:14].mean(),trend_MAE_K=err[-1]))
 del y,b
 prev=None
 for name in ['shared','width','guard']:
  take=o.common if name=='shared' else o.mask if name=='width'else o.mask&~o.flag[:,None]
  mag=np.where(take,o.d if name=='shared'else o.trusted,0.)
  changes=NS(I=np.where(take,I,z.m),d=mag)
  u,f=held_three(z,h,changes)
  eu=((u-U)**2).mean(1);ef=((f-N)**2).mean(1)
  match=(I[:,:,None]==t.I[:,None,:])&take[:,:,None]
  write=take.any(1);right=match.any(2)
  wrong=(take&~right).any(1)
  de=abs(mag-(match*t.d[:,None,:]).sum(2))*right
  bad=wrong|(de>.0500000001).any(1)
  exact=(take.sum(1)==t.typ)&~wrong
  tight=exact&~bad
  assert not (inside&wrong).any()
  if name!='shared':assert not (inside & amp & bad).any()
  for j,label in enumerate(cfg['forms']):
   k=t.typ==j;n=k.sum();nw=write[k].sum();den=nw if j else n
   nb=bad[k].sum();lo,hi=cp(nb,den,.05/(2*cfg['M']))if den else (0.,1.)
   def rm(v):return float(np.sqrt(v[k].mean()))
   results.append(dict(scenario=sc,form=label,policy=name,n=n,writes=nw,den=den,wrong=wrong[k].sum(),bad=nb,rate=nb/den if den else'',
     lo=lo,hi=hi,meets=int(hi<=.05),edited=take[k].sum(),missed=n*j-right[k].sum(),d_mae_pp=100*de[k].sum()/right[k].sum()if right[k].any()else'',
     complete=exact[k].sum(),tight=tight[k].sum(),tight_rate=tight[k].mean(),U0=rm(a0),N0=rm(b0),U=rm(eu),N=rm(ef),
     worse_U=(eu[k].mean(1)>a0[k].mean(1)+1.e-12).sum(),worse_N=(ef[k].mean(1)>b0[k].mean(1)+1.e-12).sum()))
   for m in range(3):
    loads.append(dict(scenario=sc,form=label,policy=name,n=n,load=m+1,U0=rm(a0[:,m]),N0=rm(b0[:,m]),U=rm(eu[:,m]),N=rm(ef[:,m])))
   if prev is not None:
    for var,x in [('wrong',wrong),('bad',bad),('tight',tight),('write',write)]:
     y0=prev[var]
     compare.append(dict(scenario=sc,form=label,policy=name,criterion=var,n=n,both=(x&y0&k).sum(),shared_only=(y0&~x&k).sum(),other_only=(~y0&x&k).sum()))
  if name=='shared':prev=dict(wrong=wrong,bad=bad,tight=tight,write=write)
 return summ,results,loads,compare
def grade(quick):
 cfg,tag,folder,f=paths(quick);seal=J(K/(tag+'_动作摘要.json'))
 assert seal['plan']==digest(f);checkdir(folder,seal['actions'])
 z=prepare3(9);out=[[],[],[],[]]
 for sc in cfg['conditions']:
  block=evaluate_one(z,cfg,folder,sc)
  for x,y in zip(out,block):x.extend(y)
  print(sc,'recognition',[round(r['rate'],4)for r in block[0]],'risk',[round(r['hi'],4) for r in block[1]if r['policy']=='width'],flush=True)
 assert len(out[0])+len(out[1])==cfg['M']
 for name,t in zip(['','_actions','_loads','_paired'],out):tab(T/(tag+name+'.csv'),t)
 if not quick:
  p=rule_file('C4_rules.json',True)
  if not p.exists():dum(p,J(folder/'rule.json'))
  else:assert J(p)==J(folder/'rule.json')
if __name__=='__main__':grade('--quick'in sys.argv)

