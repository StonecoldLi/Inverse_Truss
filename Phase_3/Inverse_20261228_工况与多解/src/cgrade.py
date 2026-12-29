"""Independent evaluation of calibrated sets, partial writes and held-out response prediction."""
from ccases import *
def evaluation(z,t,o,h):
 n=len(t.I)
 ok=t.I<z.m
 ans={}
 for action,(I,D) in policies(z,o).items():
  good=I<z.m;num=good.sum(1)
  right=((I[:,:,None]==t.I[:,None,:]).any(2)&good)
  wrong=(good&~right).any(1)
  exact=~wrong&(num==ok.sum(1))
  missing=right.sum(1)<ok.sum(1)
  written=num>0
  wt=np.where(I[:,:,None]==t.I[:,None,:],t.d[:,None,:],0.).sum(2)
  delta=(abs(wt-D)*right).sum(1)*100
  # The held-out loads never enter support selection or estimates.
  du=[];dn=[]
  for first in range(0,n,768):
   a=slice(first,first+768)
   U,N=predictions(z,h,t.I[a],t.d[a])
   if action!='nominal':
    u,v=predictions(z,h,I[a],D[a]);U-=u;N-=v
   du.append((U*U).mean(1));dn.append((N*N).mean(1))
  ans[action]=dict(I=I,D=D,full=exact,missing=missing,written=written,wrong=wrong,nwrite=num,nright=right.sum(1),d_abs=delta,
                   eu=np.vstack(du),en=np.vstack(dn))
 return ans
def grade(g,quick=False):
 tag='Cpilot2' if quick else'C1'
 folder=R/'observed'/tag;plan=folder/'plan.json' if quick else L/'C1.json';p=J(plan)
 assert p==counts(quick)
 ref=J(K/(f'{tag}_G{g}_动作摘要.json'))
 assert digest(plan)==ref['plan'] and all(digest(folder/k)==v for k,v in ref['actions'].items())
 z=basis(frozen(g,'lean'));h=heldout(z)
 cuts=J(folder/f'G{g}_cuts.json')
 y=npz(folder/f'G{g}_test_Y.npz').Y
 t=cases(z,p,'test')
 assert np.array_equal(y,observe(z,t,p,'test'))
 cover=[];policy=[];risk=[];locate=[];trail={};examples=[];worst=[]
 for s in strategies:
  o=vars(npz(folder/f'G{g}_test_{s}.npz'))
  if s!='initial':
   assert np.array_equal(o['extra'],observe(z,t,p,'test',o['loc']))
   if s=='active':assert not set(o['loc'])&set(z.s)
   for loc,n in Counter(o['loc']).items():locate.append(dict(g=g,strategy=s,node1=z.nodes[loc]+1,n=n))
  # Reference score calculated independently after all decisions have been stored.
  refval=ref_fits(z,y,t.I,o.get('loc'),o.get('extra'))
  winner=o['top'][:,0];gap=o['vals'][:,0]-refval
  assert gap.min()>-1e-5, gap.min()
  inside=gap<=np.asarray(cuts[s]['cut'])[z.card[t.index]]+1e-8
  actions=evaluation(z,t,o,h)
  nr=actions['nominal'];sh=actions['shared'];un=actions['unique']
  assert np.all(~sh['wrong']|~inside)
  assert np.all(~un['written']|sh['written'])
  assert np.all(~sh['written']|o['alarm'])
  assert np.all((winner==t.index)<=inside)
  # Independent plug-in reconstruction of the winning support, including adaptive cases.
  i0=z.catalog[winner]
  yhat=response(z,i0,o['d'][:,0],z.s) if len(t.I)<500 else np.concatenate([response(z,i0[a:a+500],o['d'][a:a+500,0],z.s)for a in range(0,len(t.I),500)])
  score=(yhat*(y-.5*yhat)).sum(1)-z.cost[z.card[winner]]
  if s!='initial':
   yh=np.concatenate([response(z,i0[a:a+500],o['d'][a:a+500,0],(o['loc'][a:a+500],)) for a in range(0,len(t.I),500)])
   score+=(yh*(o['extra']-.5*yh)).sum(1)
  assert np.max(abs(score-o['vals'][:,0]))<1.e-5,np.max(abs(score-o['vals'][:,0]))
  for k,label in enumerate(classes):
   ix=t.typ==k;n=int(ix.sum());info=dict(g=g,strategy=s,truth=label,n=n)
   ci=cp(int(inside[ix].sum()),n)
   cover.append(dict(**info,alpha_or_power=o['alarm'][ix].mean(),inset=inside[ix].sum(),coverage=inside[ix].mean(),lo=ci[0],hi=ci[1],
    median_size=np.median(o['size'][ix]),p90_size=np.quantile(o['size'][ix],.9),exact_top=(winner[ix]==t.index[ix]).mean(),
    lone=(o['size'][ix]==1).mean(),q0=cuts[s]['cut'][0],q1=cuts[s]['cut'][1],q2=cuts[s]['cut'][2]))
   for rule,x in actions.items():
    hits=int(x['written'][ix].sum());bad=int(x['wrong'][ix].sum())
    errU=x['eu'][ix];errN=x['en'][ix];baseU=nr['eu'][ix].mean(1);baseN=nr['en'][ix].mean(1)
    row=dict(**info,rule=rule,wrote=hits,write_rate=hits/n,wrong=bad,wrong_all=bad/n,wrong_if=bad/hits if hits else'',
     exact=x['full'][ix].sum(),exact_rate=x['full'][ix].mean(),miss=x['missing'][ix].sum(),rods=x['nwrite'][ix].sum(),
     rods_correct=x['nright'][ix].sum(),d_MAE_correct_pp=x['d_abs'][ix].sum()/x['nright'][ix].sum() if x['nright'][ix].sum() else'',
     disp_RMSE_um=np.sqrt(errU.mean()),force_RMSE_N=np.sqrt(errN.mean()),
     worse_U=(errU.mean(1)>baseU+1e-12).sum(),worse_N=(errN.mean(1)>baseN+1e-12).sum())
    for j in range(3):row['U'+str(j+1)]=np.sqrt(errU[:,j].mean());row['N'+str(j+1)]=np.sqrt(errN[:,j].mean())
    policy.append(row)
    if rule=='shared':
     tot=hits if k else n
     a,b=cp(bad,tot,.05/64)if tot else (0.,1.)
     risk.append(dict(**info,wrote=hits,wrong=bad,den=tot,rate=bad/tot if tot else'',lo=a,hi=b,pass5=int(tot>0 and b<=.05)))
  # Save per-row flags and errors for paired checks and a reproducible case.
  trail[s]=dict(index=t.index,typ=t.typ,inset=inside,size=o['size'],alarm=o['alarm'],top=winner,common=o['common'],
   loc=o.get('loc',np.full(len(t.I),-1)),**{r+'_'+k:a[k]for r,a in actions.items()for k in ['written','wrong','full','eu','en']})
  print(g,s,'scored',len(t.I),flush=True)
 for suffix,r in [('sets',cover),('policies',policy),('risk',risk),('locations',locate)]:tab(T/(f'{tag}_G{g}_{suffix}.csv'),r)
 save=R/(f'{tag}_G{g}_outcomes.npz')
 np.savez_compressed(save,**{s+'_'+k:v for s,d in trail.items() for k,v in d.items()})
 rec=dict(g=g,extra_fixed1=z.nodes[z.fixed_add]+1,repeat1=z.nodes[z.repeat]+1,holdout1=z.nodes[h.points]+1,critical1=h.keys+1,
          hard_count=len(z.hard),cos_min=z.cos[z.hard].min(),cos_max=z.cos.max(),n_catalog=len(z.catalog),m=z.m)
 dum(T/(f'{tag}_G{g}_spec.json'),rec)
if __name__=='__main__':
 for g in [int(x) for x in sys.argv[1:] if x.isdigit()]or[100,35]:grade(g,'test'in sys.argv[1:])

