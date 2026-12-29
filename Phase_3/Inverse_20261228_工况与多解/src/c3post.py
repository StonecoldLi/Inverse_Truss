"""Per-load errors, sensitivity to withholding and independent CPU replay of C3."""
from c3trial import *
from three import infer3,template
from interface_cases import save_case
from scipy.stats import binomtest
def freeze():
 cfg=J(L/'C3.json');folder=R/'observed/C3';r=J(K/'C3_动作摘要.json')
 assert r['plan']==digest(L/'C3.json')
 checkdir(folder,r['actions'])
 spec=dict(config_sha256=r['plan'],p3=J(folder/'p3/rule.json'),p9=J(folder/'p9/rule.json'))
 f=rule_file('C3_rules.json',True)
 if f.exists():assert J(f)==spec
 else:dum(f,spec)
 return cfg,folder
def inspect(z,cfg,folder,sc):
 p=len(z.s);s=folder/f'p{p}';o=npz(s/(sc+'_test.npz'));t=truth(z,cfg,sc,'test')
 y,b=observe(z,cfg,sc,'test');assert hash_input(y,b)==o.digest
 h=heldout(z);U,N=held_three(z,h,t)
 report=[];data=[];det=[];ps={}
 pts=(z.nodes[h.points]+1).tolist()
 for j,label in enumerate(cfg['forms']):
  locs=np.flatnonzero(t.typ==j)
  for i in locs[:2]:
   c=template(p);c['records']=dict(zip(z.b.names,b[i]));c['delta_um']=y[i].reshape(8,p,3)*z.sd*1.e6
   result=infer3(c,z=z)
   e=abs(result['best']['score']-o.value[i]);r=abs(result['r2']-o.r2[i])
   assert result['n_kept']==o.size[i] and result['alarm']==o.alarm[i]
   assert result['best']['members1']==(z.catalog[o.win[i],:z.card[o.win[i]]]+1).tolist()
   assert result['common1']==(z.catalog[o.win[i]][o.common[i]]+1).tolist()
   assert e<1.e-5 and r<1.e-5
   mask=t.I[i]<z.m;u,n=direct(z,h.F,t.I[i,mask],t.d[i,mask])
   ue=abs((u-h.U)[z.z]*1.e6-U[i]).max();ne=abs(np.take_along_axis(n-h.N,h.keys,axis=0)-N[i]).max()
   assert max(ue,ne)<1.e-5
   report.append(dict(p=p,scenario=sc,form=label,row0=i,diff_score=e,diff_r2=r,err_um=ue,err_N=ne,ok=1))
 for policy in ['none','best','unique','shared']:
  a=act(z,h,o,t,policy);u,n=held_three(z,h,a.selection)
  ps[policy]=dict(exact=a.exact,tight=a.tight,wrong=a.wrong,writes=a.write,alarm_hit=o.alarm&(o.win==t.index))
  for guard in [0,1] if policy!='none' else [0]:
   active=np.ones(len(t.I),bool) if not guard else ~o.flag
   A=active[:,None,None]
   eu=((u*A-U)**2).mean(1);en=((n*A-N)**2).mean(1)
   for j,label in enumerate(cfg['forms']):
    w=t.typ==j;sel=active&w;den=(sel&a.write).sum()if j else w.sum()
    def rm(x):return np.sqrt(x[w].mean())
    data.append(dict(p=p,scenario=sc,form=label,policy=policy,guard=guard,n=w.sum(),flags=(o.flag&w).sum(),writes=(a.write&sel).sum(),
       wrong=(a.wrong&sel).sum(),bad=(a.joint&sel).sum(),den=den,complete=(a.exact&sel).sum() if j else int(w.sum()-(a.write&sel).sum()),
       tight=(a.tight&sel).sum()if j else int(w.sum()-(a.write&sel).sum()),rmse_um=rm(eu),rmse_N=rm(en),
       worse_U=np.sum((eu[w].mean(1)>(U[w]**2).mean((1,2))+1.e-12)),
       worse_N=np.sum((en[w].mean(1)>(N[w]**2).mean((1,2))+1.e-12))))
    if not guard:
     r=pick(rows(T/'C3_actions.csv'),p=p,scenario=sc,form=label,policy=policy)
     assert abs(float(r['u_um'])-rm(eu))<1.e-8 and int(r['writes'])==data[-1]['writes'] and int(r['complete'])==data[-1]['complete']
    for ix in range(3):
     det.append(dict(p=p,scenario=sc,form=label,policy=policy,guard=guard,n=w.sum(),load=ix+1,nodes1=' '.join(map(str,[pts[ix]] if ix<2 else pts)),
       rmse_um=rm(eu[:,ix]),rmse_N=rm(en[:,ix])))
 return report,data,det,t,ps
def main():
 cfg,folder=freeze();reports=[];data=[];loads=[];paired=[];saved={}
 for p in cfg['ps']:
  z=prepare3(p)
  for sc in cfg['conditions']:
   rep,da,de,t,ps=inspect(z,cfg,folder,sc)
   reports+=rep;data+=da;loads+=de
   if p==3:saved[sc]=t,ps
   else:
    t0,p0=saved[sc]
    assert all(np.array_equal(getattr(t0,k),getattr(t,k))for k in ['I','d','typ','phi'])
    for j,label in enumerate(cfg['forms']):
     sel=t.typ==j
     for k in ('best','unique','shared'):
      for key in ('exact','tight','wrong','writes','alarm_hit'):
       a=ps[k][key][sel];b=p0[k][key][sel]
       x=int((a&~b).sum());y=int((b&~a).sum())
       paired.append(dict(scenario=sc,form=label,rule=k,metric=key,n=sel.sum(),both=int((a&b).sum()),only9=x,only3=y,
        delta=(x-y)/sel.sum(),p_raw=binomtest(x,x+y,p=.5).pvalue if x+y else 1.))
   print('checked CPU, holdout loads',p,sc,flush=True)
 tab(K/'C3_接口与换载.csv',reports);tab(T/'C3_guard.csv',data);tab(T/'C3_loads.csv',loads);tab(T/'C3_paired.csv',paired)
 for p in [3,9]:
  save_case('C3_p'+str(p),13,[6,37,66],[.23,.145,.20],'G100_三杆_'+str(p)+'站')
 print('CPU entries',len(reports),'max',max(r['diff_score']for r in reports))
if __name__=='__main__':main()
