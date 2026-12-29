from bowcases import *
def grade(quick=False):
 tag='C2test' if quick else'C2'
 path=R/'observed'/tag;cfg=path/'plan.json'if quick else L/'C2.json'
 seal=J(K/(tag+'_动作摘要.json'));p=J(cfg);assert p['tables']==J(K/'C2_梁核结果摘要.json')
 checkdir(path,seal['actions']);assert digest(cfg)==seal['plan']
 z=basis(frozen(35,'lean'));h=heldout(z)
 b=npz(R/'beam/design.npz');a=npz(R/'beam/cases.npz')
 t=case_data(z,a,p,1);cuts=J(path/'cuts.json');cal=vars(npz(path/'pred0.npz'))
 res=vars(npz(path/'pred1.npz'))
 assert len(t.i)==p['nH']+3*p['nD']
 out=[];conf=[];gt=[];press=[];curves=[]
 for mode in modes:
  def val(k):return res[mode+'_'+k]
  assert cuts[mode]==np.quantile(cal[mode+'_score'],.96,method='higher')
  alarm=val('score')>cuts[mode];short=val('short');rod=val('rod');cls=val('form');point=val('point')
  assert np.all(b.kind[point]==cls) and np.all((short==rod[:,None]).any(1))
  if mode not in ('K_only','survey','survey4'):assert np.array_equal(short,res['U_short'])
  if mode=='survey4':assert np.array_equal(short,res['survey_short'])
  included=(short==t.i[:,None]).any(1)
  right=(t.i==rod)&alarm
  joint=right&(t.kind==cls)
  est_d=b.d[point];est_r=b.r[point]
  true_d=a.d[t.c];true_r=a.r[t.c]
  ue=[];ne=[];un=[];nn=[]
  for j in range(0,len(alarm),768):
   sl=slice(j,j+768)
   U,N=forecast(z,h,t.i[sl],t.c[sl],a)
   u,n=forecast(z,h,rod[sl],point[sl],b)
   un.append((U*U).mean((1,2)));nn.append((N*N).mean((1,2)))
   ue.append(((U-u*alarm[sl,None,None])**2).mean((1,2)))
   ne.append(((N-n*alarm[sl,None,None])**2).mean((1,2)))
  UE,NE,UN,NN=[np.concatenate(x)for x in [ue,ne,un,nn]]
  for cls0,label in enumerate(forms):
   sel=t.kind==cls0;n=sel.sum()
   na=int(alarm[sel].sum())
   meta=dict(mode=mode,form=label,n=n)
   true=joint[sel].sum() if cls0 else na
   lo,hi=cp(int(true),int(n),.05/(2*p['M']))
   row=dict(**meta,threshold=cuts[mode],alarms=na,alarm_rate=na/n,target=int(true),target_rate=true/n,lo=lo,hi=hi)
   if cls0:
    yes=sel&joint
    row.update(shortlist=int(included[sel].sum()),in_rate=included[sel].mean(),
      effective3=(included[sel]&alarm[sel]).mean(),position=int(right[sel].sum()),position_rate=right[sel].mean(),
      joint=int(true),joint_rate=true/n,conditional=true/max(1,int(included[sel].sum())),miss_before=n-included[sel].sum(),miss_after=included[sel].sum()-true,
      wrong_if_alarm=1-true/na if na else'',
      d_MAE_correct_pp=(100*abs(est_d[yes]-true_d[yes])).mean()if yes.any()and cls0&1 else'',
      r_MAE_correct_permille=(1000*abs(est_r[yes]-true_r[yes])).mean()if yes.any()and cls0&2 else'')
   out.append(row)
   press.append(dict(**meta,nominal_U_um=np.sqrt(UN[sel].mean()),nominal_N_N=np.sqrt(NN[sel].mean()),write_U_um=np.sqrt(UE[sel].mean()),
      write_N_N=np.sqrt(NE[sel].mean()),worse_U=(UE[sel]>UN[sel]+1.e-12).sum(),worse_N=(NE[sel]>NN[sel]+1.e-12).sum()))
   for oc,name in enumerate(forms):
    mask=sel&(np.where(alarm,cls,0)==oc)
    conf.append(dict(**meta,predicted=name,count=mask.sum(),rate=mask.sum()/n,right_rod=right[mask].sum()if cls0 else''))
   if cls0>=2:
    for r in np.unique(true_r[sel]):
     s=sel&(true_r==r)
     gt.append(dict(mode=mode,form=label,r=r,n=s.sum(),entered=included[s].sum(),joint=joint[s].sum(),rate=joint[s].mean()))
  opt=9*4*2*4*3
  curves.append(dict(mode=mode,global_reads=opt,geo_coordinates=672 if mode.startswith('survey') else 6 if mode.startswith('G') else 0,
     strain_reads=96 if mode in ('mean','four','Gmean','Gfour','survey4')else 0))
 for suffix,tabdata in [('',out),('_confusion',conf),('_ratio',gt),('_prediction',press),('_cost',curves)]:tab(T/(tag+suffix+'.csv'),tabdata)
 print(tag,len(out))
if __name__=='__main__':grade('test'in sys.argv[1:])

