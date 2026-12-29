"""Rerunnable forecast examples and out-of-fit comparisons, separated from prediction."""
from forecast import *
def trial(where,three=False):
 inp=D/'示例'
 if not inp.exists():inp=ROOT/'示例'
 jobs=[('G100',100,inp/'输入'),('G35',35,inp/'网架输入'),('G100_E',100,inp/'逐帧/G100_复合工况双杆')]
 if three:jobs=[('G100_C4',100,inp/'逐帧/G100_三杆_9站')]
 data=[]
 for tag,g,base in jobs:
  folder=where/tag
  if tag=='G100_C4':
   res,ix=run(folder,case=base/'config.json',raw=base/'frames.csv',joint3=True)
   val=J(base/'truth_after.json');I=val['members1'];d=val['loss']
   from three import prepare3
   z=prepare3(9)
  elif tag=='G100_E':
   res,ix=run(folder,case=base/'config.json',raw=base/'frames.csv')
   val=J(base/'truth_after.json');I=val['members1'];d=val['loss']
   from combined import setup
   z=setup(6)
  else:
   res,ix=run(folder,base/'首次.csv',base/'补测.csv',g)
   truth=J(inp/'核对/真值.json') if g==100 else J(base/'事后核对.json')
   I=truth['I1'];d=truth['d'];z=basis(frozen(g,'lean'))
  h=heldout(z);U,N=direct(z,h.F,np.array(I)-1,np.array(d))
  test,names=loadmatrix(z,folder/'loads.csv',h)
  assert np.array_equal(test,h.F)
  for a,(u,n)in res.items():
   diff=(u-U)[z.z]*1.e6;fn=np.take_along_axis(n-N,ix,axis=0)
   spec=J(folder/a/'model.json')
   # Reassemble the candidate with the stored effective EA in a fresh force-to-displacement solve.
   k=np.array(spec['EA_trial_N'])/z.L
   M=(z.B.T@diags(k)@z.B).toarray();q=np.linalg.solve(M,test)
   assert np.max(abs(q-u))<1.e-9 and np.max(abs(n-k[:,None]*(z.B@q)))<1.e-5
   print(tag,a,[m['member1']for m in spec['edits']])
   for j in range(3):
    row=dict(case=tag,model=a,condition=j+1,sites1=(z.nodes[h.points]+1).tolist(),u_um=np.sqrt(np.mean(diff[:,j]**2)),n_N=np.sqrt(np.mean(fn[:,j]**2)),
       max_vertical_um=abs(diff[:,j]).max(),max_axial_N=abs(fn[:,j]).max(),resid_N=spec['equilibrium_abs_N'])
    if tag=='G100':
     ref=pick(rows(inp/'核对/换载.csv'),cond=j+1,action=dict(nominal='nominal',shared='active',bounded='bounded')[a])
     assert abs(row['u_um']-float(ref['z_um']))<1.e-6 and abs(row['n_N']-float(ref['force_N']))<1.e-5
    data.append(row)
 tab(where/('三杆事后误差.csv' if three else '事后误差.csv'),data)
if __name__=='__main__':trial(D/'示例/换载与模型','--joint3'in sys.argv)
