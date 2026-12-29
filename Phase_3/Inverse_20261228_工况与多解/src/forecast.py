"""Re-run inversion from proposed measurements, write model copies and predict new loads.
No truth data or measured prediction-target responses are read by this script.
"""
from core import *
from identify import execute
from ccases import basis,frozen,heldout
from invert import invert,read_csv
from argparse import ArgumentParser
def loadmatrix(z,file,h):
 if file is None:
  return h.F,['held1','held2','held3']
 d=rows(file)
 if not d:raise ValueError('Provide one or more force rows.')
 names=list(dict.fromkeys(row['name']for row in d));F=np.zeros((len(z.free),len(names)))
 seen=set()
 for row in d:
  n=int(row['node1']);a=row['axis'];name=row['name'];val=float(row['force_N'])
  if not (1<=n<=z.n and a in ('X','Y','Z') and name.strip()and np.isfinite(val)):raise ValueError('Invalid load definition.')
  k=3*(n-1)+'XYZ'.index(a);flag=(name,n,a)
  if k not in z.free or flag in seen:raise ValueError('Forces must be on free DOFs, one value per load and coordinate.')
  seen.add(flag);F[np.searchsorted(z.free,k),names.index(name)]=val
 if np.any(np.max(abs(F),axis=0)==0):raise ValueError('Do not use an empty load.')
 return F,names
def prediction(z,proposal,F,names,folder):
 # The element properties are stored as effective EA, without interpreting the loss as a change of diameter or E.
 I=np.array([int(a['member1'])-1 for a in proposal],dtype=int);d=np.array([a['dhat']for a in proposal],dtype=float)
 assert len(set(I))==len(I) and (I>=0).all() and (I<z.m).all() and (d>=.10-1.e-10).all()and(d<=.25+1.e-10).all()
 EA=z.E*z.A;Ea=EA.copy();Ea[I]*=1.-d
 U,N=direct(z,F,I,d)
 err=abs((z.B.T@N)-F).max();assert err<max(1.e-6,abs(F).max()*1.e-8)
 meta=dict(scope='同一铰接结构，未叠加工况偏差。EA 为等效轴向刚度，未推断其形成原因。',g=z.g,source=digest(ROOT/f'input/G{z.g}.npz'),
  nodes_m=z.x,members1=z.c+1,free_dof0=z.free,EA_nominal_N=EA,EA_trial_N=Ea,edits=proposal,notes='节点连续排列，每节点 X、Y、Z。约束分量取零，拉力为正。',equilibrium_abs_N=float(err))
 folder.mkdir(exist_ok=False)
 dum(folder/'model.json',meta)
 full=np.zeros((3*z.n,len(names)));full[z.free]=U*1.e6
 tab(folder/'displacement.csv',[dict(name=a,node1=j+1,X_um=full[3*j,k],Y_um=full[3*j+1,k],Z_um=full[3*j+2,k])for k,a in enumerate(names)for j in range(z.n)])
 tab(folder/'force.csv',[dict(name=a,member1=j+1,start1=z.c[j,0]+1,end1=z.c[j,1]+1,axial_N=N[j,k])for k,a in enumerate(names) for j in range(z.m)])
 return U,N
def run(folder,first=None,additional=None,g=100,case=None,raw=None,loads=None,joint3=False):
 if folder.exists():raise FileExistsError('Choose a new output folder. No original file will be changed.')
 variants={'nominal':[]}
 if first is not None:
  assert g in (35,100)and case is None and raw is None and not joint3
  o=execute(first,additional,g=g);u='after' if additional else 'before'
  variants.update(shared=o[u]['common_update'],bounded=o['bounded_'+u]['proposal'])
  z=basis(frozen(g,'lean'))
 elif case:
  c=J(case)
  if additional:raise ValueError('For C1 measurements only.')
  if str(c.get('scheme','')).startswith('ED_'):
   if raw or joint3:raise ValueError('Use the completed joint data in JSON.')
   from joint_aux import inferED,configED
   o=inferED(c)
   if o['stage']!='complete':raise ValueError('Complete both ends of the joint request first.')
   z=basis(configED(c['scheme'].split('_')[1]));variants.update(filtered=o['proposal'])
  elif str(c.get('scheme','')).startswith(('EB_','EC_')):
   if joint3 or raw:raise ValueError('Use the completed mean-difference EB or EC data.')
   from local_joint import localinfer,settingEB
   o=localinfer(c)
   if o['stage']!='complete':raise ValueError('Complete the requested local measurements first.')
   z=settingEB(c['geometry']['g']);variants.update(filtered=o['proposal'])
  elif c.get('scheme')in ('C3_p3','C3_p9'):
   from three import infer3,prepare3
   z=prepare3(int(c['scheme'][-1]));inp=read_csv(c,raw)if raw else c
   if joint3:
    from joint3 import infer4
    o=infer4(inp,z=z)
    def edits(y,field):return [dict(member1=j['member1'],dhat=j[field])for j in y]
    variants.update(shared=edits(o['common'],'d_hat'),bounded=edits(o['width_only'],'d_apply'),filtered=edits(o['proposal'],'d_apply'))
   else:
    o=infer3(inp,z=z)
    variants.update(filtered=[dict(member1=i['member1'],dhat=i['d_hat'])for i in o['proposal']])
  else:
   if c.get('scheme') not in ('E_p4','E_p6','E_p4linear','E_p6linear')or joint3:raise ValueError('Only supported C1, E, C3, C4, EB, EC and ED cases are accepted.')
   o=invert(read_csv(c,raw) if raw else c);variants.update(filtered=o['proposal'])
   from combined import setup
   z=setup(int(c['scheme'][3]))
 else:raise ValueError('Supply a C1 CSV or a supported configuration.')
 h=heldout(z)
 F,names=loadmatrix(z,loads,h)
 folder.mkdir(exist_ok=False,parents=True);dum(folder/'inference.json',o)
 tab(folder/'loads.csv',[dict(name=name,node1=z.free[i]//3+1,axis='XYZ'[z.free[i]%3],force_N=F[i,j])for j,name in enumerate(names)for i in np.flatnonzero(F[:,j])])
 res={tag:prediction(z,p,F,names,folder/tag)for tag,p in variants.items()}
 ix=np.argsort(-abs(res['nominal'][1]),axis=0,kind='stable')[:math.ceil(z.m*.20)]
 tab(folder/'key_members.csv',[dict(name=tag,rank1=i+1,member1=key+1)for j,tag in enumerate(names)for i,key in enumerate(ix[:,j])])
 if loads is None:assert np.array_equal(ix,h.keys)
 return res,ix
if __name__=='__main__':
 p=ArgumentParser(description=__doc__);a=p.add_mutually_exclusive_group(required=True)
 a.add_argument('--first',type=Path);a.add_argument('--case',type=Path)
 p.add_argument('--additional',type=Path);p.add_argument('--raw',type=Path);p.add_argument('--g',type=int,choices=[35,100],default=100)
 p.add_argument('--loads',type=Path);p.add_argument('--outdir',required=True,type=Path)
 p.add_argument('--joint3',action='store_true',help='For nine stations use C4 intervals and residual gate instead of the C3 benchmark.')
 x=p.parse_args();run(x.outdir,x.first,x.additional,x.g,x.case,x.raw,x.loads,x.joint3);print(x.outdir)
