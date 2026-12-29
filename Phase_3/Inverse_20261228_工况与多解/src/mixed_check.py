"""Independent force-displacement checks on exported models, with no dependency on the inverse code.
Use an extracted working copy. Run python src/mixed_check.py --out new.json .
The equations are [-C B; B.T 0] [N; u_um] = [0; F_N], with C in micrometres per newton.
"""
import argparse,csv,json,math,hashlib
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.linalg import solve
if not __debug__:raise RuntimeError('Use Python without -O')
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):
 with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
def references(where,examples):
 if where.name=='换载':
  r=read(where.parent/'05_事后核对.json')
  track=rows(where.parent/'06_事后换载.csv')
  pairs={(a['model'],int(a['load'])):(float(a['rmse_vert_um']),float(a['rmse_key_N']))for a in track}
  return [r['member1']],[r['d']],r['kind'],pairs
 files={'G100':'核对/真值.json','G35':'网架输入/事后核对.json','G100_C4':'逐帧/G100_三杆_9站/truth_after.json','G100_E':'逐帧/G100_复合工况双杆/truth_after.json'}
 r=read(examples/files[where.name])
 track=rows(where.parent/('三杆事后误差.csv'if where.name=='G100_C4'else'事后误差.csv'))
 pairs={(a['model'],int(a['condition'])):(float(a['u_um']),float(a['n_N']))for a in track if a['case']==where.name}
 return r.get('I1',r.get('members1')),r.get('d',r.get('loss')),'body',pairs
def exercise(base,place,ranking):
 models=sorted([k.parent for k in place.glob('*/model.json')])
 nominal=read(place/'nominal/model.json')
 n0=base/'input'/('G%d.npz'%nominal['g'])
 assert hashlib.sha256(n0.read_bytes()).hexdigest()==nominal['source']
 x=np.array(nominal['nodes_m']);ij=np.array(nominal['members1'])-1
 free=np.array(nominal['free_dof0']);ea=np.array(nominal['EA_nominal_N'])
 with np.load(n0,allow_pickle=False)as m:
  for a,b in ((m['x'],x),(m['c'],ij),(m['free'],free),(m['E']*m['A'],ea)):np.testing.assert_allclose(a,b,rtol=1.e-14,atol=1.e-15)
 bars=len(ij);L=np.zeros(bars);B=np.zeros((bars,x.size))
 for q,(i,j)in enumerate(ij):
  v=x[j]-x[i];L[q]=math.hypot(*v)
  B[q,3*j:3*j+3]=v/L[q]
  B[q,3*i:3*i+3]=-v/L[q]
 BF=B[:,free];vert=free[free%3==2]
 trials=['held1','held2','held3']
 forces=np.zeros((x.size,len(trials)))
 for a in rows(place/'loads.csv'):
  k=3*(int(a['node1'])-1)+'XYZ'.index(a['axis'])
  assert k in free
  forces[k,trials.index(a['name'])]+=float(a['force_N'])
 names=rows(place/'key_members.csv')
 keysets=[np.array([int(t['member1'])-1 for t in names if t['name']==case])for case in trials]
 assert all(len(set(ids))==len(ids)==math.ceil(.2*bars)for ids in keysets)
 def mixed(compliance):
  M=np.block([[-np.diag(compliance),BF],[BF.T,np.zeros((len(free),len(free)))]])
  RHS=np.vstack([np.zeros((bars,3)),forces[free]])
  v=solve(M,RHS,assume_a='sym')
  n=v[:bars];u=np.zeros_like(forces);u[free]=v[bars:]
  return u,n,float(np.max(abs(BF.T@n-forces[free]))),float(np.max(abs(B@u-compliance[:,None]*n)))
 u0,n0,bal0,geom0=mixed(1.e6*L/ea)
 thresholds=[]
 for j,ids in enumerate(keysets):
  assert min(ids)>=0 and max(ids)<bars
  n=np.abs(n0[:,j]);thresholds.append(float(n[ids].min()-np.delete(n,ids).max()))
 assert min(thresholds)>-1.e-7,(place,thresholds)
 predicted={}
 for folder in models:
  s=read(folder/'model.json')
  for key in ['g','source','members1','nodes_m','free_dof0','EA_nominal_N']:assert s[key]==nominal[key]
  ee=np.array(s['EA_trial_N']);expected=ea.copy()
  for edit in s['edits']:
   i=edit['member1']-1
   assert 0<=i<bars and 0<edit['dhat']<1
   if 'EA_before_N'in edit:assert abs(ea[i]-edit['EA_before_N'])<1.e-6 and abs(ee[i]-edit['EA_updated_N'])<1.e-6
   expected[i]*=(1-edit['dhat'])
  np.testing.assert_allclose(ee,expected,rtol=1e-13,atol=1.e-6)
  u,n,bal,geom=mixed(1.e6*L/ee)
  saved_u=np.full_like(u,np.nan);saved_n=np.full_like(n,np.nan)
  for t in rows(folder/'displacement.csv'):
   i=int(t['node1'])-1;j=trials.index(t['name']);assert 0<=i<len(x) and np.isnan(saved_u[3*i,j])
   saved_u[3*i:3*i+3,j]=[float(t[l+'_um'])for l in 'XYZ']
  for t in rows(folder/'force.csv'):
   i=int(t['member1'])-1;j=trials.index(t['name'])
   assert 0<=i<bars and np.isnan(saved_n[i,j])
   assert list(ij[i]+1)==[int(t['start1']),int(t['end1'])]
   saved_n[i,j]=float(t['axial_N'])
  assert np.isfinite(saved_n).all() and np.isfinite(saved_u).all()
  predicted[folder.name]=(u,n,dict(folder=folder.relative_to(base).as_posix(),balance_N=bal,compatibility_um=geom,min_key_gap_N=min(thresholds),
     displacement_scalars=u.size,force_scalars=n.size,max_difference_um=float(abs(saved_u-u).max()),max_difference_N=float(abs(saved_n-n).max())))
 # The following section alone reads held-out labels.
 ids,loss,kind,target=references(place,base/'示例')
 ref=1.e6*L/ea
 for i,d in zip(ids,loss):
  k=i-1
  if kind=='connection':
   # Elastic bar with a series spring at the damaged end, expressed as a local flexibility.
   joint_k=ea[k]/L[k]*(1-d)/d
   ref[k]+=1.e6/joint_k
  else:ref[k]/=1-d
 true_u,true_n,b0,g0=mixed(ref)
 ranking.extend(ties(n0,true_n,keysets,predicted))
 assert len(target)==3*len(models)
 out=[]
 for name,(u,n,checks)in predicted.items():
  e_u=[];e_n=[]
  for j in range(3):
   a=np.sqrt(np.mean((u[vert,j]-true_u[vert,j])**2))
   b=np.sqrt(np.mean((n[keysets[j],j]-true_n[keysets[j],j])**2))
   ar,br=target[name,j+1]
   e_u.append(float(abs(a-ar)));e_n.append(float(abs(b-br)))
  checks.update(max_rmse_diff_um=max(e_u),max_rmse_diff_N=max(e_n),comparison_kind=kind,truth_balance_N=b0,truth_compatibility_um=g0)
  out.append(checks)
 return out
def ties(nominal,actual,nodesets,all_models):
 # Keep all strictly larger forces and take exactly r among the boundary group.
 # Extremize paired changes of mean square on ONE common set of rods.
 v=[]
 for j in range(3):
  ref=np.abs(nominal[:,j])
  size=len(nodesets[j]);level=np.sort(ref)[-size]
  for tol in (1.e-8,1.e-7,1.e-6):
   fixed=ref>level+tol;which=abs(ref-level)<=tol
   r=int(size-fixed.sum());p=int(which.sum())
   assert 0<r<=p
   keep=np.zeros(len(ref),bool);keep[nodesets[j]]=True
   assert np.all(keep[fixed])and not np.any(keep[~(fixed|which)])and keep[which].sum()==r
   def interval(a):
    c=a[fixed].sum();w=np.sort(a[which])
    return float((c+w[:r].sum())/size),float((c+w[-r:].sum())/size)
   data={k:(m[1][:,j]-actual[:,j])**2 for k,m in all_models.items()}
   for k,e in data.items():
    ref0=data['nominal'];lo,hi=interval(e);obs=float(np.sqrt(e[keep].mean()))
    dmin,dmax=interval(e-ref0)
    # Independently enumerate the tied subsets (at most four in these files).
    frozen=np.flatnonzero(fixed).tolist();choices=list(combinations(np.flatnonzero(which).tolist(),r))
    assert len(choices)==math.comb(p,r)
    tested=[]
    for other in choices:
     take=frozen+list(other)
     tested.append((float(np.mean(e[take])),float(np.mean(e[take])-np.mean(ref0[take]))))
    np.testing.assert_allclose([lo,hi,dmin,dmax],[min(a for a,b in tested),max(a for a,b in tested),min(b for a,b in tested),max(b for a,b in tested)],atol=1.e-10,rtol=1.e-10)
    delta=float((e-ref0)[keep].mean())
    # Change in squared error is in N^2. A sign crossing refers to the same set of probes.
    flag='unchanged'if dmin==dmax==0 else 'reduced'if dmax<0 else 'increased'if dmin>0 else 'sensitive'
    ls,hs=math.sqrt(lo),math.sqrt(hi)
    assert ls-1.e-8<=obs<=hs+1.e-8 and dmin-1.e-9<=delta<=dmax+1.e-9
    v.append(dict(path=all_models[k][2]['folder'],model=k,load=j+1,abs_tolerance_N=tol,key_size=size,
     threshold_N=float(level),boundary_rods1=[int(t+1)for t in np.flatnonzero(which)],select=r,of=p,cut_splits_group=(r<p),
     combinations=math.comb(p,r),frozen_rmse_N=obs,rmse_min_N=ls,rmse_max_N=hs,
     mse_delta_fixed_N2=delta,mse_delta_min_N2=dmin,mse_delta_max_N2=dmax,
     effect_vs_nominal=flag))
 return v
def main(base):
 cases=sorted(p.parent for p in (base/'示例').rglob('key_members.csv'))
 ranking=[]
 full=[t for place in cases for t in exercise(base,place,ranking)]
 info=dict(cases=len(cases),models=len(full),checks_per_model=3,held_out_comparisons=len(full)*3,
    displacement_scalars=sum(t['displacement_scalars']for t in full),force_scalars=sum(t['force_scalars']for t in full),
    min_key_gap_N=min(t['min_key_gap_N']for t in full))
 for key in ['balance_N','compatibility_um','truth_balance_N','truth_compatibility_um','max_difference_um','max_difference_N','max_rmse_diff_um','max_rmse_diff_N']:
  info[key]=max(z[key]for z in full)
 sets=[]
 for eps in (1.e-8,1.e-7,1.e-6):
  ss=[x for x in ranking if x['abs_tolerance_N']==eps]
  sets.append([(v['path'],v['load'],v['boundary_rods1'],v['select'],v['effect_vs_nominal'])for v in ss])
 assert sets[0]==sets[1]==sets[2]
 sub=[x for x in ss if x['cut_splits_group']]
 info.update(cut_case_load_pairs=len(set((str(Path(i['path']).parent),i['load'])for i in sub)),cut_model_load_pairs=len(sub),
  largest_rmse_span_N=max(x['rmse_max_N']-x['rmse_min_N']for x in sub),sign_crosses_zero=sum(x['effect_vs_nominal']=='sensitive'for x in ss),
  largest_enumeration=max(x['combinations']for x in ss),tolerance_sets_equal=True)
 print(info,flush=True)
 assert info['cases']==20 and info['models']==44
 for key in ['balance_N','truth_balance_N','max_difference_N','max_rmse_diff_N']:assert info[key]<1.e-6,key
 for key in ['compatibility_um','truth_compatibility_um','max_difference_um','max_rmse_diff_um']:assert info[key]<1.e-7,key
 assert len(ranking)==len(full)*9
 return dict(summary=info,details=full,tie_checks=ranking)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True)
 a=p.parse_args();base=Path(__file__).resolve().parents[1]
 r=main(base)
 with a.out.open('x',encoding='utf-8')as f:json.dump(r,f,indent=2,ensure_ascii=False)

