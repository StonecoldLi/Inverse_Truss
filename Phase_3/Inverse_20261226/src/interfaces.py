"""Historical interfaces only. No external model launch and no re-tuning."""
from config import *
from scipy.special import logsumexp
DIRH=OUT/'handoff'
def ansys():
 r=P/'stage_1/T02-A/ansys';M=model(35)
 sys.path.insert(0,str(S/'S3-02/work/v1_1'));from scorer import Model,release
 c=config(M,{});T=template(M,c);q=Model(T,M.rho,M.role)
 tau=readj(OUT/'runs/policy/cuts.json')
 def values(k,step,n):
  f=r/f'job/{k}{step:02}.txt';v=np.loadtxt(f)
  assert np.array_equal(v[:,0],np.arange(1,n+1))
  return v[:,1:]
 n=len(M.x);m=len(M.c)
 assert np.array_equal(values('elem',0,m)[:,0:2],M.c+1)
 assert abs(values('xyz',1,n)-M.x).max()<1e-11
 U=[];N=[]
 for k in range(1,15):
  U.append(values('u',k,n).ravel()[M.free]);N.append(values('bar',k,m))
 U=np.array(U);N=np.array(N)
 assert abs(U[:2]-M.U.T).max()<1e-10
 y=np.vstack([((U[i:i+2]-U[:2])[:,c.rows]/(c.sig*np.sqrt(2))).ravel() for i in range(0,14,2)])
 rows=[]
 for i,a in enumerate(y):
  out=q.score(a,return_moments=False);v=release(out,tau['B_960']['tau'],tau['B_995']['tau'])
  rows.append(dict(k=2*i+1,score=out['score'],pre=' '.join(map(str,out['pre'])),leader=out['leader'],alarm=int(v['alarm']),issued=' '.join(map(str,v['issued'])),write=v['write'],point=out['point']))
 tab(DIRH/'ansys_submission.csv',rows)
 dump(DIRH/'ansys_receipt.json',dict(pred=sha(DIRH/'ansys_submission.csv'),cal=sha(OUT/'runs/policy/cuts.json'),raw={f.name:sha(f) for f in (r/'job').glob('*.txt') if f.stem[:-2] in ('u','bar','elem','xyz')}))
 keys=readt(r/'steps.csv');assert len(keys)==14
 for i,v in enumerate(rows):
  t=keys[2*i];j=int(t['member'] or 0);d=float(t['d'])
  assert t['load']=='C06' and keys[2*i+1]['load']=='W+X'
  v.update(member=j,d=d,position_ok=int(j>0 and j==v['leader']),raw_hit=int(str(j) in v['pre'].split()),effective=int(str(j) in v['issued'].split()),amp_abs=abs(v['point']-d) if j==v['leader'] else '',signal_norm=np.linalg.norm(y[i]),map_err=np.linalg.norm(y[i]-T[j-1]*d/(1-M.rho[j-1]*d)))
 tab(DIRH/'ansys_check.csv',rows)
 tab(DIRH/'ansys_stations.csv',[dict(row_order=j+1,station1=M.free[k]//3+1,axis='XYZ'[M.free[k]%3],free_row0=k,ref_C06_m=U[0,k],ref_WX_m=U[1,k]) for j,k in enumerate(c.rows)])
 print('ANSYS',[(z['member'],z['position_ok'],z['alarm'],z['write'],z['amp_abs']) for z in rows])
def mst():
 root=P.parent/'Phase_1/MST_ref_data_v2'
 out=[];mp=[];checks=[];files={}
 for dr in ('01_gable_grid','02_l_saddle','03_box_truss'):
  r=root/dr;txt=(r/'input.log').read_text(encoding='ascii').splitlines()
  for f in ('input.log','displacements.csv','member_forces.csv'):
   files[dr+'/'+f]=sha(r/f)
  def data(tag):
   i=txt.index('/'+tag+'/')+1;z=txt[i:txt.index('##',i)]
   return np.array([list(map(float,v.split())) for v in z if len(v.split())>1])
  x=data('NODECORD2');b=data('MAST_ELEMS_6');s=data('SECTION PROPERTIES')
  n,m=len(x),len(b)
  assert np.array_equal(x[:,0],np.arange(1,n+1)) and np.array_equal(b[:,0],np.arange(1,m+1))
  x=x[:,1:4];c=b[:,2:4].astype(int)-1
  assert np.array_equal(s[:,1],np.arange(1,len(s)+1))
  st=b[:,-1].astype(int)-1;D=s[st,2];t=s[st,3];A=np.pi*(D-t)*t*1.e-6
  supports=data('SUPPORT INFORMATION').astype(int);block=np.zeros_like(x,bool)
  block[supports[:,0]-1]=supports[:,1:4].astype(bool);free=np.flatnonzero(~block.ravel())
  orient=np.array([1.,1.,-1.]);X=x*orient;L,B=area(X,c)
  k=2.06e11*A/L;F=np.zeros((n,3,4));np.add.at(F[:,2,0],c.ravel(),np.repeat(.5*12.74*7850*A*L,2))
  for h,q in enumerate(('DEADLOAD','LIVELOAD1','WINDLOAD1')):
   ar=data(q);np.add.at(F[:,:,h+1],ar[:,0].astype(int)-1,ar[:,1:4]*1000)
  F*=orient[None,:,None];F=F.reshape(n*3,4)
  C=np.c_[np.eye(4),np.array([[1,1,0,0],[1.2,1.2,1.4,0],[1,1,.5,1.4],[1,1,1,0]]).T]
  cases=['SW','G_roof','Q1','W1','C1','C2','C3','C4'];K=(B.T@diags(k)@B).tocsc()
  U=np.zeros((3*n,8));U[free]=splu(K[free,:][:,free]).solve((F@C)[free]);N=k[:,None]*(B@U)
  ux=readt(r/'displacements.csv');nx=readt(r/'member_forces.csv')
  for i,case in enumerate(cases):
   arr=[q for q in ux if q['case_id']==case];bar=[q for q in nx if q['case_id']==case]
   assert [int(q['node_id']) for q in arr]==list(range(1,n+1))
   assert [int(q['element_id']) for q in bar]==list(range(1,m+1))
   au=np.array([[float(q[f'u{a}_mm']) for a in 'xyz'] for q in arr])*orient
   an=np.array([float(q['axial_kN_tension_positive']) for q in bar])
   out.append(dict(model=dr,nodes=n,members=m,case=case,source=arr[0]['source'],max_U_mm=np.max(abs(U[:,i]*1e3-au.ravel())),max_N_kN=np.max(abs(N[:,i]*.001-an))))
  for i in range(n):
   checks.append(dict(model=dr,node1=i+1,x_m=X[i,0],y_m=X[i,1],z_up_m=X[i,2],fixed_xyz=''.join(str(int(v)) for v in block[i]),available=''.join(a for a,b0 in zip('XYZ',block[i]) if not b0),C3_up_mm=U[3*i+2,6]*1e3))
  for i in range(m):
   mp.append(dict(model=dr,member1=i+1,nodeA1=c[i,0]+1,nodeB1=c[i,1]+1,area_m2=A[i],L_m=L[i],C3_axial_N=N[i,6]))
 tab(DIRH/'mst_loads.csv',out);tab(DIRH/'mst_stations.csv',checks);tab(DIRH/'mst_members.csv',mp);dump(DIRH/'mst_sources.json',files)
 print('MST',len(checks),len(mp),len(out),max(q['max_U_mm'] for q in out),max(q['max_N_kN'] for q in out))
 assert max(q['max_U_mm'] for q in out)<1e-4 and max(q['max_N_kN'] for q in out)<1e-3
if __name__=='__main__':ansys();mst()
