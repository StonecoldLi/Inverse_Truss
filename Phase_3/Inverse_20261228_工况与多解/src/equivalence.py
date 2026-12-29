"""Indistinguishability of E, A and a serial axial slip, with a separate internal displacement unknown."""
from core import *
from ccases import basis,heldout
from scipy.special import ndtr,ndtri
def check(g):
 d=pick(J(L/'B5.json')['designs'],g=g,p=2 if g==100 else 29)
 z=basis(d);assert len(z.l)==8 and min(d['down_kN'])==max(d['down_kN'])==9.95
 h=heldout(z)
 b=z.B.toarray();n=b.shape[1];m=z.m;K=z.K.toarray()
 F=np.c_[forces(z,z.l,9.95),h.F]
 rhs=np.vstack([F,np.zeros((1,F.shape[1]))])
 rows0=[];records=[];loads=[]
 for j in range(F.shape[1]):
  for i in np.flatnonzero(F[:,j]):loads.append(dict(g=g,j=j+1,group='initial'if j<8 else'check',node1=z.free[i]//3+1,axis='XYZ'[z.free[i]%3],force_N=F[i,j]))
 t=time.perf_counter()
 for i in range(m):
  for loss in (.1,.175,.25):
   E=z.E.copy();A=z.A.copy();E[i]*=1-loss;A[i]*=1-loss
   k=E*z.A/z.L;u=np.linalg.solve((b.T*k)@b,F);f=k[:,None]*(b@u)
   kp=z.E*A/z.L;ua=np.linalg.solve(b.T@(kp[:,None]*b),F);fa=kp[:,None]*(b@ua)
   ke=z.k[i]*(1-loss)/loss
   ks=np.empty((n+1,n+1))
   ks[:n,:n]=K;ks[:n,n]=ks[n,:n]=-z.k[i]*b[i];ks[n,n]=ke+z.k[i]
   us=np.linalg.solve(ks,rhs);slide=us[n]
   defo=b@us[:n];defo[i]-=slide;fs=z.k[:,None]*defo
   err=abs(fs[i]-ke*slide).max()
   eq=max(abs(b.T@q-F).max()for q in [f,fa,fs])
   de=(b[i]@u)/z.L[i]*1e6;da=(b[i]@ua)/z.L[i]*1e6;ds=defo[i]/z.L[i]*1e6
   same=max(abs(de-da).max(),abs(de-ds-slide/z.L[i]*1.e6).max())
   uerr=max(abs(u-ua).max(),abs(u-us[:n]).max())*1.e6
   ferr=max(abs(f-fa).max(),abs(f-fs).max())
   assert max(err,eq,ferr,same,uerr)<1.e-5
   def diagnostic(gap,s):
    norm=np.linalg.norm(gap[:8]);dist=norm/(s*math.sqrt(2/8))
    return float(ndtr(dist/2)),math.ceil(8*s*s*ndtri(.8)**2/norm**2)if norm>1.e-9 else None
   strain,rs=diagnostic(de-ds,5.);slipping,rl=diagnostic(slide*1.e6,1.25)
   rows0.append(dict(g=g,member1=i+1,loss=loss,role=z.role[i],L_m=z.L[i],EA_N=z.k[i]*z.L[i],spring_N_m=ke,
    max_du_um=uerr,max_dN_N=ferr,max_equilibrium_N=eq,slip_eq_N=err,strain_identity_ue=same,
    largest_strain_gap_ue=abs(de[:8]-ds[:8]).max(),largest_slip_um=abs(slide[:8]).max()*1.e6,
    oracle_strain=strain,oracle_slip=slipping,pairs_strain_80=rs,pairs_slip_80=rl))
   if i+1==(37 if g==100 else 145):
    for j in range(F.shape[1]):
     records.append(dict(g=g,i=i+1,loss=loss,j=j+1,N_E=f[i,j],N_A=fa[i,j],N_series=fs[i,j],strain_E=de[j],strain_A=da[j],strain_series=ds[j],slip_um=slide[j]*1.e6))
 print(g,len(rows0),time.perf_counter()-t,flush=True)
 return rows0,records,loads
def main():
 lines=[];rec=[];lds=[];total=[]
 for g in [100,35]:
  a,b,c=check(g);lines+=a;rec+=b;lds+=c
  for loss in [.1,.175,.25]:
   group=[r for r in a if r['loss']==loss]
   r=dict(g=g,loss=loss,rods=len(group),du_um=max(u['max_du_um']for u in group),dn_N=max(u['max_dN_N']for u in group),
     de_ue=max(u['strain_identity_ue']for u in group),equilibrium_N=max(u['max_equilibrium_N']for u in group))
   for h in ['strain','slip']:
    v=np.array([u['oracle_'+h]for u in group])
    r.update({h+'_80':int((v>=.8).sum()),h+'_median':float(np.median(v))})
   total.append(r);print(r,flush=True)
 tab(T/'EA.csv',total);tab(T/'EA_members.csv',lines);tab(T/'EA_examples.csv',rec);tab(K/'EA_载位.csv',lds)
if __name__=='__main__':main()
