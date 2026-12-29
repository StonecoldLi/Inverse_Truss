"""Check EB using explicit element assembly, observation-side likelihood and independent one-row replay."""
from local_trial import *
from invert import parameters
def physical(z):
 F=forces(z,z.l,z.spec['down_kN']);U0,N0=direct(z,F)
 p=z.xyz[z.s].ravel();log=[];B=z.B.toarray();m=B.shape[1]
 for i in range(z.m):
  d=(.1,.175,.25)[i%3];i0=np.array([i]);c=d/(1-d*z.rho[i])
  U1,N1=direct(z,F,i0,[d])
  e0=(B@U0)*(1e6/z.L)[:,None];e1=(B@U1)*(1e6/z.L)[:,None]
  k=z.k[i];K=np.zeros((m+1,m+1));K[:m,:m]=z.K.toarray()
  K[m,m]=k/d;K[:m,m]=K[m,:m]=-k*B[i]
  S=np.linalg.solve(K,np.vstack([F,np.zeros((1,z.q))]))
  e2=B@S[:m];e2[i]-=S[m];e2*=(1e6/z.L)[:,None]
  e=z.H[:,i,None]*N0[i]*c*z.strain_map[:,None]
  a=abs(e1-e0-e).max()
  e[i]-=c*N0[i]*z.strain_map[i]
  b=abs(e2-e0-e).max()
  u=abs((U1-U0)[p].T.ravel()/z.sd-c*z.T[i]).max()
  v=abs(S[m]*1e6-z.slip[i]*c).max()
  assert max(a,b,u,v)<1.e-6
  log.append(dict(g=z.g,member1=i+1,d=d,displacement_standardized=u,strain_body_ue=a,strain_spring_ue=b,slip_um=v))
 return log
def independent(z,y,j,eps,U,mode):
 use,ne,rpt,sd=MODES[mode]
 # Build concatenated whitened templates from the free-DOF flexibility before optimizing the common scalar.
 b=z.B[j].toarray()
 shift=1.e6*(b@z.V)/z.L[j,None]
 fields=[]
 for form in [0,1,2]:
  t=[z.T];v=[y]
  if use:
   C=shift.copy()
   if form:C[np.arange(3),j]-=z.strain_map[j]
   t.append((C.T[:,:,None]*z.N[:,None,:]).reshape(z.m,-1)/2.5);v.append(eps.ravel()/2.5)
  if ne:
   D=np.zeros((z.m,3,ne,z.q));w=sd*np.sqrt(2/rpt)
   if 1<=form<=ne:D[j,np.arange(3),form-1,:]=1.e6*z.N[j]/z.k[j,None]
   t.append(D.reshape(z.m,-1)/w);v.append(U.ravel()/w)
  full=np.column_stack(t);xin=np.concatenate(v)
  ll,desc=parameters(z,full,xin)
  fields.append(ll)
 return np.r_[fields[0],np.logaddexp(fields[1],fields[2])-math.log(2)]-math.log(2)
def check(test):
 p=config(test);tag='EBtest' if test else'EB'
 path=R/'observed'/tag;seal=J(K/(tag+'_动作摘要.json'));checkdir(path,seal['actions'])
 eq=[];scores=[]
 for g in p['g']:
  z=settingEB(g);eq+=physical(z)
  for part in (1,2):
   save=vars(npz(path/f'G{g}_{part}.npz'))
   for start,kind,y,m,E,U in generate(z,p,part):
    if start:break
    for i in range(3):
     j=m.j[i];raw=initial(z,y[i:i+1]);assert np.array_equal(raw.j[0],j)
     for mode in p['modes']:
      a=base(z,raw,E[i:i+1]if MODES[mode][0]else None)
      ans=accept(z,raw,a,mode,U[mode][i:i+1]if mode in U else None,True)
      ref=independent(z,y[i],j,E[i],U[mode][i]if mode in U else None,mode)
      err=float(abs(ans['logs'][0]-ref).max());assert err<1.e-6
      step=abs(float(save[f'{kind}_{mode}_score'][i]-ans['score'][0]))
      assert step<1.e-6
      for k in ('kind','member','strong'):assert save[f'{kind}_{mode}_{k}'][i]==ans[k][0]
      scores.append(dict(g=g,form=kind,mode=mode,row0=i,all_log_diff=err,score_diff=step))
 print('equilibrium',len(eq),'largest',max(max(t['displacement_standardized'],t['strain_spring_ue'],t['slip_um'],t['strain_body_ue']) for t in eq))
 print('replay',len(scores),'largest',max(t['all_log_diff']for t in scores))
 if not test:
  tab(K/'EB_逐杆复算.csv',eq);tab(K/'EB_联合得分.csv',scores)
if __name__=='__main__':check('--test'in sys.argv)
