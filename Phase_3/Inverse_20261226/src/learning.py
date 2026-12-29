"""Controlled displacement-head experiment. No access to other historical graphs."""
from base import *
import ast
from numpy.linalg import norm
import torch
torch.set_num_threads(1)
HIST=P.parent/'Phase_2/stage_2/03'
ops=HIST/'ops.py';frozen=HIST/'runs/0aP_130_11/weights.npz'
assert sha(ops)=='e29efbf885ed2f3f05d42b5057af22f7747ecefa0576a3288ec0371dd29b31a7'
assert sha(frozen)=='dd6b4e5048be798a01037f56dcaf2bb9b0f8e2560c38923a7f1b8ac255cc78b4'
def ops_pure():
 allow={'need','state','geom','block','graph','code','init','encode'}
 a=ast.parse(ops.read_text(encoding='utf8')); a.body=[i for i in a.body if isinstance(i,ast.FunctionDef) and i.name in allow]
 ns=dict(np=np,norm=norm,WIDTH=48);exec(compile(a,str(ops),'exec'),ns)
 return NS(**ns)
o=ops_pure();T=lambda u:torch.as_tensor(u,dtype=torch.float64)
def feats(M,rows):
 f=M.free;x=M.x;i,j=M.c.T;n=len(x)
 X=dict(xyz_m=x,connectivity=M.c,area_m2=M.A,E_Pa=M.E,length_m=M.L,member_role=M.role,free=f,fixed=np.setdiff1d(np.arange(x.size),f),H__A=M.A,H__E=M.E)
 a=o.graph(X,M.k,heads=False)
 F=np.zeros((2,x.size));F[:,f]=M.F[:,:2].T;z=o.code(a,F);force=F.reshape(2,n,3)
 h,b=a['pool'][:,1:3].T*(2000*n)
 dh,db=(h[i]+h[j])/2,(b[i]+b[j])/2
 moment=np.column_stack((dh,db,dh*db,((x[j,2]-x[i,2])/M.L)**2))
 att=a['pool'][:,6:10];deg=np.bincount(np.r_[i,j],minlength=n)
 dc=-((att[j]/deg[i,None])[:,None,:,None]*force[:,i].transpose(1,0,2)[:,:,None,:]+(att[i]/deg[j,None])[:,None,:,None]*force[:,j].transpose(1,0,2)[:,:,None,:]).reshape(len(i),2,12)
 pick=f[rows]//3
 anchor=((pick[None]==i[:,None])|(pick[None]==j[:,None]))
 return NS(a=a,z=T(z),g=T(a['g']),dc=T(dc),dg=T(.02*moment),U=T(a['U'][rows]),anchor=T(.025*anchor))
def params(u,W):
 h0=u.z@W[0];p0=u.g@W[1];head=W[2]@u.U.T
 return h0,p0,head
def forward(u,W,ix,d,grad=True):
 h,p,head=params(u,W)
 dh=u.dc[ix]@W[0][-12:];dt=u.dg[ix]@W[1][-4:];q=u.anchor[ix,None,:]
 d=d[:,None,None];t=torch.tanh(p+d*dt[:,None,:])
 mid=h+d*dh
 y=(mid*(1+t))@head;yp=y*(1+d*q);base=(h*(1+torch.tanh(p)))@head
 if not grad:return yp,base,None
 dy=(dh*(1+t)+mid*(1-t**2)*dt[:,None,:])@head
 return yp,base,dy*(1+d*q)+y*q
def training(g):
 assert 0<=g<=24
 f=P/f'stage_1/T03-A/registry/{g:02d}.npz'
 with np.load(f,allow_pickle=False) as x:
  X,c,free,E,A,L,rho,N,role,F=[x[k] for k in 'xyz_m connectivity free E_Pa area_m2 length_m rho N member_role force'.split()]
 k=E*A/L;B=area(X,c)[1][:,free];lu=splu((B.T@diags(k)@B).tocsc())
 F=F.reshape(2,-1).T[free];U=lu.solve(F)
 V=lu.solve(B.T.toarray(order='F'));assert np.allclose(k[:,None]*(B@U),N,rtol=1e-6,atol=1e-5)
 M=NS(x=X,c=c,free=free,A=A,E=E,L=L,k=k,F=F,role=role)
 h=feats(M,np.arange(len(free)));h.U0=T(U.T);h.mass=(V**2).sum(0)*(N**2).sum(1);h.r=T(rho)
 h.V=T(V.T);h.N=T(N);h.s0=float((U**2).sum());h.s1=h.mass.mean()
 return h
def train():
 r=OUT/'runs/learning';r.mkdir(exist_ok=False)
 dump(r/'training.json',dict(start=time.strftime('%FT%T%z'),plan=sha(DIR/'plans/05.md'),ops=sha(ops),code=sha(__file__),files={i:sha(P/f'stage_1/T03-A/registry/{i:02d}.npz') for i in range(25)}))
 data=[training(g) for g in range(25)]
 rows=[];summ=[]
 for seed in [11,29,47]:
  for mode in ['U','D','J']:
   rg=np.random.default_rng(20261226+seed)
   W=[torch.nn.Parameter(T(w)) for w in o.init(seed,data[0].a,True)]
   opt=torch.optim.Adam(W,lr=.001);tic=time.perf_counter();buf=[]
   for step in range(2500):
    g=step%25;u=data[g]
    ix=np.r_[rg.integers(len(u.r),size=16),rg.choice(len(u.r),size=16,p=u.mass/u.mass.sum())]
    d=T(rg.uniform(.10,.25,32));w=1./(1.-d*u.r[ix])
    T0=u.V[ix,None,:]*u.N[ix,:,None];target=T0*(d*w)[:,None,None];j=T0*w[:,None,None]**2
    pred,b,jp=forward(u,W,ix,d)
    loss=((pred-u.U0-target)**2).sum()/32/u.s0
    inc=((pred-b-target)**2).sum()/32/(.175**2*u.s1)
    jac=((jp-j)**2).sum()/32/u.s1
    full=loss+(inc if mode!='U' else 0)+(jac if mode=='J' else 0)
    assert torch.isfinite(full)
    opt.zero_grad();full.backward();torch.nn.utils.clip_grad_norm_(W,5.);opt.step()
    buf.append([float(t.detach()) for t in (loss,inc,jac,full)])
    if (step+1)%125==0:
     rows.append(dict(seed=seed,mode=mode,step=step+1,**dict(zip(['total','increment','derivative','loss'],np.mean(buf,0)))))
     buf=[]
   dest=OUT/f'models/NN_{mode}{seed}.npz';np.savez(dest,**{f'w{i}':q.detach().numpy() for i,q in enumerate(W)})
   summ.append(dict(seed=seed,mode=mode,seconds=time.perf_counter()-tic,params=sum(x.numel() for x in W),file=dest.name,sha=sha(dest)))
   print(summ[-1],flush=True);tab(r/'training_cost.csv',summ);tab(r/'training_curve.csv',rows)
def loadweights(key):
 with np.load(frozen if key=='frozen' else OUT/f'models/NN_{key}.npz',allow_pickle=False) as v:
  return [T(v[f'w{i}'][99] if key=='frozen' else v[f'w{i}']) for i in range(3)]
if __name__=='__main__':train()
