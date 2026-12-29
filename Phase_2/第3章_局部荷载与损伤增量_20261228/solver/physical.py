"""Shared physical coupling. A 54-coordinate Ritz space with load-independent moment constraints.
Construction uses geometric fields and K only. The learned part never reads a requested load.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from coarse import *
import torch
from torch import nn
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
torch.backends.cuda.matmul.allow_tf32=False
DEPTH=64
EXTRA=16
OMEGA=1.55
MOM=.8
def orth(V):
    q,r=np.linalg.qr(V,mode='reduced')
    if min(abs(r.diagonal()))<1e-11*norm(r):raise ValueError('rank deficient grid basis')
    return q*np.sign(r.diagonal())
def fields(x):
    # Geometric columns for vertical corrections along X and Y. All are independent of load values or positions.
    p=x['xyz_m'];n=len(p)
    a,b=((p[:,:2]-p[:,:2].min(0))/np.ptp(p[:,:2],axis=0)).T
    top=np.zeros(n);top[np.unique(x['connectivity'][x['member_role']=='upper_chord'])]=1
    wx=np.where(np.isclose(a,0)|np.isclose(a,1),.5,1.)
    wy=np.where(np.isclose(b,0)|np.isclose(b,1),.5,1.)
    q=[np.cos(h*np.pi*a) for h in range(1,9)]+[np.cos(h*np.pi*b) for h in range(1,5)]
    q.extend(np.cos(i*np.pi*a)*np.cos(j*np.pi*b) for i in (1,2) for j in (1,2))
    z=np.zeros((len(p)*3,len(q)));z[2::3]=np.stack(q,axis=1)*(top*wx*wy)[:,None]
    return z[x['free']]
def local_descriptor(x):
    # One edge-to-node aggregation, independent of nodal and member numbering.
    p=x['xyz_m'];n=len(p);i,j=x['connectivity'].T;ell=x['length_m']
    unit=(p[j]-p[i])/ell[:,None];s=np.zeros_like(p);s.ravel()[x['fixed']]=1
    h=max(np.ptp(p,axis=0))
    deg=np.bincount(x['connectivity'].ravel(),minlength=n)[:,None]
    upper=np.zeros(n);upper[np.unique(x['connectivity'][x['member_role']=='upper_chord'])]=1
    pos=(p-p.mean(0))/h
    feats=np.c_[pos,np.abs(pos),s,upper,deg/8.,np.tile(np.r_[np.ptp(p,axis=0)/h,s.sum(0)/np.sqrt(n),np.sqrt(n)/20,h/45],(n,1))]
    msg=np.c_[np.ones(len(ell)),ell/ell.mean(),unit**2,abs(unit),unit[:,0]*unit[:,1],unit[:,1]*unit[:,2],unit[:,2]*unit[:,0]]
    return feats,msg
def descriptor(x,k):
    feats,msg=local_descriptor(x);i,j=x['connectivity'].T
    m=np.zeros((len(feats),msg.shape[1]))
    for u in (i,j):np.add.at(m,u,(k/k.mean())[:,None]*msg)
    return np.c_[feats,m/8.,np.ones(len(feats))]
def trial(x,system_data=None,kind='Learned',diagnostics=None):
    bf,bc,k,K=system(x) if system_data is None else system_data
    scale=k.mean();A=K/scale
    V,phi=shapes(x);D=stepper(x,k/scale)
    for _ in range(4):V=V-(2/3)*D(A@V)
    V=orth(V)
    if kind=='V4':return V
    # Equivalent moment constraints with improved conditioning.
    phi=orth(phi);Y=D(phi)
    inv=np.linalg.solve(phi.T@Y,Y.T).T
    if kind=='V64':
        state=V.copy();forcing=None
    else:
        Psi=fields(x)
        state=np.c_[V,np.zeros_like(Psi)];forcing=Psi
    past=state
    for step in range(DEPTH):
        R=A@state
        if forcing is not None:R[:,54:]-=forcing
        R=D(R);R-=inv@(phi.T@R)
        new=state-OMEGA*R+MOM*(state-past)
        past,state=state,new
    if diagnostics is not None:
        diagnostics.update(moment_error=relative(phi.T@state[:,:54],phi.T@V),dc_norm=norm(state[:,:54]-V))
    if kind=='V64':return state
    energy=np.sqrt(np.maximum(1e-18,(state*(A@state)).sum(0)))
    Z=state[:,54:]/energy[54:]
    return np.c_[V,state[:,:54]-V,Z],energy[:54],descriptor(x,k)
class Correction(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.d=d;self.pre=nn.Sequential(nn.Linear(d-1,24),nn.Tanh(),nn.Linear(24,16),nn.Tanh())
        self.head=nn.Sequential(nn.Linear(32,32),nn.Tanh(),nn.Linear(32,1+EXTRA*54))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
    def forward(self,x,scale):
        valid=x[:,:,-1:]
        a=self.pre(x[:,:,:-1])*valid
        h=torch.cat((a.sum(1)/valid.sum(1),a.square().sum(1)/valid.sum(1)),dim=1)
        v=self.head(h)
        g=torch.tanh(v[:,:1])
        W=.05*torch.tanh(v[:,1:].reshape(-1,EXTRA,54))*scale[:,None]
        return g,W
def restore(path):
    rec=torch.load(path,map_location='cpu',weights_only=True)
    net=Correction(rec['d']).double()
    net.load_state_dict(rec['state']);return net.eval()
def build_basis(x,sys0,name,net=None,diag=None):
    if net is None:return trial(x,sys0,name,diag)
    T,en,des=trial(x,sys0,name,diag)
    with torch.no_grad():
        a,W=net(torch.from_numpy(des[None]),torch.from_numpy(en[None]))
        a=a.item();W=W.numpy()[0]
    if diag is not None:diag.update(gate=a,W_norm=norm(W))
    return T[:,:54]+a*T[:,54:108]+T[:,108:]@W
def predict_basis(name,net,x,F,diag=None):
    sys0=system(x)
    V=build_basis(x,sys0,name,net,diag)
    return ritz(x,F,V,*sys0,diagnostics=diag)
def basis_methods():
    methods=[]
    for name in ('V4','V64'):
        methods.append((name,0,lambda x,F,n=name:predict_basis(n,None,x,F)))
    for seed in SEEDS:
        p=BAS/f'net_{seed}.pt';r=jread(BAS/f'run_{seed}.json')
        assert r['sha']==sha(p) and r['step']==20000 and r['net_sha']==sha(ROOT/'physical.py')
        net=restore(p)
        methods.append(('Learned',seed,lambda x,F,n=net:predict_basis('Learned',n,x,F)))
    return methods
