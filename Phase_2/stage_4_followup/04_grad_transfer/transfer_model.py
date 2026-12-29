"""Paired known-damage supervised readout. No FE quantity is required at inference."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from graphnet import *
FOLDER=GRAD/'transfer'
PROBES=32
ANCHORS=12
NADJ=8
def nominal(x,net):
    # Frozen structural embeddings alongside the independent directly predicted nominal member force.
    d=prepare(x);ell=x['length_m'];p=x['xyz_m'];e=x['connectivity'];a,b=e.T
    v=tensorize(d)
    with torch.no_grad():
        Z,H,*_=net.encode(v)
        Z,H=Z[0].numpy(),H[0].numpy()
    k=d['k'][:,0];kb=k.mean();L=ell.mean()
    fixed=d['fix'];center=p.mean(0);h=np.ptp(p,axis=0).max()
    # Keep normalized positions and axis covariation explicit. All unit-direction combinations are end-symmetric.
    axis=d['dir']
    node=np.c_[d['node'][:,:8],fixed,d['degree']/8.,np.tanh(Z)]
    edge=np.c_[d['edge'][:,:15],d['edge'][:,19:22],ell/L,k/kb,(fixed[a]+fixed[b])/2,np.tanh(H)]
    vloc=(p[a]+p[b])/2;zrows=np.flatnonzero(x['free']%3==2)
    return dict(x=x,zrows=zrows,znodes=x['free'][zrows]//3,edge=edge,node=node,
        vec=axis,centers=vloc,L=L,h=h,kbar=kb,N=predict(net,x)[1])
def features(ctx,i,Z,J):
    # Z indexes the free vertical sub-field. J indexes member rows.
    x=ctx['x'];p=x['xyz_m'];e=x['connectivity'];a,b=e[i]
    c=ctx['centers'];u=ctx['vec'];kn=ctx['znodes'][Z]
    zpos=p[kn];jpos=c[J];r=ctx['edge'][i]
    def loc(t):
        g=(t-c[i])/ctx['L'];w=norm(g,axis=1,keepdims=True)
        return np.c_[g*ctx['L']/ctx['h'],g/np.maximum(w,.01),w/(w+1.),np.exp(-w),np.exp(-.25*w),
             ((g@u[i])[:,None]*u[i])/(1+w),np.square(g@u[i])/(1+w[:,0])**2]
    same=((kn==a)|(kn==b)).astype(float)
    A=np.c_[np.tile(r,(len(Z),1)),ctx['node'][kn],loc(zpos),same]
    shared=np.isin(e[J],[a,b]).sum(1)
    B=np.c_[np.tile(r,(len(J),1)),ctx['edge'][J],loc(jpos),shared,(J==i).astype(float),(u[J]@u[i])**2]
    return A,B
def subhead(n):
    return nn.Sequential(nn.Linear(n,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,2))
class Increment(nn.Module):
    def __init__(self,dims):
        super().__init__();self.dims=dims
        self.z=subhead(dims[0]);self.axial=subhead(dims[1])
    def forward(self,A,B):
        return torch.stack((self.z(A),self.axial(B)),dim=1)
def restore_delta(arm,seed):
    netfile=FOLDER/f'{arm}_{seed}.pt'
    info=jread(netfile.with_suffix('.json'))
    assert info['sha']==sha(netfile) and info['model_sha']==sha(Path(__file__))
    z=torch.load(netfile,weights_only=True,map_location='cpu')
    head=Increment(z['dims']).double();head.load_state_dict(z['state'])
    return head.eval(),z['scales'].numpy()
def increment(ctx,i,d,headscale):
    net,sc=headscale;n=ctx['N'][:,i,None]
    A,B=features(ctx,i,np.arange(len(ctx['znodes'])),np.arange(len(ctx['edge'])))
    with torch.no_grad():
        z=net.z(to_t(A)).numpy()*sc[0]/ctx['kbar']
        f=net.axial(to_t(B)).numpy()*sc[1]
    return [n*d*(v[:,0]+d*v[:,1])[None] for v in [z,f]]
