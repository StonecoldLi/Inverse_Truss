"""Structure-conditioned linear graph operator. No FE solve, load dictionary or response feature.
Tensor axes are batch, nodes (bars), channels except F with separate load axis.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from core import *
from scipy.sparse.csgraph import dijkstra
import torch
from torch import nn
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
torch.use_deterministic_algorithms(True)
def prepare(x,nmax=None,mmax=None):
    p=x['xyz_m'];ed=x['connectivity'];i,j=ed.T
    n,m=len(p),len(ed);ell=x['length_m'];d=(p[j]-p[i])/ell[:,None]
    k=x['E_Pa']*x['area_m2']/ell;scale=k.mean()
    span=np.ptp(p,axis=0);h=max(span[:2].max(),1e-10);l=ell.mean()
    pos=(2*p-p.max(0)-p.min(0))/np.maximum(span,1e-8)
    a,b,z=pos.T
    support=np.zeros_like(p);support.reshape(-1)[x['fixed']]=1.
    c=support.sum(0);cx,cy,cz=np.maximum(1.,c)
    degree=np.bincount(ed.ravel(),minlength=n)
    mask=np.ones(n)
    roles=x.get('member_role',np.full(m,'bar'))
    ec=np.stack([roles==r for r in ['upper_chord','lower_chord','web']],1).astype(float)
    top=np.zeros(n);bottom=top.copy()
    top[ed[ec[:,0]>0].ravel()]=1;bottom[ed[ec[:,1]>0].ravel()]=1
    level=top-bottom
    adj=sp.csr_matrix((np.ones(m),(i,j)),shape=(n,n))
    src=np.where(support.sum(1)>0)[0]
    if not len(src) or min(degree)==0:raise ValueError('missing support or isolated node')
    gd=dijkstra(adj,directed=False,indices=src,unweighted=True,min_only=True)
    if not np.isfinite(gd).all():raise ValueError('disconnected free component')
    dst=np.linalg.norm(p[:,None]-p[None,src],axis=2)/h;md=dst.min(1)
    dx=[]
    for col in range(3):
        act=support[src,col]>0
        if act.any():
            ds=dst.copy();ds[:,~act]=np.inf
            dmin=ds.min(1); wt=np.exp(-9*(ds-dmin[:,None]));wt/=wt.sum(1,keepdims=True)
            dx.extend([dmin,np.exp(-8*dmin),*(wt@pos[src,:2]-pos[:,:2]).T])
        else:dx.extend([np.ones(n)]*4)
    # Smooth, overlapping partitions. Region slots are virtual force-aggregation nodes.
    centers=np.array([(u,v) for u in (-1.,0.,1.) for v in (-1.,0.,1.)])
    w=np.exp(-2.8*(((pos[:,None,:2]-centers[None])**2).sum(-1)))
    w/=w.sum(1,keepdims=True)
    corner=np.exp(-4*((abs(a)-1)**2+(abs(b)-1)**2))
    side=np.minimum(1-abs(a),1-abs(b))
    graph=np.r_[span/h,span[:2]/(l*15),l/3,span[2]/l/3,np.sqrt(n)/20,c/np.sqrt(n),4/np.maximum(c,1.),
        degree.mean()/8, np.std(k/scale), (x['area_m2']*x['E_Pa']).std()/(x['area_m2']*x['E_Pa']).mean(),
        np.mean(np.abs(d),axis=0),np.mean(d**2,axis=0),np.mean(d[:,2]**4),np.mean(level*z),
        (support.T@(a*a-b*b))/np.maximum(c,1)]
    # Last two stiffness statistics are replaced with differentiable tensors below.
    graph=np.delete(graph,[14,15])
    node=np.column_stack((pos,level,a*b,a*a,b*b,a*b*b,b*a*a,z*a,z*b,level*a,level*b,level*a*b,level*a*a,level*b*b,
        degree/8.,support,gd*l/h,np.exp(-.7*gd),md,np.exp(-8*md),corner,corner*a,corner*b,side,np.exp(-side*h/l),*dx,
        w, np.sin(np.pi*a),np.sin(np.pi*b),np.cos(np.pi*a),np.cos(np.pi*b)))
    mx=(pos[i]+pos[j])/2.;ma,mb,mz=mx.T
    dd=np.column_stack([d**2,d[:,0]*d[:,1],d[:,0]*d[:,2],d[:,1]*d[:,2]])
    edge=np.column_stack((mx,ma*mb,ma**2,mb**2,mz*ma,mz*mb,(level[i]+level[j])/2.,dd,abs(d),ell/l,
        ec,np.maximum(support[i],support[j]),np.minimum(gd[i],gd[j])*l/h,(degree[i]+degree[j])/16,
        (corner[i]+corner[j])*.5, np.minimum(md[i],md[j]),(np.exp(-8*md[i])+np.exp(-8*md[j]))*.5))
    # Scale the three readouts using only size, support counts and mean stiffness.
    fac_u=3.5/(.25+cz/np.sqrt(n))*4/cy
    fac_n=3.6/np.sqrt(n)*4/np.sqrt(cz*cy)
    fac_r=1/np.maximum(c,1)
    def pad(a,l):
        if l is None or len(a)==l:return a
        z=np.zeros((l,)+a.shape[1:],dtype=a.dtype);z[:len(a)]=a;return z
    V=lambda a:pad(a,nmax);E=lambda a:pad(a,mmax)
    return dict(node=V(node),edge=E(edge),connect=E(ed),dir=E(d),dyad=E(dd),region=V(w),
        nmask=V(mask[:,None]),emask=E(np.ones((m,1))),fix=V(support),degree=V(degree[:,None].astype(float)),
        k=E(k[:,None]),ell=E(ell[:,None]),graph=graph,fac=np.r_[fac_u,fac_n,fac_r])
def to_t(a,device='cpu',dtype=torch.float64):
    return torch.as_tensor(a,dtype=torch.long if a.dtype.kind in 'iu' else dtype,device=device)
def tensorize(x,device='cpu',dtype=torch.float64):
    return {k:to_t(v[None],device,dtype) for k,v in x.items()}
def get_ends(u,ii,jj):
    b,n,r=u.shape;A=u.reshape(-1,r)
    return (A.index_select(0,ii.flatten()).view(b,-1,r),A.index_select(0,jj.flatten()).view(b,-1,r))
def scatter_pair(v,w,ii,jj,n):
    b,m,r=v.shape
    z=v.new_zeros((b*n,r))
    return z.index_add_(0,ii.flatten(),v.reshape(-1,r)).index_add_(0,jj.flatten(),w.reshape(-1,r)).view(b,n,r)
def mlp(a,b,c,depth=1):
    layers=[nn.Linear(a,b),nn.SiLU()]
    for j in range(depth-1):layers.extend([nn.Linear(b,b),nn.SiLU()])
    return nn.Sequential(*layers,nn.Linear(b,c))
def sizes(d):return tuple(d[k].shape[-1] for k in ('node','edge','graph'))
class LinearGraph(nn.Module):
    """Only structural encoders contain biases and nonlinear activations."""
    def __init__(self,dims,h=48,e=32,g=48,l=12):
        super().__init__()
        x,y,z=dims;self.dims=dims;self.h=h;self.g=g;self.l=l
        self.global_net=mlp(z+2,h,2*h,2)
        self.node_net=mlp(x+8,h,h)
        self.edge_net=mlp(y+2,e,e)
        self.ef=nn.Linear(h,16)
        self.message=mlp(e+32,e,16)
        self.node_post=mlp(h+16,h,h,2)
        self.edge_post=mlp(e+32,e,e,2)
        self.node_key=nn.Linear(h,3*12)
        self.global_f=nn.Linear(12+27+3,g,bias=False)
        self.graph_gate=nn.Linear(h,g)
        self.nu=nn.Linear(h,g*3)
        self.nr=nn.Linear(h,g*3)
        self.ne=nn.Linear(e,g)
        self.local_f=nn.Linear(3,l,bias=False)
        self.local_gate=nn.Linear(e,l*2)
        self.local_self=nn.Linear(h,l*2)
        self.local_w=nn.ModuleList([nn.Linear(l,l,bias=False) for _ in range(2)])
        self.local_u=nn.Linear(h,l*3);self.local_r=nn.Linear(h,l*3)
        self.local_e=nn.Linear(e,l*2)
        self.silu=nn.SiLU()
    def encode(self,d,k=None):
        k=d['k'] if k is None else k
        mask=d['nmask'];valid=d['emask'];n=mask.shape[1];b=len(mask)
        cnt=valid.sum(1);kbar=k.sum(1)/cnt;ratio=k/kbar[:,None]
        length=d['ell'];ea=k*length;ear=ea/(ea.sum(1)/cnt)[:,None]
        s=(torch.cat([ratio,ear],dim=-1)**2).sum(1)/cnt-1
        ii,jj=(d['connect']+n*torch.arange(b,device=k.device)[:,None,None]).unbind(2)
        deg=d['degree'].clamp_min(1)
        q=torch.cat((ratio,ratio**2,d['dyad']*ratio),dim=2)
        st=scatter_pair(q,q,ii,jj,n)/deg
        a=self.node_net(torch.cat([d['node'],st],dim=-1))
        gs=self.global_net(torch.cat([d['graph'],s],dim=-1))
        A,B=gs.chunk(2,dim=-1)
        a=(a*(1+.5*torch.tanh(A[:,None]))+B[:,None])*mask
        c=self.edge_net(torch.cat([d['edge'],ratio,ear],dim=-1))
        u,v=get_ends(self.ef(a),ii,jj)
        edge=torch.cat([c,.5*(u+v),(u-v).square()],dim=2)
        msg=self.message(edge)*valid
        a=(a+self.node_post(torch.cat([a,scatter_pair(msg,msg,ii,jj,n)/deg],dim=-1)))*mask
        u,v=get_ends(self.ef(a),ii,jj)
        c=(c+self.edge_post(torch.cat([c,.5*(u+v),(u-v).square()],dim=2)))*valid
        return a,c,kbar,ii,jj
    def forward(self,d,F,k=None):
        # F [batch,loads,nodes,3] in N, all channels. Only free components feed the network.
        a,c,kbar,i,j=self.encode(d,k)
        b,t,n,_=F.shape;g=self.g;l=self.l;m=c.shape[1]
        mask=d['nmask'];valid=d['emask'];fix=d['fix']
        ff=(mask-fix)[:,None]*F
        K=self.node_key(a).view(b,3*n,12)
        z=ff.reshape(b,t,-1)@K
        windows=(ff.transpose(1,2).reshape(b,n,-1).transpose(1,2)@d['region']).view(b,t,-1)
        mean=(a*mask).sum(1)/mask.sum(1)
        load=self.global_f(torch.cat([z,windows,ff.sum(2)],dim=-1))
        load=load*(1+.5*torch.tanh(self.graph_gate(mean)))[:,None]
        def readout(query):
            return (load@query.reshape(b,-1,g).transpose(1,2))*.28
        Gu=readout(self.nu(a)).view(b,t,n,3)
        Gr=readout(self.nr(a)).view(b,t,n,3)
        Gn=readout(self.ne(c))
        # Two local hops with separate self and neighbor weights. All gates depend only on geometry and stiffness.
        ew=self.local_gate(c)*valid;sw=self.local_self(a)*mask
        H=self.local_f(ff).transpose(1,2);deg=d['degree'].clamp_min(1)
        for idx,w in enumerate(self.local_w):
            u,v=get_ends(H.reshape(b,n,t*l),i,j)
            gate=ew[:,:,idx*l:(idx+1)*l,None].transpose(-2,-1)
            u=(u.view(b,m,t,l)*gate).reshape(b,m,-1);v=(v.view(b,m,t,l)*gate).reshape(b,m,-1)
            A=scatter_pair(v,u,i,j,n).view(b,n,t,l)/deg[:,:,None].sqrt()
            H=H+w(A+H*sw[:,:,None,idx*l:(idx+1)*l])
        def localout(W):
            return (H@W(a).view(b,n,3,l).transpose(2,3)).transpose(1,2)
        u,v=get_ends(H.reshape(b,n,t*l),i,j)
        u,v=u.view(b,m,t,l),v.view(b,m,t,l)
        # Symmetric scalar edge output, including the end difference times a directional cosine.
        r,s=self.local_e(c).chunk(2,dim=-1)
        Ln=((u+v)*r[:,:,None]+(u-v)*s[:,:,None]*d['dir'][:,:,None,0:1]).sum(-1).transpose(1,2)
        fac=d['fac'];uout=Gu*fac[:,None,None,:1]+localout(self.local_u)*3.
        rout=Gr*fac[:,None,None,2:]+localout(self.local_r)
        nout=Gn*fac[:,1:2,None]+Ln
        return (uout*(mask-fix)[:,None]/kbar[:,None,None],nout*valid.transpose(1,2),(rout-F)*fix[:,None])
def getmodel(netpath,device='cpu',dtype=torch.float64):
    p=torch.load(netpath,map_location='cpu',weights_only=True)
    net=LinearGraph(p['dims']);net.load_state_dict(p['state'])
    return net.eval().to(device=device,dtype=dtype)
def predict(net,x,F=None):
    F=x['F'] if F is None else F
    p=next(net.parameters());d=tensorize(prepare(x),p.device,p.dtype)
    with torch.no_grad():
        U,N,R=net(d,to_t(F.reshape(1,len(F),-1,3),p.device,p.dtype))
        u,n,r=[v.detach().cpu().numpy()[0].astype(np.float64).reshape(len(F),-1) for v in (U,N,R)]
    return [u[:,x['free']],n,r[:,x['fixed']]]
