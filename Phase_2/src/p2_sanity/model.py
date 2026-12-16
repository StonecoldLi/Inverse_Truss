"""Four residual edge-conditioned layers. No fitting statistics and no external identity features."""
import os
import random
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

WIDTH=64


def deterministic(seed):
    os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True,warn_only=False)


def embedding(r):
    # Global XYZ is physical (wind and gravity). Centering removes rigid translations.
    angles=r[:,:,None]*r.new_tensor([2*math.pi,4*math.pi,6*math.pi])
    return torch.cat([r,angles.sin().flatten(1),angles.cos().flatten(1)],dim=1)


def prepare(x,device="cuda",dtype=torch.float32,*,d=None,area=None,force=None):
    def t(v,kind=dtype):
        return torch.as_tensor(v,device=device,dtype=kind)
    xyz=t(x["xyz_m"])
    edge=t(x["connectivity"],torch.long)
    fixed=t(x["supports"],torch.bool).reshape(-1,3)
    loads=t(x["actual_force_N"] if force is None else force).reshape(-1,3)
    E=t(x["E_Pa"]).reshape(-1)
    A=t(x["area_m2"]).reshape(-1)
    loss=t(x["continuous_damage"] if d is None else d).reshape(-1)
    area_loss=torch.zeros_like(loss) if area is None else t(area).reshape(-1)
    severity=1.-(1.-loss)*(1.-area_loss)
    n,m=len(xyz),len(edge)
    extent=xyz.amax(0)-xyz.amin(0)
    length=extent[:2].amax()
    p=torch.sqrt((loads**2).sum()+1.)
    su=p*length/(E*A).mean()
    pos=(xyz-xyz.mean(0))/length
    supports=pos[fixed.any(dim=1)]
    rel=pos[:,None,:]-supports[None,:,:]
    radial=(rel**2).sum(dim=2)
    free=(~fixed).flatten().nonzero().flatten()
    h=torch.cat([embedding(pos),fixed.to(dtype),loads*math.sqrt(n)/p,rel.mean(1),
                 radial.amin(1,keepdim=True),radial.mean(1,keepdim=True)],dim=1)
    u,v=edge.unbind(dim=1)
    span=xyz[v]-xyz[u]
    L=torch.linalg.vector_norm(span,dim=1)
    vec=span/L[:,None]
    dyad=(vec[:,:,None]*vec[:,None,:]).flatten(1)
    role=t(x["member_role"],torch.long).reshape(-1)
    mat=torch.stack([E/2e11,A*1e3,t(x["nu"]),t(x["density_kg_m3"])/8e3,
                  t(x["outer_diameter_m"])*10,t(x["wall_m"])*100,L/length],dim=1)
    e=torch.cat([embedding((pos[u]+pos[v])*.5),dyad,mat,
                 (role[:,None]==torch.arange(3,device=device)).to(dtype)],dim=1)
    return dict(h=h,e=e,u=u,v=v,free=free,severity=severity,local=severity[:,None],
                su=su[None],sN=p[None],nf=len(free),n=n,m=m)


def batch(items):
    counts=[(g["n"],g["m"],g["nf"]) for g in items]
    device=items[0]["h"].device
    def cat(name):
        return torch.cat([g[name] for g in items])
    def indices(col):
        return torch.cat([torch.full((sizes[col],),k,device=device,dtype=torch.long)
                          for k,sizes in enumerate(counts)])
    start=[0]
    for g in items[:-1]:
        start.append(start[-1]+g["n"])
    result={k:cat(k) for k in ("h","e","su","sN","local","severity")}
    for k in ("u","v","free"):
        result[k]=torch.cat([g[k]+off*(3 if k=="free" else 1) for g,off in zip(items,start)])
    return result|dict(ng=indices(0),eg=indices(1),counts=counts)


def scatter(values,index,size):
    return values.new_zeros((size,values.shape[1])).index_add(0,index,values)


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.end=nn.Linear(WIDTH,WIDTH,bias=False)
        self.edge=nn.Linear(WIDTH,WIDTH)
        self.global_map=nn.Linear(WIDTH,WIDTH,bias=False)
        self.msg=nn.Linear(WIDTH,WIDTH)
        self.update=nn.Linear(2*WIDTH,WIDTH)
        self.enorm=nn.LayerNorm(WIDTH)
        self.hnorm=nn.LayerNorm(WIDTH)

    def forward(self,h,e,u,v,ng,eg,ns,gate):
        pool=self.global_map(scatter(h,ng,len(ns))/ns)
        ends=self.end(h)
        z=F.silu(self.edge(e)+.5*(ends[u]+ends[v])+pool[eg])
        e=self.enorm(e+z)
        # Shared bidirectional message, conditioned on both endpoints and the axial rigidity ratio.
        msg=self.msg(z)*gate
        agg=(scatter(msg,u,len(h))+scatter(msg,v,len(h)))*.25
        step=self.update(torch.cat((h,agg),1))+pool[ng]
        return self.hnorm(h+F.silu(step)),e


def head(size,channels):
    return nn.Sequential(nn.Linear(size,WIDTH),nn.SiLU(),nn.Linear(WIDTH,channels))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.node=nn.Linear(32,WIDTH)
        self.edge=nn.Linear(40,WIDTH)
        self.layers=nn.ModuleList([Layer() for _ in range(4)])
        self.disp=head(WIDTH,6)
        self.axial=head(2*WIDTH,3)

    def forward(self,graph):
        g=batch([graph]) if "counts" not in graph else graph
        u,v,ng,eg=(g[k] for k in ("u","v","ng","eg"))
        h,e=self.node(g["h"]),self.edge(g["e"])
        ns=h.new_tensor([c[0] for c in g["counts"]])[:,None]
        # Smooth shared local and global stiffness-loss conditioning, including d=0.
        gate=1.-.125*g["local"]
        for layer in self.layers:
            h,e=layer(h,e,u,v,ng,eg,ns,gate)
        intensity=scatter(g["local"],eg,len(ns))
        a,b=self.disp(h).chunk(2,dim=1)
        c,f,k=self.axial(torch.cat([e,.5*(h[u]+h[v])],1)).unbind(1)
        U=(a+.05*intensity[ng]*b)*g["su"][ng,None]
        N=(c+.05*intensity[eg,0]*f+g["severity"]*k)*g["sN"][eg]
        return dict(u=U.flatten()[g["free"]],N=N,su=g["su"],sN=g["sN"])


def predict_pairs(net,pairs):
    graphs=[x for pair in pairs for x in pair]
    output=net(batch(graphs))
    us=output["u"].split([g["nf"] for g in graphs])
    ns=output["N"].split([g["m"] for g in graphs])
    results=[dict(u=u,N=n,su=output["su"][i],sN=output["sN"][i]) for i,(u,n) in enumerate(zip(us,ns))]
    return list(zip(results[::2],results[1::2],strict=True))
