"""Geometry-conditioned message passing with biased-free load path and separate SI heads."""
from common import *
import torch
from torch import nn
import torch.nn.functional as fn
from Phase_2.src.p2_sanity.model import deterministic, prepare, scatter

W=CFG["width"]
DVC="cuda"

def features(g,device=DVC,dtype=torch.float32):
    # Reuse the pilot's coordinate, role and support encodings, removing its 3 load columns.
    x={k:v for k,v in g.items() if isinstance(v,np.ndarray)}
    a=prepare(dict(x,actual_force_N=g['F'][0],continuous_damage=np.zeros(g['bars'])),
              "cpu",torch.float64)
    h=np.delete(a['h'].numpy(),[24,25,26],axis=1)
    e=a['e'].numpy()
    xyz=g['xyz_m']
    i,j=g['connectivity'].T
    n=len(xyz)
    L=g['span']
    length=np.linalg.norm(xyz[i]-xyz[j],axis=1)
    EA=g["E_Pa"]*g["area_m2"]
    fixed=g["supports"]
    top=np.zeros(n)
    top[np.unique(g['connectivity'][g['member_role']==0])]=1
    pos=(xyz-xyz.mean(0))/L
    span=np.ptp(xyz,axis=0)
    geom=np.r_[span[:2]/L,span[2]/L*4,L/50,
               (xyz[top==1,2].mean()-xyz[top==0,2].mean())/L*10,
               np.ptp(xyz[top==1,2])/L*4, fixed.sum(0)/np.sqrt(n)]
    h=np.column_stack([h,top,np.broadcast_to(geom,(n,len(geom)))])
    e=np.column_stack([e,np.broadcast_to(geom,(len(i),len(geom)))])
    # Mid-plane ties go to the lower cell independently of floating-point reduction order.
    upper=xyz[:,:2] > (xyz[:,:2].min(0)+xyz[:,:2].max(0))*.5+1.e-12*L
    cell=upper[:,0].astype(int)+2*upper[:,1].astype(int)
    P=3000*np.sqrt(n)
    fixed=fixed.ravel()
    m=len(i)
    v=dict(h=h,e=e,ends=np.stack([i,j],1),rigid=EA/length/2e8,cell=cell,
           cell_n=np.bincount(cell,minlength=4).clip(1)[:,None].astype(float),
           free=np.flatnonzero(~fixed),support=np.flatnonzero(fixed),
           s=np.array([[P*L/EA.mean(),P,P]]),ng=np.zeros(n,dtype=int),eg=np.zeros(m,dtype=int))
    return {k:torch.as_tensor(z,device=device,dtype=torch.long if z.dtype.kind in "iu" else dtype)
            for k,z in v.items()}

def pack(items):
    off=0
    parts=[]
    for index,(x,force,damage) in enumerate(items):
        parts.append(dict(x,ends=x["ends"]+off,cell=x["cell"]+4*index,
                     free=x["free"]+3*off,support=x["support"]+3*off,ng=x["ng"]+index,
                     eg=x["eg"]+index,force=force,damage=damage))
        off+=len(x['h'])
    return {k:torch.cat([p[k] for p in parts]) for k in parts[0]}

def single(x,force,damage):
    return dict(x,force=force,damage=damage)

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.to_edge=nn.Linear(W,W,bias=False)
        self.update=nn.Linear(2*W,W,bias=False)
        self.n_gate=nn.Linear(W,W)
        self.e_gate=nn.Linear(W,W)

    def forward(self,z,h,e,i,j,gate,g,coarse):
        y=self.to_edge(z)
        msg=(y[i]+y[j])*.5*(1+torch.tanh(self.e_gate(e)))*gate
        incoming=(scatter(msg,i,len(h))+scatter(msg,j,len(h)))/8.
        if coarse:
            cell=scatter(z,g['cell'],len(g['cell_n']))/g['cell_n']
            # Simultaneous exchange on a four-cell complete graph, no additional parameters.
            other=(cell.reshape(-1,4,W).sum(1,keepdim=True)-cell.reshape(-1,4,W))/3
            incoming=incoming+.5*(cell+other.reshape(-1,W))[g['cell']]
        dz=self.update(torch.cat([z,incoming],1))
        return z+dz*(1+torch.tanh(self.n_gate(h)))

class Operator(nn.Module):
    def __init__(self,linear=False,coarse=False,bypass=False,stiffness=False):
        super().__init__()
        self.flags=dict(linear=linear,coarse=coarse,bypass=bypass,stiffness=stiffness)
        self.node=nn.Sequential(nn.Linear(39,W),nn.SiLU(),nn.Linear(W,W),nn.LayerNorm(W))
        self.edge=nn.Sequential(nn.Linear(50,W),nn.SiLU(),nn.Linear(W,W),nn.LayerNorm(W))
        self.load=nn.Linear(3,W,bias=False)
        self.blocks=nn.ModuleList([Block() for _ in range(CFG["layers"])])
        self.local=nn.Linear(W,W,bias=False)
        self.disp=nn.Linear(W,6,bias=False)
        self.force_head=nn.Linear(W,3,bias=False)
        self.reaction=nn.Linear(W,6,bias=False)

    def forward(self,g):
        d=g["damage"][:,None]
        i,j=g["ends"].unbind(1)
        h=self.node(g["h"])
        stiff=g['rigid'][:,None]*(1-d)*float(self.flags['stiffness'])
        e=self.edge(torch.cat([g["e"],stiff],1))
        z=self.load(g["force"]/3000.)
        if not self.flags["linear"]:
            z=2*fn.silu(z)
        z=z*(1+torch.tanh(h))
        gate=1.-.125*d
        for layer in self.blocks:
            z=layer(z,h,e,i,j,gate,g,self.flags['coarse'])
        intensity=scatter(d,g['eg'],len(g['s']))*float(self.flags['bypass'])
        z=z*(1+torch.tanh(h))
        b=.05*intensity[g['ng']]
        u,ub=self.disp(z).chunk(2,1)
        r,rb=self.reaction(z).chunk(2,1)
        endpoints=self.local(z)
        f=.5*(endpoints[i]+endpoints[j])
        a,ab,local=self.force_head(f*(1+torch.tanh(e))).unbind(1)
        s=g['s']
        return (((u+b*ub)*s[g['ng'],0:1]).flatten()[g['free']],
                (a+.05*intensity[g["eg"],0]*ab+g['damage']*local)*s[g['eg'],1],
                ((r+b*rb)*s[g['ng'],2:3]).flatten()[g['support']])

def make(flags,device=DVC):
    deterministic(CFG['seed'])
    net=Operator(**flags).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=CFG['lr'],weight_decay=CFG['weight_decay'])
    return net,opt

def tensors(data,device=DVC):
    out={}
    for t,g in data.items():
        x=features(g,device)
        d=torch.zeros((4,g['bars']),device=device)
        for k,j in enumerate(g["members"],1): d[k,j]=.25
        z={k:torch.tensor(g[k],dtype=torch.float32,device=device) for k in ("F",*Q) if k in g}
        out[t]=dict(x=x,d=d,**z)
    return out

def batch(data,keys,paired=False,targets=True):
    examples=[]
    for t,k in keys:
        examples.extend([(t,32,0),(t,32,k)] if paired else [(t,k,0)])
    inp=pack([(data[t]['x'],data[t]['F'][k],data[t]['d'][d]) for t,k,d in examples])
    if not targets: return inp
    labels=[]
    for i,q in enumerate(Q):
        vals=[data[t][q][k+d] for t,k,d in examples]
        idx=torch.cat([v.new_full((len(v),),j,dtype=torch.long) for j,v in enumerate(vals)])
        n=vals[0].new_tensor([len(v) for v in vals])
        y=torch.cat(vals)
        den=scatter(y.square()[:,None],idx,len(n)).flatten().clamp_min(CFG['floors'][i]**2)
        labels.append((y,n,idx,den))
    return inp,labels

def errors(out,labels,inp,loss):
    # Return per-case per-channel, equal weight regardless of graph size.
    result=[]
    if loss!='relative':
        power=(1+scatter(inp['force'].square().sum(1,keepdim=True),inp["ng"],len(inp["s"]))).flatten()
        scale2=torch.stack((power*(inp["s"][:,0]/inp["s"][:,1]).square(),power,power),1)
    for j,(pred,(y,n,idx,den)) in enumerate(zip(out,labels)):
        err=pred-y
        sq=scatter(err.square()[:,None],idx,len(n)).flatten()
        if loss=='relative':
            r=sq/den
        else:
            r=sq/n/scale2[:,j]
            if loss=='pair':
                # Same dimensions H/M. Use separate gathers assembled outside the learner.
                a,b=inp['delta_idx'][j]
                delta=(pred[b]-pred[a])-(y[b]-y[a])
                dsq=scatter(delta.square()[:,None],idx[a]//2,len(n)//2).flatten()
                r=r.view(-1,2).mean(1)+dsq/n[::2]/scale2[::2,j]*1.e4
        result.append(r)
    return torch.stack(result,1)

def train_batch(data,keys,paired):
    g,y=batch(data,keys,paired)
    if paired:
        ids=[]
        for q in Q:
            p=0
            a,b=[],[]
            for t,k in keys:
                size=data[t][q].shape[1]
                a.append(np.arange(p,p+size))
                b.append(np.arange(p+size,p+2*size))
                p+=2*size
            ids.append(tuple(torch.as_tensor(np.concatenate(u),device=g["h"].device) for u in (a,b)))
        g["delta_idx"]=ids
    return g,y

def train_step(net,opt,g,y,loss):
    opt.zero_grad(set_to_none=True)
    value=errors(net(g),y,g,loss).mean()
    value.backward()
    opt.step()
    return value.detach()
