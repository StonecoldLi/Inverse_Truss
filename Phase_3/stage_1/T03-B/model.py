"""T03-A 1.1 graph/decoder and test routines. Compact independent encoders for T03-B."""
import json, math, time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import psutil
from scipy.sparse import csr_matrix,diags
from scipy.sparse.linalg import splu

METHODS=('B','BX','Bplus','Mask','Shuffle')
RG='xyz_m connectivity fixed area_m2 E_Pa length_m density_kg_m3 member_role force pick sigma N'.split()
def read_graph(g,training=False):
    with np.load(A/'registry'/(g+'.npz'),allow_pickle=False) as data:
        keys=RG+(['member_ids'] if training else [])
        x={k:data[k] for k in keys}
    if training:
        y,truth=fitting(g,x)
        return x,y,truth
    return x,inference(g,x),None

def ft(v,dtype):return torch.as_tensor(np.ascontiguousarray(v),dtype=dtype)

def graph(x,dtype=torch.float32):
    # Physical-coordinate order fixes FP accumulation, including after a node/edge permutation.
    pos=x['xyz_m']
    perm=np.lexsort(pos.T[::-1])
    inv=np.argsort(perm)
    ij=np.sort(inv[x['connectivity']],axis=1)
    eperm=np.lexsort((ij[:,1],ij[:,0]))
    i,j=ij[eperm].T
    need(len(np.unique(pos,axis=0))==len(pos) and len(np.unique(ij,axis=0))==len(ij),'nonunique geometry')
    pick=inv[x['pick']]
    a=pos[perm]
    q=(a-(a.max(0)+a.min(0))*.5)/max(np.ptp(a,axis=0).max(),1.e-8)
    mid=.5*(q[i]+q[j])
    v=(a[j]-a[i])/x['length_m'][eperm,None]
    r,c=np.triu_indices(3)
    dyad=v[:,r]*v[:,c]
    roles=x['member_role'][eperm,None]==np.array(['lower_chord','upper_chord','web'])
    need(roles.sum()==len(i),'rod roles')
    edge=np.column_stack([mid,dyad,roles]+[np.log(x[k][eperm]/z) for k,z in (
        ('area_m2',1.e-3),('E_Pa',2.e11),('density_kg_m3',7850.),('length_m',3.))])
    fixed=np.zeros_like(pos)
    fixed.flat[x['fixed']]=1
    sens=np.zeros(len(pos))
    sens[pick]=1
    dist=((mid[:,None]-q[pick][None])**2).sum(2)
    degree=np.bincount(ij.ravel(),minlength=len(q)).clip(min=1)
    load_perm=np.array(sorted(range(2),key=lambda j:tuple(x['force'][j,perm,:].ravel())))
    axial=x['N'][eperm][:,load_perm]
    lim=1.e-6*np.maximum(1.,np.sqrt((axial**2).mean(axis=0)))
    weak=(abs(axial)<=lim).all(1)
    return dict(node=ft(np.column_stack([q,fixed[perm],sens]),dtype),edge=ft(edge,dtype),
                f=ft(np.arcsinh(x['force'][load_perm][:,perm,:].transpose(1,0,2)/1.e4),dtype),
                load_order=ft(load_perm,torch.long),
                i=ft(i,torch.long),j=ft(j,torch.long),pick=ft(pick,torch.long),
                back=ft(np.argsort(eperm),torch.long),deg=ft(degree[:,None],dtype),
                axial=ft(axial,dtype),weak=ft(weak,torch.bool),dist=ft(dist,dtype))

def packet(y,idx,dtype=torch.float32):
    need(set(y)==FIELDS,'absolute or unknown feature')
    return dict(delta=ft(y['delta_mm'][idx],dtype),valid=ft(y['valid'][idx],torch.bool),
                sig=ft(y['sigma_mm'][idx],dtype))

def alter(q,mode):
    need(set(q)=={'delta','valid','sig'} and mode in ('Mask','Shuffle'),'control inputs')
    if mode=='Mask':
        return {k:(v if k=='sig' else torch.zeros_like(v)) for k,v in q.items()}
    return {k:(v if k=='sig' else v.roll(1,1)) for k,v in q.items()}

def physical(g,w):
    # Common per-reading sigma; independent reference and current.
    N=g['axial']
    sig=w['sig']
    delta=w['delta']
    both=w['valid'].all(-1)[:,None]
    den=math.sqrt(2.)*torch.linalg.vector_norm(sig[:,None,:]*N.flip(-1)[None],dim=-1)
    num=N[None,:,1,None]*delta[:,None,:,0]-N[None,:,0,None]*delta[:,None,:,1]
    normalized=(num/den.clamp(min=1.e-20)[:,:,None]).masked_fill(~both,0.)
    weak=g['weak'][None].expand(len(delta),-1)
    normalized=normalized.masked_fill(weak[:,:,None],0.)
    # Smooth the origin of both norms in dimensionless units. Exact clean
    # collinearity otherwise gives a cusp in the direction of the observation.
    norm2=(normalized**2).sum(-1)/both.sum(-1).clamp(min=1)
    peak2=normalized.square().amax(-1)
    smooth=lambda v:(v+1.e-6).sqrt()-.001
    return torch.stack((torch.asinh(smooth(norm2)),torch.asinh(smooth(peak2)),weak.to(norm2.dtype)),dim=-1)

class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.msg=nn.Linear(24,24)
        self.output=nn.Sequential(nn.Linear(48,24),nn.SiLU(),nn.Linear(24,24))
        self.norm=nn.LayerNorm(24)
    def forward(self,g,x,e):
        u=F.silu(self.msg(x[:,g['i']]+x[:,g['j']])+e)
        incoming=torch.zeros_like(x)
        incoming.index_add_(1,g['i'],u)
        incoming.index_add_(1,g['j'],u)
        return self.norm(x+self.output(torch.cat((x,incoming/g['deg']),-1)))

class Encoder(nn.Module):
    def __init__(self,plus=False):
        super().__init__()
        self.plus=plus
        self.node=nn.Linear(7,24)
        self.load=nn.Sequential(nn.Linear(11,32),nn.SiLU(),nn.Linear(32,24))
        self.edge=nn.Linear(16,24)
        self.layers=nn.ModuleList(Layer() for _ in range(3))
        self.end=nn.Linear(48,24)
        self.key=nn.Linear(24,8)
        self.query=nn.Linear(24,8)
        self.value=nn.Linear(24,8)
        self.out=nn.Sequential(nn.Linear(32+3*int(plus),24),nn.SiLU(),nn.LayerNorm(24))
    def forward(self,g,w):
        b=len(w['delta'])
        p=g['pick']
        n=len(g['node'])
        sig=w['sig'][:,None,:]
        y=torch.asinh(w['delta']/(math.sqrt(2.)*sig))
        flag=w['valid'].to(y.dtype)
        zz=torch.zeros_like(y)
        # Initial-A parity: never expose an absolute baseline feature to either encoder.
        s=torch.stack([zz,y,(y.square()+1.e-6).sqrt()-.001,flag,zz,zz,flag],-1)
        o=y.new_zeros((b,n,2,7))
        o[:,p]=s
        context=torch.cat([g['f'][None].expand(b,-1,-1,-1),(torch.log(sig/.01) if self.variant!="NoSigma" else torch.zeros_like(sig)).expand(b,n,2)[...,None],o],-1)
        x=self.node(g['node'])+self.load(context).mean(2)
        e=self.edge(g['edge'])
        for layer in self.layers:x=layer(g,x,e)
        u,v=x[:,g['i']],x[:,g['j']]
        loc=F.silu(self.end(torch.cat([u+v,abs(u-v)],-1))+e)
        sensors=x[:,p]
        weights=torch.bmm(self.query(loc),self.key(sensors).transpose(1,2))*(8**-.5)-g['dist']
        present=w['valid'].any(-1)[:,None,:]
        prob=torch.softmax(weights.masked_fill(~present,-1.e4),-1)*present
        pooled=torch.bmm(prob,self.value(sensors))
        args=[loc,pooled if self.variant!="Local" else torch.zeros_like(pooled)]
        if self.plus:args.append(physical(g,w))
        return self.out(torch.cat(args,-1))

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.health=nn.Sequential(nn.Linear(48,32),nn.SiLU(),nn.Linear(32,1))
        self.rod=nn.Linear(24,17)
    def forward(self,x):
        a=self.rod(x)
        h=self.health(torch.cat((x.mean(1),x.amax(1) if self.variant!="MeanPool" else x.mean(1)),-1))[:,0]
        return h,a[:,:,0],a[:,:,1:9],a[:,:,9:].sigmoid()

def exclusive(h,loc):
    # Uniform within the damage alternative at zero logits, independent of rod count.
    return torch.cat((h[:,None],loc-math.log(loc.shape[1])),dim=1)

def loss(branch,pred,i,d):
    h,loc,bins,sub=pred
    pos=i>=0
    b=len(i)
    if branch=='BX':
        detect=F.cross_entropy(exclusive(h,loc),i+1)
    else:
        detect=F.binary_cross_entropy_with_logits(h,pos.to(h.dtype))
        detect=detect+F.cross_entropy(loc,i,ignore_index=-1,reduction='sum')/b
    rows=torch.where(pos)[0]
    active=i[pos]
    val=d[pos]*10
    bucket=val.floor().long().clamp(0,7)
    extent=F.cross_entropy(bins[rows,active],bucket,reduction='sum')/b
    offset=F.smooth_l1_loss(sub[rows,active,bucket],val-bucket,reduction='sum')/b
    return detect+extent+offset

def results(branch,pred):
    h,loc,bins,sub=pred
    score=torch.sigmoid(h) if branch!='BX' else 1-torch.softmax(exclusive(h,loc),1)[:,0]
    prob=bins.softmax(-1)
    d=(prob*(torch.arange(8,dtype=loc.dtype)+sub)).sum(-1)*.1
    cdf=prob.cumsum(-1)
    return dict(score=score,logits=loc,d=d,lo=(cdf<.025).sum(-1)*.1,hi=((cdf<.975).sum(-1)+1)*.1)


def transform(x,y,kind,rng):
    u=x.copy()
    z=y.copy()
    m=len(x['connectivity'])
    e=np.arange(m)
    if kind=='order':
        perm=rng.permutation(len(x['xyz_m']))
        rev=np.argsort(perm)
        u['xyz_m']=x['xyz_m'][perm]
        u['force']=x['force'][:,perm]
        u['fixed']=3*rev[x['fixed']//3]+x['fixed']%3
        u['pick']=rev[x['pick']]
        e=rng.permutation(m)
        u['connectivity']=rev[x['connectivity'][e]]
        for k in ('area_m2','E_Pa','length_m','density_kg_m3','member_role','N'):
            u[k]=x[k][e]
        if 'member_ids' in x:u['member_ids']=np.arange(10000,10000+m)
        need(np.array_equal(x['xyz_m'][x['pick']],u['xyz_m'][u['pick']]),'sensor order')
    if kind=='ends':u['connectivity']=x['connectivity'][:,::-1]
    if kind=='loads':
        u['force']=x['force'][::-1]
        u['sigma']=x['sigma'][::-1]
        u['N']=x['N'][:,::-1]
        z={k:w[...,::-1] for k,w in y.items()}
    return u,z,torch.tensor(np.argsort(e),dtype=torch.long)

@torch.no_grad()
def invariance(net,x,y,idx,gid,rng,phase):
    a=net(graph(x),packet(y,idx))
    rows=[]
    for kind in ('order','ends','loads'):
        u,z,back=transform(x,y,kind,rng)
        v=net(graph(u),packet(z,idx))
        for key in a:
            diffs=[float((p-(q[:,back] if j else q)).abs().max()) for j,(p,q) in enumerate(zip(a[key],v[key]))]
            need(max(diffs)<1.e-5,(gid,key,kind,diffs))
            rows.append(dict(graph=gid,phase=phase,transform=kind,method=key,rows=len(idx),members=len(back),
                    health_logit=diffs[0],location_logit=diffs[1],bins=diffs[2],within_bin=diffs[3],
                    max_error=max(diffs)))
    return rows

def direct_entry(x,y,t):
    # Physical label -> edge endpoints -> independent direct static solution in SI.
    i=int(t['clean_i'][0])
    d=float(t['clean_d'][0])
    row=int(t['clean_ix'][0])
    need(((t['i']==i)&(np.abs(t['d']-d)<1e-12)).any(),'clean sample outside fit')
    m=len(x['length_m'])
    n=len(x['xyz_m'])
    xyz=x['xyz_m']
    ends=x['connectivity']
    dv=xyz[ends[:,1]]-xyz[ends[:,0]]
    L=np.linalg.norm(dv,axis=1)
    e=dv/L[:,None]
    cols=(3*ends[:,:,None]+np.arange(3)).reshape(m,6)
    free=np.setdiff1d(np.arange(n*3),x['fixed'])
    B=csr_matrix((np.c_[-e,e].ravel(),cols.ravel(),np.arange(0,m*6+1,6)),shape=(m,n*3))[:,free]
    k=x['area_m2']*x['E_Pa']/L
    U=np.zeros((3*n,2))
    solutions=[]
    for damaged in (False,True):
        if damaged:k[i]*=1.-d
        K=B.T@diags(k)@B
        U[free]=splu(K.tocsc()).solve(x['force'].reshape(2,-1).T[free])
        solutions.append(U[3*x['pick']+2]*1000)
        if not damaged:
            axial=k[:,None]*(B@U[free])
            mismatch=float(np.linalg.norm(axial-x['N'])/max(1.,np.linalg.norm(axial)))
    err=float(np.max(abs(solutions[1]-solutions[0]-y['delta_mm'][row])))
    need(err<1.e-7 and mismatch<1.e-7,(err,mismatch))
    return dict(clean_index=row,rod_column=i,member=str(x['member_ids'][i]),rate=d,
                delta_err_mm=err,nominal_force_relative=mismatch)

def oracle(m,i,d):
    j=int(i)
    v=float(d)*10
    bucket=min(7,int(v))
    location=torch.full((1,m),-30.)
    bins=torch.full((1,m,8),-30.)
    offsets=torch.zeros_like(bins)
    location[0,j]=30.
    bins[0,j,bucket]=30.
    offsets[0,j,bucket]=v-bucket
    diagnostics=[]
    for key in METHODS[:3]:
        h=torch.tensor([-30. if key=='BX' else 30.])
        pred=h,location,bins,offsets
        truth=torch.tensor([j])
        rate=torch.tensor([float(d)])
        vals=[float(loss(key,pred,s,t)) for s,t in ((truth,rate),((truth+1)%m,rate),(truth,(rate+.2)%0.8))]
        r=results(key,pred)
        need(vals[0]<1.e-6 and min(vals[1:])>1. and int(r['logits'].argmax(1))==j and
              abs(float(r['d'][0,j])-d)<1.e-6 and float(r['score'][0])>.999,'oracle')
        diagnostics.append(dict(method=key,exact_loss=vals[0],wrong_rod_loss=vals[1],wrong_rate_loss=vals[2],
                                decoded_rate=float(r['d'][0,j])))
    return diagnostics

def examples(t):
    a=np.array([np.flatnonzero(t['i']<0)[0],np.flatnonzero(t['i']>=0)[0]])
    ix=np.r_[t['clean_ix'],t['ix'][a]]
    i=ft(np.r_[t['clean_i'],t['i'][a]],torch.long)
    d=ft(np.r_[t['clean_d'],t['d'][a]],torch.float32)
    return ix,i,d


class Single(nn.Module):
    def __init__(self,name):
        super().__init__()
        self.name=name
        self.encoder=Encoder(name=='Bplus')
        self.head=Head()
        self.head.variant=self.encoder.variant=name
    def forward(self,g,w):
        need(set(w)=={'delta','valid','sig'},'forbidden input')
        v={k:a.index_select(-1,g['load_order']) for k,a in w.items()}
        h,*rest=self.head(self.encoder(g,v))
        return {self.name:(h,*(p[:,g['back']] for p in rest))}
