"""Single seed, CPU-only T03-A diagnostic. No validation labels or selection."""
from common import D,ids,need,hashfile,path,table,dump,obj,now,ms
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
from observations import FIELDS, fitting, inference, check
WIDTH=64

def configure():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads()!=1:torch.set_num_interop_threads(1)
    torch.manual_seed(11)
    torch.use_deterministic_algorithms(True)

def read_graph(g,training=False):
    with np.load(D/'registry'/(g+'.npz'),allow_pickle=False) as data:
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
        self.msg=nn.Linear(64,64)
        self.output=nn.Sequential(nn.Linear(128,64),nn.SiLU(),nn.Linear(64,64))
        self.norm=nn.LayerNorm(64)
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
        self.node=nn.Linear(7,64)
        self.load=nn.Sequential(nn.Linear(11,32),nn.SiLU(),nn.Linear(32,64))
        self.edge=nn.Linear(16,64)
        self.layers=nn.ModuleList(Layer() for _ in range(3))
        self.end=nn.Linear(128,64)
        self.key=nn.Linear(64,16)
        self.query=nn.Linear(64,16)
        self.value=nn.Linear(64,16)
        self.out=nn.Sequential(nn.Linear(80+3*int(plus),64),nn.SiLU(),nn.LayerNorm(64))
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
        context=torch.cat([g['f'][None].expand(b,-1,-1,-1),torch.log(sig/.01).expand(b,n,2)[...,None],o],-1)
        x=self.node(g['node'])+self.load(context).mean(2)
        e=self.edge(g['edge'])
        for layer in self.layers:x=layer(g,x,e)
        u,v=x[:,g['i']],x[:,g['j']]
        loc=F.silu(self.end(torch.cat([u+v,abs(u-v)],-1))+e)
        sensors=x[:,p]
        weights=torch.bmm(self.query(loc),self.key(sensors).transpose(1,2))*.25-g['dist']
        present=w['valid'].any(-1)[:,None,:]
        prob=torch.softmax(weights.masked_fill(~present,-1.e4),-1)*present
        pooled=torch.bmm(prob,self.value(sensors))
        args=[loc,pooled]
        if self.plus:args.append(physical(g,w))
        return self.out(torch.cat(args,-1))

class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.health=nn.Sequential(nn.Linear(128,32),nn.SiLU(),nn.Linear(32,1))
        self.rod=nn.Linear(64,17)
    def forward(self,x):
        a=self.rod(x)
        h=self.health(torch.cat((x.mean(1),x.amax(1)),-1))[:,0]
        return h,a[:,:,0],a[:,:,1:9],a[:,:,9:].sigmoid()

class Network(nn.Module):
    def __init__(self):
        super().__init__()
        self.basic=Encoder()
        self.enhanced=Encoder(True)
        self.heads=nn.ModuleDict({key:Head() for key in METHODS[:3]})
    def forward(self,g,w,keys=METHODS[:3]):
        need(set(w)=={'delta','valid','sig'},'network input')
        ans={}
        w={k:v.index_select(-1,g['load_order']) for k,v in w.items()}
        if 'B' in keys or 'BX' in keys:
            h=self.basic(g,w)
            for k in ('B','BX'):
                if k in keys:ans[k]=self.heads[k](h)
        if 'Bplus' in keys:ans['Bplus']=self.heads['Bplus'](self.enhanced(g,w))
        return {k:(v[0],*(p[:,g['back']] for p in v[1:])) for k,v in ans.items()}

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


def synthetic():
    r=np.random.default_rng(11)
    n,m,p=991,3800,100
    pos=r.normal(size=(n,3))*2.
    ij=np.array([(i,(i+h)%n) for h in (1,2,3,4) for i in range(n)])[:m]
    x=dict(xyz_m=pos,connectivity=ij,fixed=np.array([0,1,3,4]),
       area_m2=np.full(m,.001),E_Pa=np.full(m,2.e11),density_kg_m3=np.full(m,7850.),
       length_m=np.linalg.norm(pos[ij[:,1]]-pos[ij[:,0]],axis=1),member_role=np.full(m,'web'),
       force=r.normal(size=(2,n,3))*1.e4,pick=np.arange(p),N=r.normal(size=(m,2))*1.e4,
       sigma=np.array([.03,.01]))
    baseline=r.normal(size=(4,p,2))*.02
    y=dict(delta_mm=r.normal(size=(4,p,2))*.02-baseline,valid=np.ones((4,p,2),bool),
           sigma_mm=np.tile(x['sigma'],(4,1)))
    return x,y

def total(out,i,d):
    return torch.stack([loss(key,pred,i,d) for key,pred in out.items()]).mean()

def peak():
    a=psutil.Process().memory_info()
    return int(getattr(a,'peak_wset',a.rss))

def resource(net):
    x,y=synthetic()
    b0=peak()
    g=graph(x)
    w=packet(y,np.arange(4))
    i=torch.tensor([-1,0,1,2])
    d=torch.tensor([0.,.1,.25,.32])
    metrics=[]
    for step in range(3):
        net.zero_grad(set_to_none=True)
        st=time.perf_counter()
        out=net(g,w)
        objective=total(out,i,d)
        forward=ms(st)
        objective.backward()
        elapsed=ms(st)
        need(torch.isfinite(objective).item() and all(
              t.grad is not None and torch.isfinite(t.grad).all().item() for t in net.parameters()),'S5 gradients')
        metrics.append(dict(run=step+1,nodes=991,edges=3800,points=100,loads=2,batch=4,
                forward_loss_ms=forward,forward_backward_ms=elapsed,before_peak=b0,
                process_peak_bytes=peak(),optimizer_steps=0,synthetic=1))
        del objective,out
    net.zero_grad(set_to_none=True)
    return metrics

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

def finite_difference(net,x,y,idx,i,d):
    g=graph(x,torch.float64)
    packet0=packet(y,idx,torch.float64)
    w=packet0['delta'].requires_grad_(True)
    net.double()
    net.zero_grad(set_to_none=True)
    objective=total(net(g,packet0),i,d.double())
    objective.backward()
    out=[]
    for name,p,eps in [('visible_delta',w,1.e-7),('B_locator',net.heads['B'].rod.weight,1.e-5),
                       ('BX_health',net.heads['BX'].health[-1].weight,1.e-5),
                       ('Bplus_encoder',net.enhanced.out[0].weight,1.e-5)]:
        with torch.no_grad():
            direction=p.grad/p.grad.norm()
            analytical=(p.grad*direction).sum().item()
            old=p.clone()
            values=[]
            for sign in (1,-1):
                p.copy_(old+eps*sign*direction)
                values.append(total(net(g,packet0),i,d.double()).item())
            p.copy_(old)
            numerical=(values[0]-values[1])/(2*eps)
        err=abs(analytical-numerical)
        need(analytical>0 and err<1.e-5*(1+abs(analytical)),('gradient',name,analytical,numerical))
        out.append(dict(variable=name,step=eps,analytical=analytical,central=numerical,error=err))
    net.float()
    net.zero_grad(set_to_none=True)
    return out

def examples(t):
    a=np.array([np.flatnonzero(t['i']<0)[0],np.flatnonzero(t['i']>=0)[0]])
    ix=np.r_[t['clean_ix'],t['ix'][a]]
    i=ft(np.r_[t['clean_i'],t['i'][a]],torch.long)
    d=ft(np.r_[t['clean_d'],t['d'][a]],torch.float32)
    return ix,i,d

def precheck():
    configure()
    network=Network().eval()
    rng=np.random.default_rng(11)
    invariants=[]
    cases=[]
    for name in ids(25):
        x,y,t=read_graph(name,True)
        ix,i,d=examples(t)
        diag=direct_entry(x,y,t)
        for row in oracle(len(x['length_m']),diag['rod_column'],diag['rate']):
            cases.append(dict(graph=name,**diag,**row))
        invariants.extend(invariance(network,x,y,ix,name,rng,'before'))
        if name=='00':
            gradients=finite_difference(network,x,y,ix,i,d)
            for v in gradients:v['subset']='clean_and_noisy'
            extra=finite_difference(network,x,y,ix[1:],i[1:],d[1:])
            for v in extra:v['subset']='noisy'
            gradients.extend(extra)
    for rate in (.01,.1,.25,.4,.8):oracle(8,1,rate)
    resource_rows=resource(network)
    table('nn/clean_mapping.csv',cases)
    table('nn/equivariance_before.csv',invariants)
    table('nn/gradient.csv',gradients)
    table('nn/S5.csv',resource_rows)
    report=dict(graphs=25,oracle_tests=len(cases),oracle_additional_rates=[.01,.1,.25,.4,.8],
                max_equivariance=max(r['max_error'] for r in invariants),checks=len(invariants),
                gradients=len(gradients),s5=resource_rows,seed=11,optimizer_steps=0,
                source=hashfile('neural.py'),inputs=hashfile('pins.json'),delta_inputs=hashfile('delta_pins.json'),ok=True)
    dump('nn/precheck.json',report)
    return report


@torch.no_grad()
def inspect_clean(net,graphs,phase):
    rows=[]
    for name,(x,y,t,g) in graphs.items():
        ix=t['clean_ix']
        i=ft(t['clean_i'],torch.long)
        d=ft(t['clean_d'],torch.float32)
        a=net(g,packet(y,ix))
        for key,pred in a.items():
            out=results(key,pred)
            scores=out['logits'][0]
            rows.append(dict(graph=name,phase=phase,method=key,member=str(x['member_ids'][int(i[0])]),
                column=int(i[0]),true_d=float(d[0]),rank=int((scores>scores[i[0]]).sum())+1,
                best=str(x['member_ids'][int(scores.argmax())]),loss=float(loss(key,pred,i,d)),
                probability=float(out['score'][0]),at_true_d=float(out['d'][0,i[0]])))
    return rows

def train():
    import csv
    configure()
    need(not (D/'nn/train_started.json').exists() and not (D/'nn/model.pt').exists(),'already started')
    check=obj('nn/precheck.json')
    need(check['ok'] and check['delta_inputs']==hashfile('delta_pins.json') and check['inputs']==hashfile('pins.json') and check['source']==hashfile('neural.py'),'precheck')
    net=Network()
    rng=np.random.default_rng(11)
    t0=time.perf_counter()
    graphs={}
    for n in ids(25):
        x,y,t=read_graph(n,True)
        graphs[n]=(x,y,t,graph(x))
    setup=ms(t0)
    diagnostics=inspect_clean(net,graphs,'before')
    schedule=[]
    for epoch in range(4):
        for j in rng.permutation(25):
            name=f'{int(j):02}'
            x,y,t,g=graphs[name]
            chosen=np.r_[rng.choice(np.flatnonzero(t['i']<0),1),rng.choice(np.flatnonzero(t['i']>=0),3,replace=False)]
            rng.shuffle(chosen)
            need(t['clean_ix'][0] not in t['ix'][chosen],'diagnostic leak')
            schedule.append((name,chosen))
    optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01,foreach=False)
    info=dict(start=now(),seed=11,updates=100,batch=4,initial_ms=setup,optimizer='AdamW',lr=.001,
        weight_decay=.01,parameters=sum(p.numel() for p in net.parameters()),threads=torch.get_num_threads(),
        source=hashfile('neural.py'),inputs=check['inputs'],delta_inputs=check['delta_inputs'])
    log=[]
    with path('nn/train_started.json').open('x',encoding='utf8') as start:
        json.dump(info,start,indent=2)
    with path('nn/train.csv').open('x',encoding='utf-8-sig',newline='') as f:
        for step,(name,slots) in enumerate(schedule,1):
            x,y,t,g=graphs[name]
            tic=time.perf_counter()
            ix=t['ix'][slots]
            w=packet(y,ix)
            i=ft(t['i'][slots],torch.long)
            d=ft(t['d'][slots],torch.float32)
            prep=ms(tic)
            st=time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            pred=net(g,w)
            losses={k:loss(k,v,i,d) for k,v in pred.items()}
            objective=torch.stack(list(losses.values())).mean()
            need(torch.isfinite(objective).item(),('nonfinite',step))
            objective.backward()
            grad=nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
            optimizer.step()
            runtime=ms(st)
            row=dict(step=step,graph=name,fit_indices='|'.join(map(str,ix)),n_healthy=int((i<0).sum()),
                loss=float(objective.detach()),grad_norm=float(grad),prep_ms=prep,update_ms=runtime,
                **{k:float(v.detach()) for k,v in losses.items()},peak_bytes=peak())
            if step==1:
                writer=csv.DictWriter(f,fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            log.append(row)
            del pred,objective,losses
            if step%25==0:print('step',step,'loss',row['loss'],flush=True)
    net.eval()
    with path('nn/model.pt').open('xb') as f:torch.save(net.state_dict(),f)
    need(all(int(a['step'].item())==100 for a in optimizer.state.values()),'optimizer count')
    diagnostics.extend(inspect_clean(net,graphs,'after'))
    table('nn/clean_predictions.csv',diagnostics)
    equiv=[]
    for name,(x,y,t,g) in graphs.items():
        equiv.extend(invariance(net,x,y,examples(t)[0],name,rng,'after'))
    table('nn/equivariance_after.csv',equiv)
    runtime=[r['update_ms'] for r in log]
    report=dict(**info,finished=now(),trained_steps=len(runtime),optimizer_steps_min=100,optimizer_steps_max=100,
        total_update_ms=sum(runtime),total_batch_prep_ms=sum(r['prep_ms'] for r in log),
        median_step_ms=float(np.median(runtime)),p95_step_ms=float(np.percentile(runtime,95)),
        max_equivariance=max(r['max_error'] for r in equiv),before_mean25=float(np.mean([r['loss'] for r in log[:25]])),
        after_mean25=float(np.mean([r['loss'] for r in log[-25:]])),model=hashfile('nn/model.pt'),peak_bytes=peak())
    dump('nn/trained.json',report)
    return report

@torch.no_grad()
def infer():
    configure()
    meta=obj('nn/trained.json')
    need(meta['trained_steps']==100 and meta['model']==hashfile('nn/model.pt') and meta['inputs']==hashfile('pins.json') and meta['delta_inputs']==hashfile('delta_pins.json'),'weights')
    net=Network().eval()
    with (D/'nn/model.pt').open('rb') as f:net.load_state_dict(torch.load(f,map_location='cpu',weights_only=True))
    ledger=[]
    pins={}
    for name in ids():
        t0=time.perf_counter()
        x,y,_=read_graph(name)
        g=graph(x)
        offline=ms(t0)
        count=len(y['sigma_mm'])
        m=len(x['length_m'])
        acc={}
        for start in range(0,count,8):
            idx=np.arange(start,min(count,start+8))
            t0=time.perf_counter()
            w=packet(y,idx)
            cost=ms(t0)
            for keys in [('B','BX'),('Bplus',),('Mask',),('Shuffle',)]:
                begin=time.perf_counter()
                mode=keys[0]
                inputs=w if mode in METHODS[:3] else alter(w,mode)
                names=keys if mode in METHODS[:3] else ('B',)
                answers=net(g,inputs,names)
                values={}
                for k,key in zip(keys,names):
                    for field,v in results(key,answers[key]).items():
                        values[k+'_'+field]=v.numpy()
                speed=(ms(begin)+cost)/len(idx)
                for k in keys:values[k+'_ms']=np.full(len(idx),speed)
                for k,v in values.items():
                    need(np.isfinite(v).all(),(name,k,start))
                    acc.setdefault(k,[]).append(v.copy())
        merged={k:np.concatenate(v,axis=0) for k,v in acc.items()}
        for k in METHODS:
            durations=merged[k+'_ms']
            need(merged[k+'_d'].shape==(count,m) and np.all((merged[k+'_d']>=0)&(merged[k+'_d']<=.800001)),k)
            ledger.append(dict(g=name,method=k,n=count,m=m,p=len(x['pick']),weak=int(g['weak'].sum()) if k=='Bplus' else '',
                 read_graph_ms_shared=offline,online_total_ms=float(sum(durations)),
                 p50_batch_amortized_ms=float(np.median(durations)),p95_batch_amortized_ms=float(np.percentile(durations,95)),
                 peak_bytes=peak(),batch_limit=8))
        for scale in np.unique(y['sigma_mm'],axis=0):
            mask=np.all(y['sigma_mm']==scale,axis=1)
            for fld in ['score','logits','d','lo','hi']:
                v=merged['Mask_'+fld][mask]
                need(np.max(np.abs(v-v[0]))<1.e-5,(name,'mask leakage',fld))
                # A different final batch width can change the last bit of a GEMM.
                merged['Mask_'+fld][mask]=v[0]
        filename='nn/'+name+'.npz'
        with path(filename).open('xb') as f:np.savez_compressed(f,**merged)
        pins[filename]=hashfile(filename)
        if int(name)%5==4:print('inference finished',name,flush=True)
    table('nn/timing.csv',ledger)
    out=dict(model=meta['model'],rows=sum(r['n'] for r in ledger if r['method']=='B'),
             methods=list(METHODS),files=pins,source=hashfile('neural.py'),inputs=meta['inputs'])
    dump('nn/inference.json',out)
    return dict(graphs=len(pins),rows=out['rows'],peak_bytes=peak(),index=hashfile('nn/inference.json'))

def fitcheck():
    """No network update. Check available inputs, differential FE controls and synthetic weak-load cases."""
    configure()
    rows=[]
    for g in ids(25):
        x,y,t=read_graph(g,True)
        a=packet(y,t['ix'])
        need(set(a)=={'delta','valid','sig'} and len(a['delta'])==80 and a['valid'].all().item(),'fit schema')
        need(torch.equal(a['delta'],ft(y['delta_mm'][:80],torch.float32)),'cast')
        try:packet(dict(y,base=0),[0])
        except ValueError:pass
        else:raise AssertionError('extra input')
        rows.append(dict(g=g,fit=80,extra_rejected=1,**direct_entry(x,y,t)))
    table('revision/fitcheck.csv',rows)
    # Test graph() thresholds including the equality branch, both one-sided cases and ordinary excitation.
    x,y=synthetic()
    x['N'][:]=0.
    x['N'][:5]=[[0,0],[1e-6,-1e-6],[0,2e-6],[2e-6,0],[.1,-.2]]
    h=graph(x,torch.float64);w=packet(y,[0],torch.float64)
    w={k:v.index_select(-1,h['load_order']) for k,v in w.items()}
    out=physical(h,w)[0,h['back']][:5]
    need(torch.isfinite(out).all().item() and out[:,2].tolist()==[1.,1.,0.,0.,0.] and
         (out[:2,:2]==0.).all().item() and (out[2:,:2]>0).all().item(),'weak flag')
    return dict(rows=2000,controls=len(rows),weak_tests=5,weak_outputs=out.tolist(),optimizer_updates=0)
