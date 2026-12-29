"""Training only accesses the 130 raw training views and the three archived sample orders.
No early stopping or large-scale diagnostic use. Run preflight.py first.
"""
import sys,time,os,csv,json,platform
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from graphnet import *
def loadbank(lib,tags=None,device='cuda',dtype=torch.float32,repeats=1):
    tags=lib.tags if tags is None else tags
    ns=[];ms=[]
    for t in tags:
        x=lib.inputs(t,[lib.keys(t)[0]]);ns.append(len(x['xyz_m']));ms.append(len(x['length_m']))
    n,m=max(ns),max(ms)
    graphs=None; targets=None
    for j,t in enumerate(tags):
        x=lib.inputs(t); y=lib.targets(t);F=x['F'];L=len(F);f=x['free'];c=x['fixed']
        d=prepare(x,n,m)
        targets0={'F':np.zeros((L,3*n)),'u':np.zeros((L,3*n)),'N':np.zeros((L,m)),'R':np.zeros((L,3*n))}
        targets0['F'][:,:F.shape[1]]=F
        targets0['u'][:,f]=y['u'];targets0['N'][:,:ms[j]]=y['N'];targets0['R'][:,c]=y['R']
        targets0['d']=np.stack([1/np.maximum((y[q]**2).sum(1),fl**2) for q,fl in zip('uNR',FLOOR)],axis=1)
        if j==0:
            graphs={k:torch.empty((len(tags),*v.shape),device=device,dtype=torch.long if v.dtype.kind in 'iu' else dtype) for k,v in d.items()}
            targets={k:torch.empty((len(tags)*L,*v.shape[1:]),device=device,dtype=dtype) for k,v in targets0.items()}
        for k,v in d.items():graphs[k][j].copy_(torch.as_tensor(v))
        for k,v in targets0.items():targets[k][j*L:(j+1)*L].copy_(torch.as_tensor(v))
    return graphs,targets,L
def train_loss(bank,net,indices):
    g,t,slots=bank;pr=indices//slots
    d={k:v.index_select(0,pr) for k,v in g.items()}
    y={k:v.index_select(0,indices) for k,v in t.items()}
    P=net(d,y['F'].reshape(len(indices),1,-1,3))
    e=torch.stack([((p.reshape(len(indices),-1)-y[q])**2).sum(1) for q,p in zip('uNR',P)],dim=1)*y['d']
    return e.mean(),e.detach().sqrt().mean(0)
def step(bank,net,opt,indices,clip=2.):
    opt.zero_grad(set_to_none=True)
    loss,s=train_loss(bank,net,indices)
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(net.parameters(),clip,foreach=True)
    opt.step()
    return torch.cat([loss.detach()[None],s,grad.detach()[None]])
def initnet(bank,seed):
    torch.manual_seed(seed)
    a=bank[0]['node']
    net=LinearGraph(sizes(bank[0])).to(device=a.device,dtype=a.dtype)
    opt=torch.optim.Adam(net.parameters(),lr=.001,foreach=False,fused=True)
    return net,opt
def get_order(seed):
    path=S/f'03/orders/{seed}.npz';case=load(path)
    a=case['Hplus_index'];assert a.shape==(20000,16) and np.array_equal(a,50*case['parent']+case['slot'])
    assert np.array_equal(np.unique(a),np.arange(6500))
    h=sha(path)
    assert h==jread(S/f'03/runs/B11_{seed}.json')['order_sha']
    return a,h
def sync():torch.cuda.synchronize()
def system_info():
    import scipy
    return dict(python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,
        scipy=scipy.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(),
        vram_MiB=torch.cuda.get_device_properties(0).total_memory/2**20,deterministic=torch.are_deterministic_algorithms_enabled(),
        tf32=False,cublas=os.environ['CUBLAS_WORKSPACE_CONFIG'])
def run(seed,bank,run_dir=NET,stop=20000,resume=False):
    a,h=get_order(seed);order=to_t(a,'cuda')
    net,opt=initnet(bank,seed);start=0
    run_dir.mkdir(parents=True,exist_ok=True)
    final=run_dir/f'net_{seed}.pt'
    if final.exists():raise RuntimeError('refusing to overwrite fixed weight')
    chk=run_dir/f'intermediate_{seed}.pt';trajectory=[];elapsed=0
    if resume and chk.is_file():
        p=torch.load(chk,map_location='cpu',weights_only=True)
        assert p['sha']==h and p['net_sha']==sha(ROOT/'graphnet.py')
        net.load_state_dict(p['state']);opt.load_state_dict(p['opt']);start=p['step'];trajectory=p['trajectory'];elapsed=p['seconds']
    sync();torch.cuda.reset_peak_memory_stats();tm=time.perf_counter();recent=[]
    for j in range(start,stop):
        stats=step(bank,net,opt,order[j]);recent.append(stats)
        if (j+1)%100==0:
            f=torch.stack(recent).cpu().numpy().astype(float);recent=[]
            if not np.all(np.isfinite(f)):
                dump(run_dir/f'abort_{seed}.json',dict(step=j+1,reason='loss or gradient nonfinite'))
                raise ValueError('loss or gradient nonfinite')
            dur=elapsed+time.perf_counter()-tm
            row=dict(seed=seed,step=j+1,seconds=dur,peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                **dict(zip(['loss','u','N','R','grad'],map(float,f.mean(0)))),max_grad=float(f[:,-1].max()))
            trajectory.append(row)
            if (j+1)%500==0 or j==99:
                print('seed',seed,j+1,'s',round(dur,2),'100 step means',np.round(f.mean(0),5),'peakMB',round(row['peak_MiB']),flush=True)
                table(run_dir/f'train_{seed}.csv',trajectory)
            if (j+1)%2000==0:
                p=dict(state=net.state_dict(),opt=opt.state_dict(),step=j+1,trajectory=trajectory,seconds=dur,sha=h,net_sha=sha(ROOT/'graphnet.py'))
                torch.save(p,chk.with_suffix('.part'));chk.with_suffix('.part').replace(chk)
    sync();dur=elapsed+time.perf_counter()-tm
    torch.save(dict(state=net.state_dict(),dims=net.dims,step=stop,seed=seed),final)
    dump(run_dir/f'run_{seed}.json',dict(**system_info(),seed=seed,step=stop,epoch_size=6500,presentations=16*stop,order_sha=h,
        parameters=sum(p.numel() for p in net.parameters()),net_sha=sha(ROOT/'graphnet.py'),train_sha=sha(Path(__file__)),
        optimizer='Adam, lr=0.001, gradient norm clipped at 2.0',dtype=str(bank[0]['node'].dtype),
        peak_MiB=torch.cuda.max_memory_allocated()/2**20,seconds=dur,path=final.name,sha=sha(final)))
    print('frozen',seed,dur,sha(final),flush=True)
if __name__=='__main__':
    audit=jread(NET/'preflight.json')
    assert audit['passed'] and audit['net_sha']==sha(ROOT/'graphnet.py') and audit['train_sha']==sha(Path(__file__))
    tr=view('train');tm=time.perf_counter()
    bank=loadbank(tr,dtype=getattr(torch,audit['chosen']))
    sync();print('bank seconds',time.perf_counter()-tm,'allocated MB',torch.cuda.memory_allocated()/2**20,flush=True)
    for seed in SEEDS:
        if (NET/f'net_{seed}.pt').exists():
            assert sha(NET/f'net_{seed}.pt')==jread(NET/f'run_{seed}.json')['sha']
            continue
        run(seed,bank,resume=True)
