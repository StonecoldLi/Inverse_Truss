"""FP64 training in exact precontracted Gram coordinates. Same load and parent stream as B11-S."""
import sys,platform
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from physical import *
def grams(x,y):
    bf,bc,k,K=system(x);F=x['F'];f=x['free'];c=x['fixed']
    T,en,des=trial(x,(bf,bc,k,K))
    force_scale=norm(F[:,f],axis=1,keepdims=True)
    ref=k.mean();V=T;N=(bf@T)*(k/ref)[:,None];R=bc.T@N
    # Force units divided by ||F_f||, displacement scaled by kbar/||F_f||.
    a=dict(h=V.T@(K@V)/ref,gram=np.stack([q.T@q for q in [V,N,R]]),en=en,des=des)
    yy=[y['u']*ref/force_scale,y['N']/force_scale,y['R']/force_scale]
    d=np.stack([(v**2).sum(1) for v in yy],axis=1)
    yy[-1]=yy[-1]+F[:,c]/force_scale
    e=dict(rhs=(F[:,f]/force_scale)@T,b=np.stack([q@v for q,v in zip(yy,[V,N,R])],axis=1),
        const=np.stack([(q**2).sum(1) for q in yy],axis=1),den=d)
    assert min(d.ravel())>0
    return a,e
def bank(lib,tags,device):
    st=time.perf_counter()
    n=max(len(lib.inputs(t,[lib.keys(t)[0]])['xyz_m']) for t in tags)
    for i,t in enumerate(tags):
        x=lib.inputs(t);y=lib.targets(t);L=len(x['F'])
        g,v=grams(x,y);g['des']=np.pad(g['des'],((0,n-len(g['des'])),(0,0)))
        if i==0:
            G={k:torch.empty(len(tags),*q.shape,dtype=torch.float64,device=device) for k,q in g.items()}
            E={k:torch.empty(len(tags)*L,*q.shape[1:],dtype=torch.float64,device=device) for k,q in v.items()}
        for k,q in g.items():G[k][i].copy_(torch.as_tensor(q))
        for k,q in v.items():E[k][i*L:(i+1)*L].copy_(torch.as_tensor(q))
    eye=torch.eye(54,device=device,dtype=torch.float64)[None]
    print('basis bank',len(tags),'in',time.perf_counter()-st,'s',flush=True)
    return G,E,L,eye
def init(tr,s):
    torch.manual_seed(s)
    d=tr[0]['des'].shape[-1]
    net=Correction(d).double().to(tr[0]['des'].device)
    opt=torch.optim.Adam(net.parameters(),lr=.001,fused=True)
    return net,opt
def loss(tr,net,ii,details=False):
    G,E,L,I=tr
    P=ii//L
    g={key:v.index_select(0,P) for key,v in G.items()};e={key:v.index_select(0,ii) for key,v in E.items()}
    a,W=net(g['des'],g['en'])
    # V = T X. X has 54 independent columns because of the identity block.
    X=torch.cat([I.expand(len(ii),-1,-1),I*a[:,None],W],dim=1)
    h=X.transpose(1,2)@(g['h']@X)
    b=X.transpose(1,2)@e['rhs'][:,:,None]
    # Same subspace and response as reduced QR in prediction; derivative of the invariant response.
    u,info=torch.linalg.solve_ex(h,b)
    z=X@u
    terms=(z.transpose(1,2)[:,None]@(g['gram']@z[:,None])).reshape(len(ii),3)
    square=(terms-2*(e['b']@z).squeeze(-1)+e['const'])/e['den']
    if details:return square,g,h,X,z,info
    return square.mean(),torch.cat([square.detach().clamp(min=0).sqrt().mean(0),a.detach().mean()[None],info.detach().abs().max().double()[None]])
def step(tr,net,opt,ii):
    opt.zero_grad(set_to_none=True)
    v,diag=loss(tr,net,ii);v.backward()
    grad=torch.nn.utils.clip_grad_norm_(net.parameters(),2.,foreach=True)
    opt.step()
    return torch.cat([v.detach()[None],diag,grad.detach()[None]])
def order(s):
    f=S/f'03/orders/{s}.npz';h=sha(f)
    assert h==jread(S/f'03/runs/B11_{s}.json')['order_sha']
    indices=load(f)['Hplus_index']
    assert indices.shape==(20000,16) and np.array_equal(np.unique(indices),np.arange(6500))
    return torch.as_tensor(indices,device='cuda'),h
def run(tr,s):
    idx,h=order(s);net,opt=init(tr,s)
    final=BAS/f'net_{s}.pt';ck=BAS/f'intermediate_{s}.pt'
    if final.exists():
        assert jread(BAS/f'run_{s}.json')['sha']==sha(final);return
    rows=[];start=0;sec=0.
    if ck.is_file():
        old=torch.load(ck,map_location='cpu',weights_only=True)
        assert old['order_sha']==h and old['net_sha']==sha(ROOT/'physical.py')
        start=old['step'];net.load_state_dict(old['state']);opt.load_state_dict(old['opt']);rows=old['rows'];sec=old['seconds']
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    st=time.perf_counter();recent=[]
    for j in range(start,20000):
        q=step(tr,net,opt,idx[j]);recent.append(q)
        if (j+1)%100==0:
            a=torch.stack(recent).cpu().numpy();recent=[]
            assert np.isfinite(a).all() and not np.any(a[:,5]) and min(a[:,0])>=-1e-10
            with torch.no_grad():
                _,_,H,_,_,_=loss(tr,net,idx[j],True)
                eig=np.linalg.eigvalsh(H.cpu().numpy())
                assert np.all(eig>0)
                cond=float(max(eig[:,-1]/eig[:,0]))
            dur=sec+time.perf_counter()-st
            rows.append(dict(seed=s,step=j+1,seconds=dur,checked_cond_H=cond,peak_MiB=torch.cuda.max_memory_allocated()/2**20,
               **dict(zip(['loss','u','N','R','gate','info','grad'],map(float,a.mean(0)))),max_grad=float(a[:,-1].max())))
            if j==99 or (j+1)%500==0:
                print(s,j+1,'s',round(dur,1),'stats',np.round(a.mean(0),7),'cond',round(cond),flush=True)
                table(BAS/f'train_{s}.csv',rows)
            if (j+1)%2000==0:
                torch.save(dict(step=j+1,state=net.state_dict(),opt=opt.state_dict(),rows=rows,seconds=dur,order_sha=h,net_sha=sha(ROOT/'physical.py')),ck.with_suffix('.part'))
                ck.with_suffix('.part').replace(ck)
    torch.save(dict(step=20000,state=net.state_dict(),seed=s,d=net.d),final)
    dump(BAS/f'run_{s}.json',dict(seed=s,order_sha=h,net_sha=sha(ROOT/'physical.py'),coarse_sha=sha(ROOT/'coarse.py'),train_sha=sha(Path(__file__)),
          parameters=sum(v.numel() for v in net.parameters()),dtype='float64',step=20000,presentations=320000,seconds=sec+time.perf_counter()-st,
          peak_MiB=torch.cuda.max_memory_allocated()/2**20,sha=sha(final),device=torch.cuda.get_device_name(),max_checked_H=max(q['checked_cond_H'] for q in rows)))
    print('frozen',s,sha(final),flush=True)
if __name__=='__main__':
    audit=jread(BAS/'preflight.json')
    assert audit['passed'] and audit['net_sha']==sha(ROOT/'physical.py') and audit['train_sha']==sha(Path(__file__))
    lib=view('train');t=time.perf_counter();tr=bank(lib,lib.tags,'cuda')
    dump(BAS/'cache_time.json',dict(seconds=time.perf_counter()-t,ledger='train only'))
    for s in SEEDS:run(tr,s)
