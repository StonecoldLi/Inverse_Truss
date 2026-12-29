"""Two frozen-backbone transfer arms with the same 320000 graph/load/member/d trials per seed.
Training inputs and updates have no development access. The only prior check is a Boolean gate.
"""
from transfer_model import *
def f64(a,dev='cuda'):return torch.as_tensor(a,device=dev,dtype=torch.float64)
def prep(tr):
    rng=np.random.default_rng(41027);st=time.perf_counter()
    scales=[];labels=[];flow=[];pl=[];audit=[];graphs=[];td=ta=0.
    for j,t in enumerate(tr.tags):
        x=tr.inputs(t);y=tr.targets(t)['N'];ids=tr.ids(t);A=x['area_m2']
        beg=time.perf_counter()
        bf,bc,k,K=system(x);lu=factor(K);L=y.shape[0];m=len(k);nf=K.shape[0]
        f=x['free'];zrows=np.flatnonzero(f%3==2);con=x['connectivity']
        anchors=np.concatenate([rng.choice(np.flatnonzero(x['member_role']==r),4,replace=False) for r in ['upper_chord','lower_chord','web']])
        assert len(anchors)==ANCHORS and L==50
        V=lu.solve(bf[anchors].T.toarray()).T;X=(bf@V.T).T*k
        leverage=X[np.arange(len(anchors)),anchors].copy()
        assert min(leverage)>0 and max(leverage)<1.00000001
        X[np.arange(len(anchors)),anchors]-=1.
        bz=[];bn=[];rows=[]
        for a,i in enumerate(anchors):
            Z=rng.choice(len(zrows),PROBES,replace=False)
            near=np.flatnonzero(np.isin(con,con[i]).any(1)&(np.arange(m)!=i))
            pre=np.r_[i,rng.choice(near,min(len(near),7),replace=False)].astype(int)
            J=np.concatenate((pre,rng.choice(np.setdiff1d(np.arange(m),pre),PROBES-len(pre),replace=False)))
            rng.shuffle(J)
            bz.append(Z);bn.append(J)
            pl.append(dict(tag=t,anchor_row=i,member=ids['member_ids'][i],role=x['member_role'][i],
              z_ids=' '.join(map(str,ids['node_ids'][f[zrows[Z]]//3])),n_ids=' '.join(map(str,ids['member_ids'][J])),
              adjoint_count_each=NADJ,leverage=leverage[a]))
            rows.append(np.array([V[a,zrows[Z]]*k.mean(),X[a,J]]))
        bz,bn=np.stack(bz),np.stack(bn)
        H=np.stack(rows);td+=time.perf_counter()-beg
        # Evaluate true derivatives via a separate block of transposed solves.
        beg=time.perf_counter()
        zz,indz=np.unique(zrows[bz[:,:NADJ]],return_inverse=True)
        jj,indj=np.unique(bn[:,:NADJ],return_inverse=True)
        rhs=np.zeros((nf,len(zz)+len(jj)));rhs[zz,np.arange(len(zz))]=1.
        rhs[:,len(zz):]=bf[jj].T.toarray()*k[jj]
        q=bf[anchors]@lu.solve(rhs,trans='T')
        z=q[np.arange(ANCHORS)[:,None],indz.reshape(ANCHORS,NADJ)]*k.mean()
        n=q[np.arange(ANCHORS)[:,None],len(zz)+indj.reshape(ANCHORS,NADJ)]-(anchors[:,None]==bn[:,:NADJ])
        T=np.stack((z,n),axis=1)
        err=relative(T,H[:,:,:NADJ]);assert err<1e-9
        ta+=time.perf_counter()-beg
        Nx=y[:,anchors].T
        scale=np.maximum(np.abs(Nx),np.sqrt(np.mean(y*y,axis=1))[None])
        labels.append((H,leverage,T,Nx/scale))
        flow.append((anchors,bz,bn,scale))
        graphs.append(x)
        audit.append(dict(tag=t,names=ANCHORS,load_count=L,z_rhs=len(zz),N_rhs=len(jj),adjoint_rel=err,
              min_chi=leverage.min(),max_chi=leverage.max()))
    table(FOLDER/'directions.csv',pl);table(FOLDER/'adjoint_check.csv',audit)
    elapsed=time.perf_counter()-st
    # Scale outputs using only finite-arm training target geometry, equally across probes.
    H,chi,ad,g=[np.concatenate(q,axis=0) for q in zip(*labels)]
    sc=np.sqrt((H*H).mean((0,2)))
    assert min(sc)>0
    stats=dict(training_graphs=len(graphs),directions=len(chi),adjoints_per_direction=2*NADJ,
               adjoint_rel_max=max(v['adjoint_rel'] for v in audit),scales=sc,seconds=elapsed,
               base_solve_and_preparation_seconds=td,extra_adjoint_seconds=ta,geometry_seed=41027,
               directions_sha=sha(FOLDER/'directions.csv'))
    dump(FOLDER/'cache.json',stats)
    print('common cache',stats,flush=True)
    return graphs,flow,sc,(f64(H/sc[None,:,None]),f64(chi),f64(ad/sc[None,:,None]),f64(g))
def bank(tr,common,seed):
    t=time.perf_counter()
    graphs,flow,sc,(H,chi,ad,g)=common
    model=getmodel(NET/f'net_{seed}.pt');A=[];B=[];n=[]
    for x,(I,Z,J,scale) in zip(graphs,flow):
        ctx=nominal(x,model)
        for i,z,j in zip(I,Z,J):
            a,b=features(ctx,i,z,j)
            A.append(a);B.append(b)
        n.append(ctx['N'][:,I].T/scale)
    u,v=f64(np.stack(A)),f64(np.stack(B));n=f64(np.concatenate(n))
    assert n.shape==g.shape==(130*ANCHORS,50)
    path=S/f'03/orders/{seed}.npz';order=load(path)['Hplus_index']
    assert sha(path)==jread(NET/f'run_{seed}.json')['order_sha'] and order.shape==(20000,16)
    rng=np.random.default_rng(4100+seed)
    idx=ANCHORS*(order//50)+rng.integers(ANCHORS,size=order.shape)
    loadids=order%50
    d=rng.choice([.1,.15,.2,.25],size=order.shape)
    sha_sample=hashlib.sha256(b''.join([np.asarray(k,dtype=w).tobytes() for k,w in [(idx,'<i8'),(loadids,'<i8'),(d,'<f8')]])).hexdigest()
    ledger=dict(seed=seed,seconds=time.perf_counter()-t,pretrained_sha=sha(NET/f'net_{seed}.pt'),order_sha=sha(path),
            sample_sha=sha_sample,min_visits=int(np.bincount(idx.ravel()).min()),max_visits=int(np.bincount(idx.ravel()).max()),
            drops=[int((d==f).sum()) for f in [.10,.15,.20,.25]],presentations=order.size)
    print('features',ledger,flush=True)
    dump(FOLDER/f'bank_{seed}.json',ledger)
    return (u,v,H,chi,ad,g,n), (to_t(idx.astype('int64'),'cuda'),to_t(loadids.astype('int64'),'cuda'),f64(d)),sc,ledger
def init(t,s):
    torch.manual_seed(s)
    X=t[0]
    net=Increment([X[0].shape[-1],X[1].shape[-1]]).double().cuda()
    opt=torch.optim.Adam(net.parameters(),lr=.001,fused=True)
    return net,opt
def loss(t,net,j,adj):
    (A,B,H,chi,ad,g,n),(I,L,d),_,_=t
    a=I[j];ell=L[j];w=d[j]
    q=net(A.index_select(0,a),B.index_select(0,a))
    pv=n[a,ell,None,None];fv=g[a,ell,None,None]
    p=pv*(q[...,0]+q[...,1]*w[:,None,None])
    y=fv*H.index_select(0,a)/(1-chi[a]*w)[:,None,None]
    de=(p-y).square().mean((0,2))
    if adj:
        grad=pv*q[:,:,:NADJ,0]
        re=fv*ad.index_select(0,a)
        dr=(grad-re).square().mean((0,2))
        v=.5*(de.mean()+dr.mean())
    else:v=de.mean();dr=torch.zeros_like(de)
    return v,torch.cat((v.detach()[None],de.detach(),dr.detach()))
def step(t,net,opt,j,adj):
    opt.zero_grad(set_to_none=True);v,stats=loss(t,net,j,adj);v.backward()
    gn=torch.nn.utils.clip_grad_norm_(net.parameters(),2.,foreach=True)
    opt.step()
    return torch.cat((stats,gn[None]))
def preflight(t):
    net,opt=init(t,3)
    # Verify true derivative of the d-multiplied response and an independent slope-arm parameter direction.
    A,B=t[0][:2];Q=net(A[:3],B[:3])
    f=lambda h:h*(Q[...,0]+h*Q[...,1])
    a=(f(.0001)-f(-.0001))/.0002
    err=(a-Q[...,0]).abs().max().item()
    assert err<1e-11
    v,_=loss(t,net,9,True);v.backward()
    ref=[]
    with torch.no_grad():
        for p in (net.z[-1].bias,net.axial[-1].bias):
            for k in [0,1]:
                base=p[k].item();e=.00001
                p[k]=base+e;u=loss(t,net,9,True)[0].item()
                p[k]=base-e;w=loss(t,net,9,True)[0].item();p[k]=base
                ref.append(abs(p.grad[k].item()-(u-w)/(2*e)))
    assert max(ref)<1e-8
    torch.cuda.reset_peak_memory_stats();st=time.perf_counter()
    a=torch.stack([step(t,net,opt,j,True) for j in range(100)]).cpu().numpy()
    assert np.isfinite(a).all()
    out=dict(passed=True,seconds100=time.perf_counter()-st,param_fd=max(ref),slope_fd=err,
        peak_MiB=torch.cuda.max_memory_allocated()/2**20,initial_check_seed=3,model_sha=sha(GRAD/'transfer_model.py'))
    print('preflight',out,flush=True);dump(FOLDER/'preflight.json',out)
def train(t,seed,arm):
    file=FOLDER/f'{arm}_{seed}.pt';r=file.with_suffix('.json')
    if file.exists():
        old=jread(r);assert old['sha']==sha(file) and old['sample_sha']==t[-1]['sample_sha'] and old['train_sha']==sha(Path(__file__))
        return
    net,opt=init(t,seed);adj=arm=='Adjoint'
    init_sha=hashlib.sha256(b''.join([p.detach().cpu().numpy().tobytes() for p in net.parameters()])).hexdigest()
    if adj:assert init_sha==jread(FOLDER/f'Delta_{seed}.json')['init_sha']
    torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
    st=time.perf_counter();rows=[];L=[]
    for j in range(20000):
        L.append(step(t,net,opt,j,adj))
        if (j+1)%100==0:
            M=torch.stack(L).cpu().numpy();L=[]
            assert np.isfinite(M).all()
            rows.append(dict(step=j+1,seconds=time.perf_counter()-st,**dict(zip(['loss','z','N','slope_z','slope_N','grad'],M.mean(0)))))
            if (j+1)%2500==0:
                table(file.with_suffix('.csv'),rows)
                print(arm,seed,j+1,round(rows[-1]['seconds'],1),M.mean(0).round(6),flush=True)
    torch.save(dict(arm=arm,seed=seed,state=net.state_dict(),dims=net.dims,scales=f64(t[2],'cpu')),file)
    usage=dict(arm=arm,seed=seed,step=20000,presentations=320000,dtype='float64',seconds=time.perf_counter()-st,peak_MiB=torch.cuda.max_memory_allocated()/2**20,
         parameters=sum(p.numel() for p in net.parameters()),sha=sha(file),init_sha=init_sha,sample_sha=t[-1]['sample_sha'],model_sha=sha(GRAD/'transfer_model.py'),train_sha=sha(Path(__file__)),pretrained_sha=t[-1]['pretrained_sha'])
    dump(r,usage)
    print('frozen',arm,seed,usage,flush=True)
def main():
    trigger=jread(GRAD/'trigger.json')
    assert trigger['run4B'] and next(k for k in trigger['condition'] if k['arm']=='GNN')['trigger']
    tr=view('train')
    assert len(tr.tags)==130
    c=prep(tr)
    for s in SEEDS:
        t=bank(tr,c,s)
        if s==11:preflight(t)
        if '--precheck' in sys.argv:return
        for a in ('Delta','Adjoint'):train(t,s,a)
        del t
if __name__=='__main__':main()
