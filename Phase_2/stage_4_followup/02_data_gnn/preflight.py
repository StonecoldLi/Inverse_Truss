from train import *
def algebra(net,x):
    n=len(x['xyz_m']);m=len(x['length_m']);f=x['free'];c=x['fixed']
    random=np.random.default_rng(3108)
    F=x['F'];P,Q=F[0],F[-2];b=np.zeros_like(P);b[c]=random.normal(size=len(c))*1e3
    A=np.stack([0*P,P,Q,2.2*P,-1.7*P,P+Q,b,P+b])
    U=predict(net,x,A);err={}
    for j,(w,q) in enumerate(zip(U,'uNR')):
        expect=-b[c] if j==2 else np.zeros_like(w[1])
        err['zero_'+q]=float(abs(w[0]).max())
        err['add_'+q]=relative(w[5],w[1]+w[2])
        err['pos_'+q]=relative(w[3],2.2*w[1])
        err['neg_'+q]=relative(w[4],-1.7*w[1])
        err['Fc_'+q]=float(abs(w[6]-expect).max())
        err['Fc_mix_'+q]=relative(w[7],w[1]+expect)
    t=random.permutation(n);s=random.permutation(m);d=np.argsort(t)
    row=(3*t[:,None]+np.arange(3)).reshape(-1);inv=np.argsort(row)
    y={k:x[k][s] for k in ('E_Pa','area_m2','member_role','length_m')}
    y.update(xyz_m=x['xyz_m'][t],connectivity=d[x['connectivity'][s,::-1]],free=inv[f],fixed=inv[c])
    V=predict(net,y,A[:,row]);V[1]=V[1][:,np.argsort(s)]
    T=predict(net,dict(x,area_m2=1.9*x['area_m2']),A);T[0]*=1.9
    for q,p,w,u in zip('uNR',U,V,T):
        err['perm_flip_'+q]=relative(w,p);err['uniform_'+q]=relative(u,p)
    return err
def memory_probe(dtype,which,lib):
    torch.cuda.empty_cache();t=lib.tags[0] if not which else which
    if t=='mixed':bank=loadbank(lib,dtype=dtype)
    else:bank=loadbank(lib,[t],dtype=dtype)
    net,opt=initnet(bank,3)
    if t=='mixed':a=get_order(11)[0][:108]
    else:a=np.random.default_rng(111).integers(0,bank[-1],(108,16))
    i=to_t(a,'cuda')
    for j in range(8):step(bank,net,opt,i[j])
    sync();torch.cuda.reset_peak_memory_stats();tm=time.perf_counter();st=[]
    for j in range(8,108):st.append(step(bank,net,opt,i[j]))
    sync();dur=time.perf_counter()-tm
    arr=torch.stack(st).cpu().numpy()
    result=dict(tag=t,dtype=str(dtype),n=bank[0]['node'].shape[1],m=bank[0]['edge'].shape[1],peak_MiB=torch.cuda.max_memory_allocated()/2**20,
        seconds_100=dur,project_seed_s=dur*200.,finite=bool(np.isfinite(arr).all()),last_loss=float(arr[-1,0]),batch=16)
    print(result,flush=True)
    del bank,net,opt
    torch.cuda.empty_cache()
    return result
if __name__=='__main__':
    tr=view('train');dv=view('dev');torch.manual_seed(3)
    x=tr.inputs(tr.tags[0]);net=LinearGraph(sizes(prepare(x))).double()
    stats=[]
    for lib,t in [(tr,tr.tags[0]),(tr,'train_F1_S1_01'),(tr,'train_C2_S3_01'),(dv,'dev_F1_S5_01')]:
        x=lib.inputs(t)
        a=algebra(net,x);stats.append(dict(tag=t,**a));print(t,max(a.values()),flush=True)
        assert max(a.values())<1e-10
    table(NET/'algebra.csv',stats)
    # Diagnostics on S5 contain no validation step. Only inputs loaded, no labels for updates.
    class Virtual:
        def inputs(self,*a):return dv.inputs(*a)
        def keys(self,t):return dv.keys(t)
        def targets(self,t):
            z=dv.inputs(t)
            return {q:np.ones((54,len(z[name])))*s for q,name,s in zip('uNR',['free','length_m','fixed'],(.01,5000.,20000.))}
        tags=dv.tags
    times=[]
    for tt,lib in [('train_F1_S1_01',tr),('train_C1_S3_10',tr),('dev_F1_S5_01',Virtual()),('mixed',tr)]:
        times.append(memory_probe(torch.float32,tt,lib));table(NET/'resource.csv',times)
    times.append(memory_probe(torch.float64,'mixed',tr));table(NET/'resource.csv',times)
    choose='float32' if times[-1]['seconds_100']>times[-2]['seconds_100']*1.3 else 'float64'
    dump(NET/'preflight.json',dict(**system_info(),passed=all(r['finite'] for r in times),chosen=choose,
        net_sha=sha(ROOT/'graphnet.py'),train_sha=sha(NET/'train.py'),benchmarks=times,seed=3,
        algebra_max=max(float(v) for r in stats for k,v in r.items() if k!='tag'),S5_labels='synthetic ones, discarded'))
