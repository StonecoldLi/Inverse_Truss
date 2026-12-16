from network import *
import psutil, time, platform

def sync():
    torch.cuda.synchronize()
    return time.perf_counter()

def timed(kind,what,tag,fn,count,items):
    for _ in range(CFG["warmup"]):
        fn()
    sync()
    torch.cuda.reset_peak_memory_stats()
    before=torch.cuda.memory_allocated()
    ts=[]
    for i in range(count):
        st=sync()
        z=fn()
        ts.append((sync()-st)*1e3)
    mib=2**20
    row=dict(kind=kind,operation=what,tag=tag,samples=items,repeats=count,ms_mean=np.mean(ts),
             ms_p50=np.median(ts),ms_p95=np.percentile(ts,95),allocated_MiB=torch.cuda.max_memory_allocated()/mib,
             incremental_MiB=(torch.cuda.max_memory_allocated()-before)/mib,
             reserved_MiB=torch.cuda.max_memory_reserved()/mib,RSS_MiB=psutil.Process().memory_info().rss/mib)
    print(kind,what,tag,round(row['ms_mean'],3),round(row['allocated_MiB'],2),flush=True)
    return row

def sequence(mode):
    p=mode=='damage'
    cfg=CFG[mode]
    idx=read('index.json')
    keys=[(t,k) for t,r in idx.items() if r['role']=='T' for k in (range(1,4) if p else range(8))]
    rng=np.random.default_rng(CFG['seed'])
    need(len(keys)==cfg['train'],'train_count')
    batches=[]
    for epoch in range(cfg['epochs']):
        a=rng.permutation(len(keys)).reshape(-1,cfg['batch'])
        batches.append([[keys[i] for i in b] for b in a])
    return batches

def run():
    assert torch.cuda.is_available()
    deterministic(CFG['seed'])
    info=dict(device=torch.cuda.get_device_name(),torch=torch.__version__,cuda=torch.version.cuda,
         python=platform.python_version(),numpy=np.__version__,threads=torch.get_num_threads(),
         deterministic=torch.are_deterministic_algorithms_enabled(),tf32=torch.backends.cuda.matmul.allow_tf32)
    print(info)
    save('environment.json',info)
    rows=[]
    tr=tensors(load('T'))
    val=tensors(load('V'))
    for mode in ('health','damage'):
        pair=mode=='damage'
        order=sequence(mode)
        save(mode+'_order.json',order)
        it=iter([b for epoch in order for b in epoch])
        net,opt=make(dict(bypass=pair,stiffness=pair))
        def step():
            return train_step(net,opt,*train_batch(tr,next(it),pair),'pair' if pair else 'relative')
        rows.append(timed(mode,'train_pack_and_update','T',step,100,CFG[mode]['batch']))
        keys=[(t,k) for t in val for k in (range(1,4) if pair else range(8,32))]
        g,y=batch(val,keys,pair)
        with torch.no_grad():
            rows.append(timed(mode,'V_cached_forward_rel','V',lambda:errors(net(g),y,g,'relative').sqrt(),10,len(keys)))
        del g,y
    del tr,val,opt
    # Inputs only. No B/R target access or configuration choice in these timings.
    net,_=make({})
    with torch.no_grad():
        for scale in ('S1','S2','S3','S4','S5'):
            tag,r=next((k,s) for k,s in read('index.json').items() if s['scale']==scale)
            data=load(r['role'],False,[tag])
            z=tensors(data)[tag]
            g=single(z['x'],z['F'][32],z['d'][0])
            rows.append(timed(scale,'C06_cached_forward',tag,lambda:net(g),100,1))
    table('resource_probe.csv',rows)

if __name__=='__main__': run()
