"""Sequential pilot, ten-percent and remaining-rate calibration."""
def pilot(x,G0,N,mu,items):
    tests=[]
    for r in items:
        if r['cfg'] not in ('main10_z_rep3','main100_z_rep3','fixed10_axis_reseat','main10_pool_tri'):continue
        t=time.perf_counter()
        sp=bindings(g,x,G0,N,mu,r)
        m=engine.model(sp,'declared')
        start=time.perf_counter()
        a=mc.draw(m,3)
        duration=time.perf_counter()-start
        gap=None
        if m['q']<=650:
            d=mc.prepare(dict(sp,cov=np.diag(sp['cov'])),'declared','raw')
            b=mc.draw(d,3)
            assert d['model_id']==m['model_id']
            for k in ('improved','n','first_n'):assert np.array_equal(a[k],b[k])
            gap=float(np.max(np.abs(a['score']-b['score'])))
            assert gap<1e-9
        rng=np.random.Generator(np.random.PCG64(mc.seed(m,3)))
        e=rng.standard_normal((128,m['q']))
        err=0.
        for y,j in [(e[0],0),(e[-1],127)]:
            c=np.divide(m['U']@y,m['a'],out=np.zeros_like(m['a']),where=m['ok'])
            c=np.clip(c,0,m['cap'])
            val=max(0,y@y-np.linalg.norm(y-m['U']*c[:,None],axis=1).min()**2)
            err=max(err,abs(val-a['score'][j]))
        assert err<1.e-7
        tests.append(dict(cfg=r['cfg'],q=m['q'],direct_err=err,dense_err=gap,seconds=time.perf_counter()-t,
                          draw128_s=duration,scaled_draw_s=duration*19999/128))
        del m,sp
    assert len(tests)==4
    dump('test.json',tests)
def main():
    x,G0,N,mu,sd,lays=nominal()
    if mode=='pilot':
        b=nominal_choices(x,G0,N,sd,lays)
        pilot(x,G0,N,mu,extract(b))
        archive('choices.npz',**b)
        return
    if mode=='cal10':
        for i in (35,44,53):pin(ticket('pilot',i))
        b=arrays(get('pilot',g,'choices.npz')) if g in (35,44,53) else nominal_choices(x,G0,N,sd,lays)
        archive('layout.npz',**b)
    else:
        for i in G:pin(ticket('cal10',i))
        b=frozen_layout(g)
    old={}
    for n in ['cuts.csv','null_check.csv']:
        for v in rows(base(n)):
            if int(v['g'])==g and v['alias']=='0' and v['noise_profile']=='declared':
                old.setdefault(v['signature'],{})[int(v['stream'])]=v
    limits=module('prior_sim',base('simulation.py'))
    limits.math=math
    lines=[]; known={}
    for r in extract(b):
        if (r['rate']==10)!=(mode=='cal10'):continue
        name=r['cfg']; sig=r['signature']
        if sig in known:
            lines.extend([dict(v,cfg=name,alias=1) for v in known[sig]])
            continue
        budget()
        t=time.perf_counter()
        sp=bindings(g,x,G0,N,mu,r)
        m=engine.model(sp,'declared')
        del sp
        prep=time.perf_counter()-t
        nref=name
        if sig in old:
            for v in old[sig].values():assert m['model_id']==v['model_id']
            nref=old[sig][1]['ref']
        entries=[]
        for stream,n in [(1,9999),(2,10000)]:
            seed='|'.join(map(str,mc.seed(m,stream)))
            t=time.perf_counter()
            if sig in old:
                v=old[sig][stream]
                assert seed==v['seed'] and v['ref']==nref
                p=base(v['path'])
                data=arrays(p)
            else:
                data=mc.draw(m,stream)
                p=out/(name+('_cal.npz' if stream==1 else '_val.npz'))
            sim=time.perf_counter()-t
            if stream==1:cuts=mc.table(m,data['score'])
            alarm,refusal,num=mc.decide(data,cuts,'mc')
            assert len(alarm)==n and np.array_equal(refusal,alarm&(data['first_n']>3))
            if sig in old:
                assert cuts['mc']==float(v['cut']) and np.array_equal(alarm,data['alarm'])
                assert np.array_equal(refusal,data['refusal']) and inputs[key(p)]==v['sha256']
            else:archive(p,**data,alarm=alarm,refusal=refusal)
            k=int(alarm.sum())
            entries.append(dict(g=g,cfg=name,ref=nref,alias=int(name!=nref),source='1.0.0' if sig in old else '1.1.0',
                   signature=sig,model_id=m['model_id'],stream=stream,seed=seed,q=m['q'],members=m['m'],rank=9500,n=n,
                   cut=cuts['mc'],alarms=k,refusals=int(refusal.sum()),failures=0,equals=int((data['score']==cuts['mc']).sum()),
                   **limits.limits(k,n),prepare_s=prep if stream==1 else 0,draw_or_read_s=sim,path=key(p),sha256=sha(p)))
        known[sig]=entries
        lines.extend(entries)
        del m
    assert len(lines)==(36 if mode=='cal10' else 6)
    table('lines.csv',lines)
