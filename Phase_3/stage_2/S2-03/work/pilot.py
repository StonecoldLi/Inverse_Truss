def main():
    if mode=='design':
        assert g not in (35,44,53)
        for i in (35,44,53):pin(ticket('pilot',i))
    D=module('design',pin(W/'design.py'))
    x=registry(g)
    Nref,diag=sources.validate(x,split[g])
    G0,N,mu,sd,lays,stats=D.build(g,x)
    assert np.allclose(N,Nref)
    specs=bundle(g,x,G0,N,mu,sd,lays)
    uniq=[r for r in specs if r['ref']==r['cfg']]
    stats.update(diag)
    stats.update(n_cfg=len(specs),models=len(uniq),g=g)
    print('design',g,stats['tri_nodes'],len(uniq),round(stats['greedy_s'],2),flush=True)
    if mode=='pilot':
        tests=[]
        for name in ['main10_geo','main10_pool','main10_xyz','main1_z','main100_xyz']:
            r=next(v for v in specs if v['cfg']==name)
            t0=time.perf_counter()
            sp,noise=make_spec(g,x,G0,N,mu,r)
            m=engine.model(sp,noise)
            sec=time.perf_counter()-t0
            start=time.perf_counter()
            a=mc.draw(m,3)
            draw=time.perf_counter()-start
            if 2<m['q']<=650:
                ref=mc.prepare(dict(sp,cov=np.diag(sp['cov'])),noise,'raw')
                assert m['model_id']==ref['model_id']
                test=mc.draw(ref,3)
                for k in ('improved','n','first_n'):assert np.array_equal(a[k],test[k])
                gap=float(np.max(abs(a['score']-test['score'])))
                assert gap<1e-8
            else:gap=None
            e=np.random.default_rng(mc.seed(m,3)).standard_normal((128,m['q']))*m['L'].diag
            err=0.
            for j in (0,127):
                y=e[j]/m['L'].diag
                dot=m['U']@y
                c=np.clip(np.divide(dot,m['a'],out=np.zeros_like(dot),where=m['ok']),0,m['cap'])
                loss=np.linalg.norm(y-m['U']*c[:,None],axis=1)
                err=max(err,abs(max(0,y@y-loss.min()**2)-a['score'][j]))
            assert err<1e-7
            table0=mc.table(m,np.arange(9999,dtype=float))
            al,reject,num=mc.decide(dict(score=np.array([9499.,np.nextafter(9499.,np.inf)]),
                            improved=np.ones(2,bool),n=np.array([3,0])),table0,'mc')
            assert num.tolist()==[501,500] and al.tolist()==[False,True] and reject.tolist()==[False,True]
            tests.append(dict(cfg=name,m=m['m'],q=m['q'],prepare=sec,draw_s=draw,dense_gap=gap,direct_gap=err,peak=peak()))
            del m,sp
        estimate=sum((tests[-1]['draw_s'] if len(r['slots'])*2>tests[2]['q'] else tests[2]['draw_s'])*19999/128 for r in uniq)
        print('estimate pilot graph CPU s',round(estimate),flush=True)
        dump('pilot.json',dict(tests=tests,scaled_s=estimate))
    archive('operator.npz',G=G0,N=N,mu=mu,sigma=sd,**{f'{k[0]}_{k[1]}':v for k,v in lays.items()})
    dump('stats.json',stats)
