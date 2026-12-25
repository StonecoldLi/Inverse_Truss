"""Post hoc numerical diagnostics only. No sampling, seed replay or cut substitution."""
def reference_distribution():
    # Distribution of the sum of G independent beta-binomial predictive counts.
    G,N,a,b=30,10000,500,9500
    k=np.arange(N,dtype=float)
    ratios=(N-k)*(a+k)/((k+1)*(b+N-1-k))
    v=np.r_[0.,np.log(ratios).cumsum()]
    mass=np.exp(v-v.max())
    mass/=mass.sum()
    ar=np.fft.irfft(np.fft.rfft(mass,n=2**19)**G,n=2**19)[:G*N+1]
    assert ar.min()>-1e-12 and abs(ar.sum()-1)<1e-10
    ar[abs(ar)<1e-16]=0
    assert ar.min()>=0
    ar/=ar.sum()
    mu=G*N*.05
    sd=math.sqrt(.05*.95*(N+a+b)/((a+b+1)*N*G))
    assert abs(ar@np.arange(len(ar))-mu)<1e-5
    assert abs(np.sqrt(ar@np.square(np.arange(len(ar))-mu))/(G*N)-sd)<1e-8
    return ar,sd
def measure():
    import types
    mc=types.ModuleType("frozen_threshold")
    exec(compile(threshold.read_bytes(),str(threshold),'exec'),vars(mc))
    c={(int(r["g"]),r["method"]):r for r in rows(source("cuts.csv"))}
    v={(int(r["g"]),r["method"]):r for r in rows(source("null_check.csv"))}
    assert v.keys()==c.keys() and len(c)==180
    timer=rows(source("preparation.csv"))
    assert all(tuple(r['method'] for r in timer if int(r['g'])==g)==mix+z for g in groups)
    prep={k:math.fsum(float(r[k]) for r in timer) for k in ('load_once_s','prepare_s','worker_s')}
    prep['outside_worker_timer_s']=prep['prepare_s']-prep['worker_s']
    dump("preparation.json",dict(**prep,models=len(timer),order=mix+z,randomized=False))
    paired=[]
    D,E=[],[]
    for g in sorted(groups):
        budget()
        s,_=specs(g)
        a=s['nominal']['cov']
        w=s['joint']
        p=len(a)//2
        P=np.kron(np.ones((p,p))/p,np.eye(2))
        A=a+P*a.diagonal()
        B=a+P@a@P.T
        assert bits(A)==bits(w['cov'])
        original=mc.fingerprint(w,'declared')
        other=mc.fingerprint(dict(w,cov=B),'declared')
        assert original==c[g,'joint']['model_id']
        first=mc.seed(dict(model_id=original,noise="declared",projection="raw"),1)
        second=mc.seed(dict(model_id=other,noise="declared",projection="raw"),1)
        assert '|'.join(map(str,first))==c[g,'joint']['stream']
        d=readspec(g,'joint')
        e=archive(source(f'verification/g{g}_joint.npz'))
        D.append(d['score'])
        E.append(e['score'])
        assert np.array_equal(d['score']>float(c[g,'joint']['cut']),d['alarm'])
        assert np.array_equal(e['score']>float(c[g,'joint']['cut']),e['alarm'])
        assert int(e['alarm'].sum())==int(v[g,'joint']['alarms'])
        ks=stats.ks_2samp(D[-1],E[-1],mode='asymp')
        paired.append(dict(g=g,p=p,exact_frozen=int(original==c[g,'joint']['model_id']),
                           max_diff=np.max(np.abs(A-B)),different_elements=np.count_nonzero(A!=B),
                           model_id=original,product_id=other,seed_change=int(first!=second),
                           score_ks=ks.statistic,ks_asymptotic_p=ks.pvalue))
    table('fingerprints.csv',paired)
    ks=stats.ks_2samp(np.concatenate(D),np.concatenate(E),mode='asymp')
    theory,sd=reference_distribution()
    limits=np.searchsorted(theory.cumsum(),[.025,.975])
    result=[]
    for m in (*mix,*z):
        t=[v[g,m] for g in groups]
        assert all(int(c[g,m]['rank'])==9500 and int(c[g,m]['equal'])==1 and int(c[g,m]['above'])==499 for g in groups)
        assert len({r['stream'] for r in t})==30
        H=sum(int(r['alarms']) for r in t)
        n=sum(int(r['n']) for r in t)
        fixed=np.linalg.norm([float(r['se']) for r in t])/len(t)
        oldsum=next(r for r in rows(source('null_summary.csv')) if r['method']==m)
        assert H==int(oldsum['alarms']) and n==300000 and abs(fixed-float(oldsum['se']))<1e-12
        tail=np.abs(np.arange(len(theory))-15000)>=abs(H-15000)
        result.append(dict(method=m,n=n,alarms=H,rate=H/n,fixed_cut_se=fixed,reference_sd=sd,delta_sd=(H/n-.05)/sd,
             lower95_count=limits[0],upper95_count=limits[1],reference_abs_tail=theory[tail].sum(),
             upper_wilson_below_05=sum(float(r['hi'])<.05 for r in t),lower_wilson_above_05=sum(float(r['lo'])>.05 for r in t)))
    table('mc_uncertainty.csv',result)
    return dict(changed_fingerprints=sum(a['seed_change'] for a in paired),joint_pooled_ks=ks.statistic,
                joint_pooled_p_asymptotic=ks.pvalue,ks_samples=[len(np.concatenate(D)),len(np.concatenate(E))],
                eligibility='descriptive pooled scores only; 30 different graph-specific distributions')
