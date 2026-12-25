"""Gaussian-means upper bounds with shared false-alarm budget. Scoring only."""
from scipy.optimize import brentq,minimize_scalar
def dual(D,w,budget,alarm=False,detail=False):
    # P_i(E_i) <= lambda_i*P_0(E_i)+E0[(LR_i-lambda_i)_+].
    # The constraint is sum q_i <= 2*k*graphs*alpha for a list or sum w_i*q_i <= alpha for detection.
    assert np.all(np.isfinite(D)) and D.min()>=0 and w.min()>0 and abs(w.sum()-1)<1.e-10
    assert budget>=0
    if not budget:return (0.,0.,0.) if detail else 0.
    coeff=w if alarm else np.ones_like(D)
    assert budget<coeff.sum()
    # A floor on D only increases the upper bound. Log shifts avoid overflow for weak signals.
    D=np.maximum(D,1.e-10)
    logw=np.log(w/coeff)
    half=D*.5
    def costs(a):
        return float(coeff@ndtr((logw-a)/D-half))-budget
    hi=max(logw.max()+20.,0.)
    lo=logw.min()-45.
    if costs(lo)<=0:
        # Almost perfectly separated signals. Any nonnegative multiplier still bounds the answer.
        a=lo
    else:a=brentq(costs,lo,hi,xtol=2.e-14,rtol=1.e-14,maxiter=120)
    z=(logw-a)/D
    p=ndtr(z+half)
    q=ndtr(z-half)
    lam=math.exp(a)
    val=lam*budget+np.maximum(w*p-lam*coeff*q,0).sum()
    # Check by a feasible probability allocation, scaling down when a tie straddles the budget.
    qsum=float(coeff@q)
    if qsum>budget:
        # Tangent-direction bound on the possible residual is logged in audit; this formula
        # gives a feasible lower value for the relaxed objective by concavity.
        low=float(w@p)*budget/qsum
    else:low=float(w@p)
    assert val>=low-2e-11 and 0<=val<=1+1.e-7
    bound=min(1.,float(val)+2e-12)
    return (bound,a,bound-low) if detail else bound

def distances(x,orders,g):
    # Same nominal member for two design amplitudes, independent of the observations.
    m=len(x['ids']);n=len(x['nodes']);p=int(x['p'])
    zz=np.einsum('ijk,k->ij',np.square(x['T']),.5/x['sigma']**2)
    d=np.array([.10,.25])
    c=d[None,:]/(1-x['rho'][:,None]*d[None,:])
    for name,idx in nesting(orders,n):
        yield name,len(idx),np.sqrt(zz[:,idx].sum(axis=1))[:,None]*c
    yield 'fix01',p,np.sqrt(np.square(x['T'][:,:p]).sum(axis=(1,2))/(2*.01**2))[:,None]*c
    yield 'full_fix01',n,np.sqrt(np.square(x['T']).sum(axis=(1,2))/(2*.01**2))[:,None]*c
    with np.load(A/f'cache/{g}.npz',allow_pickle=False) as f:
        E=f['E'];U=f['base']
    assert E.shape==(m,p,2) and U.shape==(p,2)
    yield 'strain',p,np.sqrt(zz[:,:p].sum(axis=1)+np.square(E).sum(axis=(1,2))/(2*5**2))[:,None]*c
    yield 'ideal_reference',p,np.sqrt(2*zz[:,:p].sum(axis=1))[:,None]*c
    a=x['T'][:,:p,:]
    a=a-(a*U).sum(axis=1,keepdims=True)/(U*U).sum(axis=0,keepdims=True)*U
    yield 'projbase',p,np.sqrt(np.einsum('ijk,k->i',np.square(a),.5/x['sigma']**2))[:,None]*c
def weights_and_cases():
    design=positions()
    roster=rows(A/'truth.csv')
    groups=defaultdict(list)
    audit=[];labels=[]
    obs=[]
    for g in graphs:
        x=nominal(g)
        dsgn=design[g]
        n=len(x['nodes']);m=len(x['ids'])
        tags={v['member']:v['role'] for v in roster if v['g']==g and v['scope']=='primary'}
        idx=np.array([i for i,k in enumerate(x['ids']) if k in tags])
        assert len(tags)==len(idx)==6 and Counter(x['role'][idx])=={r:2 for r in roles}
        assert all(x['role'][i]==tags[x['ids'][i]] for i in idx)
        sub=np.zeros(m,bool);sub[idx]=True
        prior=class_prior(x['role'])
        for i,rod in enumerate(x['ids']):
            labels.append(dict(g=g,member=rod,role=x['role'][i],dev_sample=int(sub[i]),all_weight=prior[i]/30,
                dev_weight=(1/180 if sub[i] else 0)))
        direct={}
        for key,k,D in distances(x,dsgn,g):
            assert D.shape==(m,2) and D.min()>=0
            groups[key].append(D)
            if key=='geo10':
                a=x['T'][:,:k,:]/(math.sqrt(2)*x['sigma'])
                for h,d in enumerate((.1,.25)):
                    assert np.allclose(D[:,h],np.linalg.norm(a.reshape(m,-1),axis=1)*d/(1-d*x['rho']),atol=2.e-11,rtol=1.e-11)
            if key.endswith('100'):direct[key]=D
            for i in idx:
                obs.append(dict(condition=key,g=g,member=x['ids'][i],role=x['role'][i],points=k,D10=D[i,0],D25=D[i,1]))
            audit.append(dict(condition=key,g=g,n=m,points=k,blind_below_1e_8=int(sum(D[:,0]<1.e-8)),
                median10=float(np.median(D[:,0])),median25=float(np.median(D[:,1])),
                zero_weight=float(prior[D[:,0]<1.e-8].sum())))
        assert np.allclose(direct['geo100'],direct['rand100'],rtol=1.e-10,atol=1.e-10)
        assert np.allclose(direct['geo100'],direct['gain100'],rtol=1.e-10,atol=1.e-10)
    assert len(labels)==53488 and len(obs)==len(groups)*180
    data={k:np.concatenate(v,axis=0) for k,v in groups.items()}
    for method in ['geo','gain','rand']:
        for i,j in zip(sizes,sizes[1:]):
            assert np.all(data[method+'%02d'%i]<=data[method+'%02d'%j]+1.e-9)
    table(R/'D0_graphs.csv',audit);table(R/'D0_sample.csv',obs)
    # Group membership is accessible in the evaluation process only.
    table(R/'D0_index.csv',labels)
    for k,D in data.items():
        buf=io.BytesIO();np.save(buf,D,allow_pickle=False)
        save(R/('D0_'+k+'.npy'),buf.getvalue())
    return data,labels

def bounds_by_cell(data,labels):
    out=[];sweep=[]
    for scope in ('dev_sample','all_class_weighted'):
        p=np.array([v['dev_weight' if scope=='dev_sample' else 'all_weight'] for v in labels])
        idx=(p>0)
        w=p[idx]
        assert abs(w.sum()-1)<1.e-10
        joined=np.repeat(w/2,2)
        for name,dd in data.items():
            D=dd[idx]
            for level,xx,ww,repeat in [('primary',D.ravel(),joined,2),('0.1',D[:,0],w,1),('0.25',D[:,1],w,1)]:
                bound,price,dual_gap=dual(xx,ww,3*30*.05*repeat,detail=True)
                detect=dual(xx,ww,.05,alarm=True)
                noalarm=dual(xx,ww,3*30*repeat)
                out.append(dict(scope=scope,condition=name,level=level,rods=len(D),states=len(xx),
                    min_distance=min(xx),median_unweighted=np.median(xx),below1_weight=ww@(xx<1),
                    top3_cap=bound,detect_cap=detect,raw_top3_cap=noalarm,combined_cap=min(bound,noalarm,detect),
                    log_multiplier=price,relaxation_gap_bound=dual_gap))
                assert bound<=noalarm+1.e-9
            if name not in ('geo01','geo05','geo10','geo25','geo50','geo100','gain10','fix01','full_fix01','strain'):continue
            xx=D.ravel()
            def at(k):
                return min(dual(xx*k,joined,9.),dual(xx*k,joined,.05,alarm=True))
            ref=at(1.)
            s=math.sqrt(2)
            # Grid brackets the crossing before a one-dimensional solve. This is a necessary condition.
            cap=1.
            while cap<65536 and at(cap)<.80:cap*=2.
            crossing='' if at(cap)<.80 else (1. if ref>=.80 else math.exp(brentq(lambda t:at(math.exp(t))-.8,0.,math.log(cap),xtol=1.e-7)))
            sweep.append(dict(scope=scope,condition=name,cap_now=ref,fixed_baseline_asymptote=at(s),
                cap_half_sd=at(2.),cap_quarter_sd=at(4.),cap_tenth_sd=at(10.),min_gain=crossing,
                relative_sd_max=1/crossing if crossing else '',new_complete_rounds_lb=math.ceil(crossing**2) if crossing else ''))
            print(scope,name,round(ref,4),str(crossing)[:8],flush=True)
    table(R/'bounds.csv',out)
    table(R/'precision.csv',sweep)
def test_bounds():
    # Equal distance and prior have an analytic solution by concavity. Test non-uniform
    # mixtures against a separate minimization on the positive-part dual.
    tests=[]
    for D in [0.,1.e-8,.01,.3,1.,3.,6.,15.,100.]:
        for budget in [.09,1.5,6.]:
            a=dual(np.full(12,D),np.ones(12)/12,budget)
            b=ndtr(ndtri(budget/12)+D)
            tests.append(dict(name='constant',D=D,budget=budget,value=a,ref=b,error=abs(a-b)))
    for k in range(8):
        rng=np.random.default_rng(106+k)
        w=rng.uniform(.2,1.5,24);w/=w.sum()
        d=rng.uniform(.1,7.,24)
        b=.9
        def obj(loglambda):
            t=math.exp(loglambda)
            v=(np.log(w)-loglambda)/d
            return b*t+sum(w*ndtr(v+d*.5)-t*ndtr(v-d*.5))
        ref=minimize_scalar(obj,method='bounded',bounds=(-35.,8.),options={'xatol':1.e-12})
        assert ref.success
        a=dual(d,w,b)
        tests.append(dict(name='mixed'+str(k),D='',budget=b,value=a,ref=ref.fun,error=abs(a-ref.fun)))
    assert max(v['error'] for v in tests)<1.e-8
    table(R/'bound_tests.csv',tests)
def do_limits():
    test_bounds()
    data,labels=weights_and_cases()
    bounds_by_cell(data,labels)
