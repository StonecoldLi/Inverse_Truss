"""Independent numeric and input validation using only nominal graphs, public observations and recorded outputs."""
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
def direct_FE(g,x):
    # Rebuild all 6x6 truss contributions from unit directions. No inverse update used for the check.
    with np.load(C/f'registry/{g}.npz',allow_pickle=False) as f:
        xyz,conn,area,E,rest,F,node=[f[s] for s in ('xyz_m','connectivity','area_m2','E_Pa','fixed','force','node_ids')]
    ij=xyz[conn[:,1]]-xyz[conn[:,0]]
    L=np.sqrt(np.sum(ij*ij,axis=1))
    unit=ij/L[:,None]
    dof=(conn[:,:,None]*3+np.arange(3)).reshape(len(L),6)
    v=np.column_stack([-unit,unit])
    local=np.einsum('na,nb,n->nab',v,v,area*E/L)
    I=np.repeat(dof,6,axis=1).ravel()
    J=np.tile(dof,(1,6)).ravel()
    keep=np.ones(xyz.size,bool);keep[rest]=False
    load=F.reshape(2,-1).T[keep]
    ix={s:i for i,s in enumerate(node)}
    sites=np.array([ix[s]*3+2 for s in x['nodes']])
    assert np.array_equal(np.sort(sites),np.flatnonzero(keep & (np.arange(xyz.size)%3==2)))
    sensors=[q for q in gauges if q['g']==g]
    mid={m:i for i,m in enumerate(x['ids'])}
    gauges_ix=np.array([mid[s['member']] for s in sensors])
    for s,i in zip(sensors,gauges_ix):
        assert set(node[conn[i]])=={s['start'],s['end']}
    def solve(factor):
        K=coo_matrix(((local*factor[:,None,None]).ravel(),(I,J)),shape=(xyz.size,xyz.size)).tocsr()
        K=K[keep][:,keep].tocsc()
        u=np.zeros((xyz.size,2))
        u[keep]=spsolve(K,load,permc_spec='COLAMD',use_umfpack=False)
        resid=np.linalg.norm(K@u[keep]-load,axis=0)/np.linalg.norm(load,axis=0)
        assert max(resid)<1.e-8
        eps=np.einsum('ij,ijk->ik',v[gauges_ix],u[dof[gauges_ix]])/L[gauges_ix,None]
        return u[sites]*1000,eps*1.e6,resid
    factor=np.ones(len(conn))
    u0,e0,_=solve(factor)
    assert np.allclose(np.maximum(.01,.005*np.sqrt(np.mean(u0*u0,axis=0))),x['sigma'],atol=1.e-8)
    checks=[]
    for role in roles:
        pool=np.where(x['role']==role)[0]
        rod=pool[len(pool)//2] # fixed middle entry, independent of observation or test position.
        for d in (.1,.25):
            factor[rod]=1.-d
            u,e,res=solve(factor)
            factor[rod]=1.
            alpha=d/(1-d*x['rho'][rod])
            for h,ld in enumerate(('C06','WX')):
                zerr=abs((u-u0)[:,h]-alpha*x['T'][rod,:,h])
                eerr=abs((e-e0)[:,h]-alpha*x['E'][rod,:,h])
                checks.append(dict(g=g,tag=split[g]['tag'],role=role,member=x['ids'][rod],d=d,load=ld,
                    points=len(zerr),gauges=len(eerr),relative_residual=res[h],max_mm=max(zerr),max_ue=max(eerr),
                    ok=int(max(zerr)<1.e-6 and max(eerr)<1.e-4)))
    return checks

def challenge(tem,sample):
    cases=[]
    def test(k,**change):
        v=dict(sample,**change)
        try:estimate_one(tem,v)
        except ValueError:cases.append(k)
        else:raise AssertionError('accepted '+k)
    for k in ('true_member','d','load_change','target','file_path','prior_label','third_load','D0','D1','fold','g','row'):
        test(k,**{k:0})
    test('site order',nodes=tuple(reversed(sample['nodes'])))
    test('load order',loads=('WX','C06'))
    test('sd0',sd=np.zeros_like(sample['sd']))
    test('masked',valid=np.zeros_like(sample['valid']))
    test('nan',delta=sample['delta']*np.nan)
    test('shape',delta=sample['delta'][:-1])
    test('float32',delta=sample['delta'].astype(np.float32))
    test('mask_type',valid=sample['valid'].astype(int))
    assert len(cases)==20
    return cases

def analytic_check():
    # Evaluate every positive-part dual at its recorded multiplier, scalar Gaussian tail integration
    # with no clipping of nonzero distances and no root finding. Separate primal on the dev subset.
    roster=rows(R/'D0_index.csv')
    checks=[]
    for v in rows(R/'bounds.csv'):
        if v['condition'] not in ['geo01','geo05','geo10','geo25','geo50','geo100','gain10','fix01','full_fix01','strain']:continue
        if v['level']!='primary':continue
        D=np.load(R/('D0_'+v['condition']+'.npy'),allow_pickle=False)
        assert len(D)==len(roster)
        col='all_weight' if v['scope']=='all_class_weighted' else 'dev_weight'
        t=math.exp(float(v['log_multiplier']))
        tail=[];P=[];Q=[]
        for rec,ds in zip(roster,D):
            w=float(rec[col])/2
            if w==0:continue
            for d in ds:
                d=float(d)
                if d<1.e-14:
                    q=p=float(w>t)
                else:
                    crit=d/2+math.log(t/w)/d
                    q=.5*math.erfc(crit/math.sqrt(2))
                    p=.5*math.erfc((crit-d)/math.sqrt(2))
                Q.append(q);P.append(w*p);tail.append(max(w*p-t*q,0.))
        dual=9*t+math.fsum(tail)
        feasible=math.fsum(P)*min(1.,9./max(1.e-300,math.fsum(Q)))
        checks.append(dict(condition=v['condition'],scope=v['scope'],states=len(Q),primal=feasible,
            dual=dual,reported=v['top3_cap'],abs_error=abs(float(v['top3_cap'])-dual),budget_used=math.fsum(Q),gap=dual-feasible))
    assert len(checks)==20 and max(v['abs_error'] for v in checks)<1.e-8 and min(v['gap'] for v in checks)>-1.e-10
    table(R/'independent_caps.csv',checks)
    return max(v['abs_error'] for v in checks)

def do_inspect():
    order=positions()
    fe=[];errors=[];greedy_tests=0;pair_tests=0;controls=[];slots=0;flips=0;gaps=[]
    for g in graphs:
        x=enrich(g,nominal(g))
        fe.extend(direct_FE(g,x))
        n=len(x['nodes']);p=int(x['p']);m=len(x['ids'])
        full=observations(g)
        assert np.array_equal(order[g]['rand'],x['rand'])
        # Physical-site identity and overlap of the actual paired arrays.
        for q in ('geo','rand','gain'):
            seq=order[g][q]
            assert np.array_equal(full['delta'][:,seq][:,np.argsort(seq)],full['delta'])
            slots+=n
        raw=full['delta'][:,:p]
        for label in ('loadplus','loadminus','unknown'):
            assert np.all(np.isfinite(full[label])) and raw.shape==full[label].shape
            # Only healthy cases have no damage-scale term. Directly test a known artificial offset instead.
            additive=np.array([.05,-.05])*x['base']
            gap=float(abs(projection(full[label]+additive,x['base'])-projection(full[label],x['base'])).max())
            assert gap<1.e-9
            gaps.append(gap)
        # Check every greedy step on three pre-fixed S1 graphs against exhaustive maximization.
        if g in ['25','35','45']:
            V=matrix(x);w=class_prior(x['role'])
            totals=np.zeros(m);used=[]
            for i in order[g]['gain'][:(n+1)//2]:
                brute=(np.log1p(V+totals)-np.log1p(totals))@w
                brute[used]=-np.inf
                assert max(brute)-brute[i]<1.e-11
                totals+=V[i];used.append(i);greedy_tests+=1
        idx=np.arange(p)
        tem=nominal_view(x,'geo10',idx,False)
        obs=sample(full,0,idx,'delta',tem)
        for field in challenge(tem,obs):controls.append(dict(g=g,invalid=field,rejected=1))
        ref,_=estimate_one(tem,obs,True)
        # Reorder measured locations with readings; permute & relabel rods, then map decisions back.
        rng=np.random.default_rng(50321+int(g))
        perm=rng.permutation(m)
        alt=dict(x)
        for name in ['ids','T','rho','role']:alt[name]=x[name][perm]
        labels=np.array([f'opaque{i}' for i in range(m)])
        a={z:y for z,y in zip(labels,alt['ids'])}
        alt['ids']=labels
        seq=rng.permutation(p)
        tmp=nominal_view(alt,'geo10',seq,False)
        ob=sample(full,0,seq,'delta',tmp)
        chk,_=estimate_one(tmp,ob,True)
        for name,q in chk.items():
            same=ref[name]
            assert abs(same['score']-q['score'])<1.e-8
            top={a[i]:float(d) for i,d in zip(q['top'].split('|'),q['amplitudes'].split('|'))} if q['top'] else {}
            expected=dict(zip(same['top'].split('|'),map(float,same['amplitudes'].split('|')))) if same['top'] else {}
            assert top.keys()==expected.keys() and all(abs(top[k]-expected[k])<1.e-7 for k in top)
            pair_tests+=1
        # Isolate a zero response and a >3-way tie so that no accidental label tie-break releases a rod.
        zero=dict(obs,delta=np.zeros_like(obs['delta']))
        test,_=estimate_one(tem,zero)
        assert test['A0']['group_n']==m and test['A0']['tol_ok']==0 and not test['A0']['top']
        assert not len(shortlist(np.r_[np.ones(4),2.,3.],1e-7)[0])
        assert len(shortlist(np.r_[1.,2.,3.,3.,4.],1e-7)[0])==2
        del full,x
    assert len(fe)==360 and all(v['ok'] for v in fe)
    table(R/'direct_fe.csv',fe)
    table(R/'rejected_inputs.csv',controls)
    # Full layouts differ only by ordering.
    allpoints=defaultdict(dict)
    with (R/'proposal.csv').open(encoding='utf-8') as f:
        for v in csv.DictReader(f):
            if v['condition'].endswith('100'):allpoints[v['g'],v['row'],v['method']][v['condition']]=v
    diff=[]
    assert len(allpoints)==4800
    for i,triple in allpoints.items():
        ref=triple['geo100']
        for k in ('rand100','gain100'):
            v=triple[k]
            if set(v['top'].split('|'))!=set(ref['top'].split('|')) or ref['first']!=v['first']:diff.append((*i,k))
    assert not diff
    caperr=analytic_check()
    report=dict(reordered_cases=pair_tests,rejected_fields=len(controls),zero_and_tie=90,physical_locations=slots,
        exhaustive_greedy_steps=greedy_tests,allpoints_cases=len(allpoints)*2,allpoints_diff=len(diff),
        FE_comparisons=len(fe),FE_z_max_mm=max(v['max_mm'] for v in fe),FE_strain_max_ue=max(v['max_ue'] for v in fe),
        max_force_residual=max(v['relative_residual'] for v in fe),oracle_check_max_gap=caperr,projected_additive_gap_mm=max(gaps))
    dump(R/'tests.json',report)
    print(report)
