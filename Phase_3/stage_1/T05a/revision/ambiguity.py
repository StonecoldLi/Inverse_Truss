"""Post-hoc identifiability diagnostics. No classification, alarm calibration or unknown member task."""
def covariance(q,share,direct):
    one=np.square(np.array([cfg['single_read_sd'][c] for c in ('dx_mm','dy_mm','plus_ue','minus_ue')]))
    unload=(np.ones((q,q)) if share else np.eye(q))
    V=np.kron(np.eye(q)+unload,np.diag(one))
    if direct:
        # Replace the difference/final position block by distinct final readings and
        # the actual number of reference readings. Keeping q copies of one shared
        # unloaded position would make the covariance singular.
        idx=np.delete(np.arange(4*q),np.s_[1::4])
        V=V[np.ix_(idx,idx)]
        count=q+(1 if share else q)
        cross=np.zeros((3*q,count))
        V=np.block([[V,cross],[cross.T,one[1]*np.eye(count)]])
    assert np.linalg.eigvalsh(V).min()>0
    return V

def joint(z):
    result=[];summ=[];bottle=[]
    actual=cfg['loads'][:4]
    grid=[(d,r) for d in cfg['d'] for r in cfg['ratios']['pilot']+cfg['ratios']['expanded']]
    inputcols=['dx_mm','dy_mm','plus_ue','minus_ue']
    quartets=[v for v in rows(P/'quartets.csv') if v['family']=='actual' and v['load']=='C06']
    for m in source:
        for lds in [[a] for a in actual]+[['C06','WX'],actual]:
            q=len(lds)
            state=[[z[m,d,r,ld] for ld in lds] for d,r in grid]
            assert all(v['ok'] for vs in state for v in vs)
            label=np.array([vs[0]['mechanism'] for vs in state])
            X=np.array([[v[c] for v in vs for c in inputcols] for vs in state])
            A=np.array([[v['mid_mm'] for v in vs] for vs in state])
            for share in (False,True):
                if share and q==1:continue
                for direct in (False,True):
                    V=covariance(q,share,direct)
                    raw=X
                    if direct:
                        initial=A-X[:,1::4]
                        assert np.max(np.ptp(initial,axis=1))<1.e-9
                        raw=np.column_stack((np.delete(X,np.s_[1::4],axis=1),A,initial[:,0:1] if share else initial))
                    white=np.linalg.solve(np.linalg.cholesky(V),raw.T).T
                    distance=np.linalg.norm(white[:,None]-white[None,:],axis=2)
                    # Independent check by transforming [increment, final position] to
                    # [initial position, final position] when the reference is not shared.
                    if direct and not share:
                        cross=np.zeros((4*q,q))
                        cross[1::4]=.05**2*np.eye(q)
                        full=np.block([[covariance(q,False,False),cross],[cross.T,.05**2*np.eye(q)]])
                        W=np.linalg.solve(np.linalg.cholesky(full),np.column_stack((X,A)).T).T
                        assert np.allclose(np.linalg.norm(W[:,None]-W[None,:],axis=2),distance,rtol=1.e-11,atol=1.e-9)
                    distance[label[:,None]==label[None,:]]=np.inf
                    worst=distance.min(axis=1)
                    setup=dict(member=m,loads='|'.join(lds),baseline='shared' if share else 'fresh',direct=int(direct))
                    all4=[]
                    for v in quartets:
                        if v['member']!=m:continue
                        ix=[grid.index((i[1],i[2])) for i in index(v).values()]
                        all4.append(worst[ix].min())
                    assert len(all4)==20
                    summ.append(dict(**setup,states=len(grid),states_over4=int(sum(worst>4)),quartets=len(all4),
                        quartets_over4=int(sum(np.array(all4)>4)),min_D=float(min(worst)),max_quartet_D=float(max(all4))))
                    for j,(d,r) in enumerate(grid):
                        h=distance[j].argmin()
                        result.append(dict(**setup,mechanism=label[j],d=d,ratio=r,closest=label[h],alt_d=grid[h][0],alt_ratio=grid[h][1],
                            nearest_D=worst[j],simple_equal_prior_error=.5*math.erfc(worst[j]/np.sqrt(8)),simple_pair_over4=int(worst[j]>4)))
                    if direct:continue
                    for d in (.1,.25):
                        k=grid.index((d,0))
                        delta=X[k]-X[0]
                        D0=distance[0,k]
                        # A complete test cycle obtains pre and post readings. Reusing the same
                        # pre-reading leaves a floor for the mean signal across repetitions.
                        Dlim=math.sqrt(2)*D0
                        i=math.floor(16/D0**2)+1
                        ds=np.tile([.02,.05,5.,5.],q)
                        W=delta.reshape(q,4)/ds.reshape(q,4)
                        if share:
                            energy=float(np.square(W-W.mean(axis=0)).sum())
                            mean_power=float(np.square(W.mean(axis=0)).sum())
                            def power(n):return n*energy+mean_power/(1+1/(n*q))
                        else:
                            def power(n):return float(np.square(W).sum())/(1+1/n)
                        assert abs(power(1)-D0**2)<1.e-8
                        if not share and power(10**18)<=16:needed='never'
                        else:
                            lo=0;hi=1
                            while power(hi)<=16:hi*=2
                            while hi>lo+1:
                                p=(lo+hi)//2
                                if power(p)>16:hi=p
                                else:lo=p
                            needed=hi
                        bottle.append(dict(**setup,pair='H_M',d=d,max_mean_shift_ue=max(abs(v['mean_ue']-w['mean_ue']) for v,w in zip(state[0],state[k])),
                            max_dx_shift_mm=max(abs(v['dx_mm']-w['dx_mm']) for v,w in zip(state[0],state[k])),
                            D=D0,over4=int(D0>4),cycles_all_fresh=i,loaded_repeats_fixed_baseline=needed,
                            fixed_limit_D=Dlim if not share else 'unbounded_if_distinct'))
    table(R/'joint_distances.csv',result)
    table(R/'joint_summary.csv',summ)
    table(R/'straight_bottleneck.csv',bottle)
    assert len(result)==2112 and len(summ)==64 and len(bottle)==64

def equal_force_ratio():
    result=[]
    for m,r in source.items():
        for d in (.1,.25):
            eta=d/(2-d)
            k=kappa(r,'section')
            lds=cfg['loads'][:4]
            n=np.array([controlled(r,a) for a in lds])
            assert np.allclose(n*(1-eta)/(1-d),n*(1+eta),atol=1.e-10,rtol=1.e-14)
            for ratio in cfg['ratios']['pilot']+cfg['ratios']['expanded']:
                hi=path(r,0.,ratio,n*(1+eta),k,16,16)[-1]
                lo=path(r,d,ratio,n*(1-eta),k,16,16)[-1]
                for j,ld in enumerate(lds):
                    v=dict(member=m,load=ld,d=d,ratio=ratio,pair='B_BM' if ratio else 'H_M',eta=eta,ref_N=n[j],
                        high_N=n[j]*(1+eta),low_N=n[j]*(1-eta),max_strain=max(hi['peak_path'][j],lo['peak_path'][j]))
                    for c in channels:v[c+'_abs']=abs(hi[c][j]-lo[c][j])
                    result.append(v)
    assert len(result)==352
    table(R/'load_scale_overlap.csv',result)
    max_mm=max(v[c+'_abs'] for v in result for c in channels[:3])
    max_ue=max(v[c+'_abs'] for v in result for c in channels[3:])
    summary=dict(rows=len(result),max_mm=max_mm,max_ue=max_ue,inside=int(sum(v['max_strain']<=.002 for v in result)))
    assert max_mm<1.e-7 and max_ue<1.e-5 and summary['inside']==352
    dump(R/'load_scale_overlap.json',summary)
    print('scale overlap',summary)
def additions():
    joint(load_states()['section'])
    equal_force_ratio()
