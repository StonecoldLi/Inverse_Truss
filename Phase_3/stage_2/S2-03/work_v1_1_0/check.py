"""Post-score numerical and evidence crosschecks only."""
def ndraw():
    known={}; seen=set(); rates=defaultdict(list)
    for a,b in zip(rows(bound('freeze','cuts.csv')),rows(bound('freeze','null_check.csv'))):
        assert all(a[k]==b[k] for k in ('g','cfg','ref','model_id','cut','signature'))
        rates[b['cfg']].append(float(b['rate_fp']))
        model=a['model_id']
        if model in known:
            assert known[model]==(a['path'],b['path'],a['seed'],b['seed'])
            continue
        known[model]=(a['path'],b['path'],a['seed'],b['seed'])
        for i,v in enumerate([a,b],1):
            p=ROOT/v['path']
            if p.is_relative_to(B):base(p.relative_to(B).as_posix())
            assert p.is_relative_to(B) or p.is_relative_to(W)
            arrays0=arrays(pin(p,v['sha256']))
            s=arrays0['score']
            assert v['seed'] not in seen
            seen.add(v['seed'])
            assert list(map(int,v['seed'].split('|')))==[2026122301,i,2,0,*struct.unpack('<IIII',bytes.fromhex(model[:32]))]
            if i==1:ref=np.sort(s)
            assert len(s)==[0,9999,10000][i] and ref[9499]==float(a['cut'])
            al=(s>ref[9499])&arrays0['improved']
            assert np.array_equal(al,(10000-ref.searchsorted(s)<=500)&arrays0['improved'])
            assert int(al.sum())==int(v['alarms']) and np.array_equal(al,arrays0['alarm'])
            assert np.array_equal(al&(arrays0['first_n']>3),arrays0['refusal'])
    assert len(rates)==21 and all(len(x)==30 for x in rates.values())
    table(W/'null_summary.csv',[dict(cfg=n,n=300000,alarms=round(sum(a)*10000),rate=sum(a)/30,
            min_graph=min(a),max_graph=max(a),se_conditional=math.sqrt(sum(x*(1-x) for x in a)*10000)/300000)
                  for n,a in rates.items()])
    return len(known)
def diagnostics():
    audit=rows(pin(REV/'diagnostic_reopt_and_repeat.csv'))
    cost={(v['g'],v['cfg']):v for v in rows(bound('score','cost.csv'))}
    match=[]
    for r in audit:
        for name,j,code in [('fixed10_axis_reseat','J_ax_reopt_fix','ax_fix_reopt'),('fixed10_pool_reopt','J_pool_reopt_fix','pool_fix_reopt'),
                ('equal10_axis_reseat','J_ax_reopt_eq','ax_eq_reopt'),('equal10_pool_reopt','J_pool_reopt_eq',''),
                ('fixed10_z_reopt','J_z_fix_reopt',''),('equal10_z_reopt','J_z_eq',''),
                ('main10_z_rep3','J_zrep3_main',''),('equal10_z_rep3','J_zrep3_eq',''),('fixed10_z_rep3','J_zrep3_fix','')]:
            v=cost[r['g'],name]
            match.append(dict(g=r['g'],cfg=name,J_ours=v['gain_at_noise'],J_review=r[j],gap=float(v['gain_at_noise'])-float(r[j]),
                        axes_equal=int(all(int(v[k])==int(r[code+'_'+k]) for k in 'XYZ')) if code else ''))
    assert len(match)==270
    table(W/'review_design_check.csv',match)
    return dict(max_gain_gap=max(abs(q['gap']) for q in match),axis_count_diff=sum(q['axes_equal']==0 for q in match))
def mirror():
    reg='registry/38.npz'
    h=next(v['sha256'] for v in rows(pin(R/'manifest.csv',pins[R])) if v.get('file',v.get('path'))==reg)
    x=sources.read_registry(pin(R/reg,h))
    op=arrays(base('artifacts/design/g38/operator.npz'))
    frames=arrays(pin(B/'artifacts/generate/g38/frames.npz',original['artifacts/generate/g38/frames.npz']))
    label=next(v for v in rows(base('labels.csv')) if v['g']=='38' and v['row']=='6')
    assert label['member']=='864' and float(label['d'])==.25
    j=int(label['j'])
    ids=list(map(str,x['member_ids']))
    ix,im=ids.index('864'),ids.index('847')
    c=x['xyz_m'][x['connectivity'][ix]]*np.array([1.,-1.,1.])
    cm=x['xyz_m'][x['connectivity'][im]]
    mismatch=min(np.max(abs(c-cm)),np.max(abs(c-cm[::-1])))
    assert mismatch<1e-6
    compare={r['cfg']:r for r in rows(pin(REV/'mirror_counterexample_g38.csv'))}
    targets=set(compare)|{'fixed10_axis_reseat','fixed10_axis_reopt','fixed10_z_reopt','fixed10_pool_reopt','main10_pool_tri'}
    z={}
    for p in (base('submitted.csv'),bound('resolve','submitted.csv')):
        for v in rows(p):
            if v['g']=='38' and int(v['j'])==j and v['cfg'] in targets:z[v['cfg']]=v
    slots=defaultdict(list)
    for p in (base('layout.csv'),bound('score','layout.csv')):
        with p.open(encoding='utf-8',newline='') as f:
            for v in csv.DictReader(f):
                if v['g']=='38' and v['cfg'] in targets:
                    slots[v['cfg']].append((int(v['input_rank']),int(v['slot0']),float(v['sigma_C06_mm']),float(v['sigma_WX_mm'])))
    out0=[]
    for name,seq in slots.items():
        take=np.asarray(sorted(seq))
        idx=take[:,1].astype(int); sd=take[:,2:]
        m=len(ids)
        U=(op['G'][:,idx,None]*op['N'][:,None,:]/np.sqrt(2.*sd**2)).reshape(m,-1)
        y=((frames['signal'][j,idx]+frames['eta'][j,idx]*sd)/np.sqrt(2.*sd**2)).ravel()
        coef=.25/(1.-.25*x['rho'][ix])
        template=coef*U[ix]
        norm=np.linalg.norm(U,axis=1)
        cos=float((U[im]@U[ix])/(norm[ix]*norm[im]))
        norm2=norm**2
        def residuals(vec):
            a=np.divide(U@vec,norm2,out=np.zeros(m),where=norm2>1.e-15)
            c=np.clip(a,0,.8/(1.-.8*x['rho']))
            return np.linalg.norm(vec-c[:,None]*U,axis=1)
        distances=residuals(template)
        distances[ix]=np.inf
        yloss=residuals(y)
        best=ids[yloss.argmin()]
        obs=z[name]
        if obs['first']:assert best==obs['first']
        assert abs(max(0.,y@y-yloss.min()**2)-float(obs['score']))<1.e-7
        if name in compare:
            other=compare[name]
            assert abs(cos-float(other['cos_mirror']))<.00001 and obs['first']==other['first']
        out0.append(dict(g=38,case=6,member=864,mirror=847,cfg=name,geometry_error_m=mismatch,D0=np.linalg.norm(template),
                cos_mirror=cos,mirror_distance=distances[im],closest=ids[distances.argmin()],min_distance=min(distances),
                fitted_best=best,observed_mirror_rank=1+int((yloss<yloss[im]).sum()),alarm=obs['alarm'],score=obs['score'],
                cut=obs['cut'],pre=obs['pre'],first=obs['first']))
    assert len(out0)==len(targets)
    table(W/'mirror_check.csv',out0)
def validate_pairs():
    pts=defaultdict(lambda:np.zeros((30,12),dtype=int))
    keys=defaultdict(list)
    for v in rows(base('labels.csv')):
        if v['scope']=='primary':keys[v['g']].append(int(v['row']))
    assert len(keys)==30 and all(len(q)==12 for q in keys.values())
    for p in [base('scored.csv'),bound('score','scored.csv')]:
        for v in rows(p):
            if v['scope']=='primary':
                pts[v['cfg']][int(v['g'])-25,keys[v['g']].index(int(v['case']))]=int(v['top_hit'])
    assert len(pts)==78
    draws=np.random.Generator(np.random.PCG64(2026122504)).integers(30,size=(10000,30))
    pairs=rows(bound('report','primary_pairs.csv'))
    for v in pairs:
        d=pts[v['A']]-pts[v['B']]
        assert (d>0).sum()==int(v['added']) and (d<0).sum()==int(v['lost'])
        q=np.percentile(d.sum(axis=1)[draws].sum(axis=1)/3.6,[2.5,97.5])
        assert max(abs(q-np.array([float(v['lo_pp']),float(v['hi_pp'])])))<5.1e-6
    assert len(pairs)==51
    weak=[]
    for p in (base('grid.csv'),bound('report','grid.csv')):
        for r in rows(p):
            if r['level']=='force_bin' and r['value']=='lt1kN' and r['scope']=='primary' and r['cfg'] not in {v['cfg'] for v in weak}:
                weak.append({t:r[t] for t in ('cfg','parents','n','pre_hit','alarm','top_hit','unique_hit','mean_l1','constant_zero')})
    assert len(weak)==78 and all(v['n']=='40' for v in weak)
    table(W/'weak_primary.csv',weak)
def main():
    pin(REV/'review.md',rules['review'])
    pin(REV/'independent_audit.py')
    pin(REV/'audit_summary.json')
    pin(S/'S2-01/key/decision.md')
    for f in ('pilot','cal10','calx','submit','freeze','resolve','score','report'):
        for i in ([35,44,53] if f=='pilot' else G if f in ('cal10','calx','submit') else [0]):
            confirm(f,i)
    models=ndraw()
    diag=diagnostics()
    mirror()
    validate_pairs()
    c=rows(W/'cost.csv')
    info0=[]
    for n in sorted({q['cfg'] for q in c}):
        group=[q for q in c if q['cfg']==n]
        assert len(group)==30
        info0.append(dict(cfg=n,graphs=len(group),**{t:sum(int(q[t]) for q in group) for t in
            ('X','Y','Z','components','stations','support_horizontal_channels','support_horizontal_stations','scalars')},
            frames=group[0]['frames'],mean_J=np.mean([float(q['gain_at_noise']) for q in group]),
            fresh=sum(q['alias']=='0' for q in group),reuse_original=sum(q['source']=='1.0.0' for q in group)))
    table(W/'budgets.csv',info0)
    dump(W/'validation.json',dict(version=V,passed=True,distinct_models=models,comparison_rechecks=51,
         observations=25200,**diag,admission='execution checks only'))
