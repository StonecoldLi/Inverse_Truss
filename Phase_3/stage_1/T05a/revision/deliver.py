"""Explicit data index and controls. Invoked only from the guarded run.py."""
def deliver():
    receipt=json.loads((R/'mapdl_receipt.json').read_bytes())
    for f,h in receipt['input_hashes'].items():
        p=ROOT/f
        if p.name in ('run.py','commercial.py'):p=R/'launch_sources'/(p.name+'.txt')
        assert sha(p)==h
    files=rows(R/'mechanism_quartets.csv')
    joint=rows(R/'joint_summary.csv')
    single=rows(R/'across_quartets.csv')
    results=[];fails=[]
    for k in ['original']+kinds:
        for fam,n in [('actual',320),('controlled',480)]:
            g=[v for v in files if v['model']==k and v['family']==fam]
            assert len(g)==n
            for name in ['increments','with_direct']:
                results.append(dict(scope='fixed',model=k,family=fam,channels=name,n=n,eligible=sum(int(v['valid']) for v in g),
                    separated=sum(int(v[name]) for v in g)))
                if k=='section':
                    b=[v for v in single if v['family']==fam]
                    assert len(b)==n and set(map(key,b))==set(map(key,g))
                    results.append(dict(scope='all_other_grid_amplitudes',model=k,family=fam,channels=name,n=n,
                        eligible=sum(int(v['inside']) for v in b),separated=sum(int(v[name]) for v in b)))
    for loads,ref in dict.fromkeys((v['loads'],v['baseline']) for v in joint):
        for flag in ['0','1']:
            g=[v for v in joint if v['loads']==loads and v['baseline']==ref and v['direct']==flag]
            assert len(g)==4
            results.append(dict(scope='joint_all_grid_'+ref,model='section',family=loads,channels='with_direct' if flag=='1' else 'increments',
                n=80,eligible=80,separated=sum(int(v['quartets_over4']) for v in g)))
    table(R/'results.csv',results)
    for k in kinds:
        for v in rows(R/(k+'_states.csv')):
            if v['inside']=='0' or v['converged']=='0':
                fails.append(dict(model=k,reason='strain_limit' if v['inside']=='0' else 'numerical',member=v['member'],load=v['load'],
                    ratio=v['ratio'],d=v['d'],case='',metric='peak_path',value=v['peak_path'],limit=.002))
    by={v['case']:v for v in fields}
    for v in rows(R/'mapdl_convergence.csv'):
        if v['ok']=='1':continue
        s=by[v['case']]
        rel=v['relative'] and float(v['relative'])>=.01
        fails.append(dict(model='MAPDL',reason='mesh_'+v['from_n']+'_'+v['to_n'],member=v['member'],load=v['load'],ratio=s['ratio'],
            d=s['d'],case=v['case'],metric=v['channel']+('_rel' if rel else '_abs'),value=v['relative'] if rel else v['abs_delta'],limit=.01 if rel else v['limit_abs']))
    table(R/'failures.csv',fails)
    save(R/'split.csv',(P/'split.csv').read_bytes())
    dump(R/'config.json',dict(parent='dev_C2_S1_01',reuse='controlled_only',seed=None,original_hash=sha(P/'manifest.csv'),input_config=cfg,
        mesh_and_step_rechecks=[[8,16],[16,8],[16,16]],native_segments=[32,64,128],native_steps=16,source_snapshot=sha(R/'mapdl_receipt.json'),
        kappa={m:{k:kappa(v,k) for k in kinds} for m,v in source.items()},axes=[1,2],angle_deg=list(range(0,91,15)),
        sd_multiplier=[.5,1,2],hypotheses_per_rod_load=33,oracle_D_threshold=4.,server_scope='development only'))
    by_model=[]
    for k in kinds:
        changes=[v for v in rows(R/'changes.csv') if v['model']==k]
        r=[v for v in rows(R/'mechanism_pairs.csv') if v['model']==k]
        pairs_ok=sum(int(v['valid']) for v in r)
        item=dict(model=k,valid_pairs=pairs_ok,compared_channels=pairs_ok*7,channel_changes=sum(v['pair']!='quartet' and v['channel'] in channels for v in changes),
            increments_changes=sum(v['pair']!='quartet' and v['channel']=='increments' for v in changes),
            with_direct_changes=sum(v['pair']!='quartet' and v['channel']=='with_direct' for v in changes),
            any_quartet_changes=sum(v['pair']=='quartet' for v in changes))
        by_model.append(item)
    table(R/'comparison_units.csv',by_model)
    # For straight H vs M, the exact response interval on a load scale is (N/EA).
    # Worst common force factors shrink D by max(0,1-eta/(d/(2-d))).
    caps=[]
    for v in rows(R/'straight_bottleneck.csv'):
        D0=float(v['D']);d=float(v['d']);overlap=d/(2-d)
        eta=overlap*(1-4/D0) if D0>4 else 0.
        caps.append(dict(member=v['member'],loads=v['loads'],baseline=v['baseline'],d=d,nominal_D=D0,exact_overlap_at=overlap,
            eta_limit_for_D_gt_4=eta,D_at_1pct=D0*max(0,1-.01/overlap),D_at_2pct=D0*max(0,1-.02/overlap)))
    table(R/'force_tolerance.csv',caps)
    print('results',len(results),'exception rows',len(fails),'quads',by_model)
