"""Post-submission evaluation. Inputs and outputs bound by run.py receipts."""
def groupkey(r):return int(r['g']),int(r['j'])
def subset(lab):
    if lab['scope']!='single':return lab['scope']
    d=float(lab['d'])
    return 'primary' if d in (.10,.25) else 'strong' if d in (.5,.8) else 'off_grid'
def levels(g,graphs):
    yield 'all','all'
    yield 'graph',str(g)
    for k in ('family','scale'):yield k,graphs[g][k]
    if g!=35:yield 'sensitivity','exclude_g35'
    if int(graphs[g]['design'])==0:yield 'sensitivity','exclude_design'
def test(v,lab):
    true={lab['member'],lab['member2']}-{''}
    sent=set(v['candidates'].split('|'))-{''}
    assert len(sent)<=3
    al=int(v['alarm'])
    return dict(alarm=al,top=int(al and bool(true) and true<=sent),first=int(true=={v['first']}),
                wrong=len(sent-true),refusal=int(v['refusal']),failed=1-int(v['applicable']))
def compare(lab,orig,graphs):
    order=rows(pin(here/'order.csv'))
    for r in order:
        ref=orig[groupkey(r)+(r['method'],r['kind'])]
        assert r['output_sha']==r['reverse_sha']
        assert all(r[k]==ref[k] for k in ('input_sha','applicable','alarm','refusal','failure','score','p_mc','first','candidates'))
    sp=rows(pin(here/'spatial.csv'))
    neg=rows(pin(here/'baseline.csv'))
    aux=rows(pin(here/'diagnostic.csv'))
    assert len(order)==2160 and len(sp)==15660 and len(neg)==len(aux)==len(lab)==5220
    assert Counter(groupkey(r) for r in sp)=={k:3 for k in lab}
    assert set(map(groupkey,neg))==set(map(groupkey,aux))==set(lab)
    diag={groupkey(r):r for r in aux}
    fail=[r for r in sp+neg if r['failure'] or not int(r['applicable'])]
    table('failures.csv',fail,list(sp[0]))
    bins=defaultdict(Counter)
    checks=defaultdict(Counter)
    checkms=defaultdict(list)
    for r in neg:
        k=groupkey(r)
        g=k[0]
        scope=subset(lab[k])
        for lev,val in levels(g,graphs):
            for s in (['all',scope] if scope=='healthy' else ['all',scope,'damaged']):
                a=checks[lev,val,s]
                a['n']+=1
                a['z0_alarm']+=int(r['alarm'])
                a['z0_failed']+=1-int(r['applicable'])
                a['z0_refusal']+=int(r['refusal'])
                d=diag[k]
                for scenario in ('clean','uniform','spatial'):
                    a['flag_'+scenario]+=int(float(d[scenario])>float(d['cut']))
        checkms['baseline'].append(float(r['ms']))
    out=[]
    for (lev,val,s),a in checks.items():
        out.append(dict(level=lev,value=val,scope=s,**a,z0_rate=a['z0_alarm']/a['n']))
    table('control_summary.csv',out)
    paired_gap=0.
    drift=0
    for r in sp:
        k=groupkey(r)
        m=r['method']
        g=k[0]
        t=lab[k]
        checkms[m].append(float(r['ms']))
        c=orig[k+(m,'clean')]
        b=orig[k+(m,'bias')]
        if m=='paired' and r['score']:
            paired_gap=max(paired_gap,abs(float(c['score'])-float(r['score'])))
            drift+=int(c['candidates']!=r['candidates'])
        results={s:test(v,t) for s,v in [('clean',c),('uniform',b),('spatial',r)]}
        diag_flag=float(diag[k]['spatial'])>float(diag[k]['cut'])
        for lev,val in levels(g,graphs):
            a=bins[lev,val,subset(t),m]
            a['n']+=1
            for cond,res in results.items():
                for field,n in res.items():a[cond+'_'+field]+=n
            for what in ('alarm','top'):
                delta=results['spatial'][what]-results['clean'][what]
                a[what+'_added']+=int(delta>0)
                a[what+'_lost']+=int(delta<0)
            a['flagged']+=int(diag_flag)
            a['alarm_unflagged']+=int(not diag_flag and results['spatial']['alarm'])
            a['alarm_flips']+=int(c['alarm']!=r['alarm'])
            a['list_flips']+=int(c['candidates']!=r['candidates'])
    out=[]
    for (lev,val,s,m),a in bins.items():
        if lev=='all':assert a['n']==dict(healthy=1080,primary=1080,strong=1080,off_grid=1620,pair=360)[s]
        for field in ('alarm','top'):
            assert a['spatial_'+field]-a['clean_'+field]==a[field+'_added']-a[field+'_lost']
        out.append(dict(level=lev,value=val,scope=s,method=m,**a))
    table('spatial_summary.csv',out)
    table('timing.csv',[dict(task=k,n=len(v),median_ms=np.median(v),p95_ms=np.quantile(v,.95)) for k,v in checkms.items()])
    return dict(order_matched=len(order),spatial=len(sp),baseline=len(neg),failures=len(fail),max_paired_gap=paired_gap,
                list_changes_paired=drift,negative_controls_scored=True)
def grade35(lab,orig):
    target=[k for k,t in lab.items() if t['scope']=='single' and float(t['d'])==.35]
    assert len(target)==540
    out=[]
    for g in groups:
        sp,_=specs(g)
        spec=sp['mix']
        obs=archive(source(f'observations/g{g}.npz'))['mix_delta']
        for k in [k for k in target if k[0]==g]:
            t=lab[k]
            choices={m:orig[k+(m,'clean')] for m in mix}
            common=all(v['first']==t['member'] for v in choices.values())
            for m,v in choices.items():
                if v['first']!=t['member']:continue
                i=spec['ids'].index(v['first'])
                lo,hi=json.loads(v['interval'])
                point=lo==hi
                mass=''
                if m=='Class4':
                    # Re-express the original selected member likelihood only. No search.
                    d=np.array([.1,.25,.5,.8])
                    c=d/(1-spec['rho'][i]*d)
                    residual=obs[k[1]][None,:]-c[:,None]*spec['T'][i]
                    ell=-.5*(residual**2/spec['cov'].diagonal()).sum(axis=1)
                    w=np.exp(ell-ell.max())
                    w/=w.sum()
                    assert abs(float(w@d)-float(v['estimate']))<1e-11
                    assert [lo,hi]==d[np.searchsorted(w.cumsum(),[.025,.975])].tolist()
                    if point:mass=float(w[d==lo][0])
                out.append(dict(g=g,j=k[1],rep=t['rep'],member=v['first'],method=m,common=int(common),estimate=float(v['estimate']),
                              error=abs(float(v['estimate'])-.35),lo=lo,hi=hi,covered=int(lo<=.35<=hi),point=int(point),point_mass=mass))
    table('d35_cases.csv',out)
    summary=[]
    for mode in ['own','common']:
        for m in mix:
            a=[r for r in out if r['method']==m and (mode=='own' or r['common'])]
            zero=[r for r in a if r['point']]
            w=[r['point_mass'] for r in zero if r['point_mass']!='']
            summary.append(dict(subset=mode,method=m,n=len(a),graphs=len({r['g'] for r in a}),
                                mae=np.mean([r['error'] for r in a]),covered=sum(r['covered'] for r in a),
                                point=len(zero),point25=sum(r['lo']==.25 for r in zero),point50=sum(r['lo']==.50 for r in zero),
                                minimum_mass=min(w) if w else '',mass_above_975=sum(v>.975 for v in w) if w else ''))
    table('d35_summary.csv',summary)
def main():
    submission=data(pin(here/'submission.json'))
    for name,h in submission['hashes'].items():pin(root/name,h)
    assert data(here/'submit_receipt.json')['at']>=submission['at']
    for f in ('review.md','audit_summary.json','independent_audit.py','anti_leakage_probes.csv','case_traces.csv',
              'variance_by_graph.csv','recompute_min_max_cuts.csv','headline_recompute.csv'):
        pin(review/f,'68837c9ff0337e61bc057dd170ca2dadc91a213c94a4f06234a26d5723c5189d' if f=='review.md' else None)
    for f in ('README.md','reproduction.md','nominal.py','simulation.py','summaries.py','package.py','headline.csv',
              'score_status.json','off_grid.csv','reference.csv','severity.csv','null_summary.csv','cost.csv'):source(f)
    graphs={int(r['g']):r for r in rows(source('graphs.csv'))}
    lab={groupkey(v):v for v in rows(source('evaluation/labels.csv'))}
    orig={groupkey(r)+(r['method'],r['scenario']):r for r in rows(source('submitted.csv'))}
    assert len(lab)==5220 and len(orig)==46980
    outcome=compare(lab,orig,graphs)
    grade35(lab,orig)
    meta=measure()
    dump("validation.json",dict(at=stamp(),**outcome,**meta))
    print(outcome)
