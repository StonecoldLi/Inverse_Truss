"""Independent assertions on the published revision. No new predictions or parameter selection."""
def verify_tables():
    def data(name):
        return pd.read_csv(checked(D/(name+'.csv')),dtype={'g':str,'member':str,'member2':str,'top':str,'first':str},keep_default_na=False,low_memory=False,float_precision='round_trip')
    errors=data('tables/errata_check')
    assert len(errors)==72 and errors.changed.sum()==1
    err=errors[errors.changed==1].iloc[0]
    assert (err.condition,err.metric,err.previous,err.cases)==('prop05','raw_top',14,17)
    assert '67、17、5' in outreport.read_text(encoding='utf8')
    c=data('tables/scenario_keys')
    ids=['series','condition','treatment','threshold']
    assert len(c)==100800 and not c.duplicated(ids+['g','row']).any()
    truth={(r['g'],int(r['row'])):set(filter(None,[r['member'],r['member2']])) for r in rows(checked(T/'truth.csv'))}
    valid=[int(bool(truth[g,i]) and truth[g,i]<=set(top.split('|'))) for g,i,top in zip(c.g,c.row,c.top)]
    assert np.array_equal(valid,c.raw_top)
    assert np.array_equal((c.score>c.cut)&(c.tol_ok==1)&(c.failed==0),c.alarm)
    assert np.array_equal(c.raw_top*c.alarm*(1-c.refusal),c.top_hit)
    source=pd.concat([data('tables/transfer'),data('tables/projection')]).set_index(ids+['scope'])
    base={}
    for key,u in c[c.threshold=='recal'].groupby(ids[:3]):
        for f in range(3):
            v=u[(u.scope=='healthy')&(u.fold==(f+1)%3)]
            assert len(v)==120
            base[key+(f,)]=np.partition(v.score.to_numpy(),114)[114]
    for key,u in c.groupby(ids):
        typ,scenario,method,mode=key
        src=('source','geo10',method if typ=='source' else 'A0') if mode=='frozen' else (typ,scenario if mode=='recal' else 'geo10',method)
        assert all(base[src+(f,)]==x for f,x in u[['fold','cut']].drop_duplicates().values)
        fp=u[u.scope=='healthy'].alarm.sum()
        for scope in ('primary','strong','pair'):
            v=u[u.scope==scope]
            m=source.loc[key+(scope,)]
            assert (fp,len(v),v.alarm.sum(),v.top_hit.sum())==(m.fp,m.n,m.alarm,m.top_hit)
    acts=data('tables/trigger_keys')
    assert len(acts)==32400
    original=pd.read_csv(checked(T/'action/run01/cases.csv'),dtype={'g':str,'top':str},keep_default_na=False,float_precision='round_trip').set_index(['arm','g','row'])
    h=original.loc['base']
    for r in data('tables/trigger_cuts').itertuples():
        f=r.eval_fold
        mask=acts.arm.eq(r.arm)&acts.rule.eq(r.rule)&acts.fold.eq(f)
        v=acts[mask].set_index(['g','row'])
        assert len(v)==400
        gate=4 if r.rule=='original' else sorted(h[(h.fold==(f+2)%3)&(h.scope=='healthy')].score)[{'q85':101,'q90':107}[r.rule]]
        assert gate==r.gate
        take=(h.score>gate)&(h.trigger==1)
        a=original.loc[r.arm].reindex(h.index)
        score=h.score.where(~take,a.score)
        ranking=h.top.where(~take,a.top)
        cut=sorted(score[(h.fold==(f+1)%3)&(h.scope=='healthy')])[114]
        assert cut==r.cut and (v.cut==cut).all()
        assert np.array_equal(score.loc[v.index],v.score) and np.array_equal(take.loc[v.index],v.read_add)
        assert np.array_equal(ranking.loc[v.index],v.top)
        assert np.array_equal((v.score>cut)&(v.tol_ok==1),v.alarm)
        assert all(bool(o)==bool(a0 and truth[g,i] and truth[g,i]<=set(top.split('|'))) for (g,i),a0,top,o in zip(v.index,v.alarm,v.top,v.top_hit))
    summary=data('tables/trigger_summary')
    for row in summary.itertuples():
        v=acts[(acts.arm==row.arm)&(acts.rule==row.rule)]
        hh=v[v.scope=='healthy'];dd=v[v.scope==row.scope]
        assert (hh.alarm.sum(),dd.top_hit.sum(),hh.read_add.sum(),dd.read_add.sum())==(row.fp,row.top_hit,row.health_add,row.damage_add)
    tests=data('interface/run02/tests');matches=data('interface/run02/matches')
    assert tests.passed.sum()==len(tests)==59 and matches.n.sum()==51600 and not matches.changed.sum() and not matches.order.sum()
    inv=data('strain/run02/invariance')
    assert len(inv)==150 and (inv.points==inv.identical).all()
    st=data('strain/run02/cases')
    assert len(st)==2400 and st.failed.sum()==0
    for label,arm in st.groupby('condition'):
        for f in range(3):
            cut=sorted(arm[(arm.fold==(f+1)%3)&(arm.scope=='healthy')].score)[114]
            assert (arm[arm.fold==f].cut==cut).all()
        values=(arm[arm.scope=='healthy'].alarm.sum(),arm[arm.scope=='primary'].top_hit.sum(),arm[arm.scope=='strong'].top_hit.sum())
        assert values=={'energy':(16,17,103),'strain':(17,13,95)}[label]
    s=data('intervals/scored');assert len(s)==30960
    hp=data('intervals/paired')
    for row in hp.itertuples():
        sub=s[(s.suite==row.suite)&(s.arm==row.arm)]
        sub=sub[sub.d==int(row.level[1:])/100] if row.level.startswith('d') else sub[sub.scope==row.level]
        assert (len(sub),sub.valid.sum(),sub.et.astype(int).sum(),sub.hpd.astype(int).sum())==(row.n,row.valid,row.et_inside,row.hpd_inside)
    return dict(scenario_cases=len(c),trigger_cases=len(acts),strain_cases=len(st),interval_pairs=len(hp),interface_replays=int(matches.n.sum()))
