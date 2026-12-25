"""Compatibility and algebra checks independent of the two decomposition paths."""
def main():
    previous('effects');previous('diff')
    base={(r['group'],r['g'],r['j'],r['method']):r for r in rows('recovery.csv')}
    pairs=own('switch_cases.csv');assert len(pairs)==13200
    all_cases=set()
    maxerr=0.
    def loss(a,i,d):
        x=Counter({a['member']:float(a['d'] or 0),a['member2']:float(a['d2'] or 0)})
        if i:x[i]-=float(d)
        return math.fsum(abs(t) for t in x.values())
    for r in pairs:
        k=r['group'],r['g'],r['j']
        a,b=base[k+(r['reference'],)],base[k+(r['target'],)]
        assert (k,r['reference'],r['target']) not in all_cases
        all_cases.add((k,r['reference'],r['target']))
        for col,i,x in [('L_AA','ref_id','ref_at_ref'),('L_AB','ref_id','target_at_ref'),
                        ('L_BA','target_id','ref_at_target'),('L_BB','target_id','target_at_target')]:
            near(r[col],loss(a,r[i],r[x]))
        delta=float(b['L1'])-float(a['L1'])
        for u,v in [('amplitude_first','selection_last'),('selection_first','amplitude_last'),('amplitude','selection')]:
            maxerr=max(maxerr,abs(delta-float(r[u])-float(r[v])))
        near(r['L_AA'],a['L1']);near(r['L_BB'],b['L1'])
        near(float(r['delta_H4']),float(b['H4'])-float(a['H4']))
    assert maxerr<1e-12
    chunks=group(own('switch_strata.csv'),'scope reference target axis')
    summary={(r['scope'],r['reference'],r['target']):r for r in own('switch_summary.csv')}
    for key,rr in chunks.items():
        s=summary[key[:3]]
        assert sum(int(q['n']) for q in rr)==int(s['n'])
        for col in ('delta_L1','amplitude','selection','delta_H4'):
            near(math.fsum(float(q[col+'_contribution']) for q in rr),s[col])
    raw={(r['scope'],r['method']):r for r in rows('summary.csv')}
    single=own('fixed_candidate_cases.csv')
    fixed=own('fixed_candidate.csv')
    for r in fixed:
        if r['axis']!='all':continue
        old=raw[r['scope'],r['method']]
        for x in ('L1','n','in_pool','top3','unique'):near(r[x],old[x])
        near(math.fsum(float(r[n]) for n in ('floor','fixed','rerank','miss_extra')),old['L1'])
    for r in single:
        assert bool(r['fixed_estimate'])==bool(int(r['in_pool']))
        assert int(r['eligible'])==(r['cell']=='pool_alarm')
        if r['fixed_estimate']:near(r['fixed_abs_error'],abs(float(r['d'])-float(r['fixed_estimate'])))
    v=[r for r in own('opportunities.csv') if r['scope']=='primary' and r['eligible']=='1']
    assert len(v)==6 and {r['d'] for r in v}=={'0.25'} and len(set(r['g'] for r in v))==5
    assert [r['g'] for r in v if r['design']=='1']==['45']
    export('primary_six.csv',v)
    for r in own('opportunity_summary.csv'):
        if r['scope']!='healthy':
            assert sum(int(r[k]) for k in ('in_and_gate','in_quiet','miss_gate','miss_quiet'))==int(r['n'])
            for m in ('physics5','0a-P5','B11-S5','closed'):assert int(r[m])<=int(r['in_and_gate'])
    for key,v in base.items():
        if v['method']=='physics5' and v['scope'] in ('primary','strong'):
            assert v['issued']==base[key[:3]+('closed',)]['issued']
    costs=rows('matched_cost.csv')
    for (scope,comparator),v in group(costs,'scope comparator').items():
        z={a['branch']:a for a in v}
        assert len({r['matched'] for r in v})==1
        for f in ('median_ms','mean_fe'):assert float(z['physics'][f])<float(z[comparator][f])
    u=own('limit_paths.csv')
    assert len(u)==336 and sum(int(r['new_match']) for r in u)==111
    v=[r for r in u if r['d']=='0.8' and float(r['delta_L1'])>1e-9]
    w=[r for r in v if r['last_status']=='rejected']
    assert len(v)==12 and len(w)==7 and all(float(x['last_delta'])<0 and float(x['old_estimate'])==.8 for x in w)
    assert all(x['last_status']=='rejected' or x['last_step']=='5' for x in v)
    # Note the exact convergence pattern on all 50% cases reaching residual precision.
    successes=[r for r in u if r['d']=='0.5' and r['new_match']=='1']
    assert len(successes)==59 and all(r['last_step']=='4' and r['last_status']=='converged' and r['full_positive_prefix']=='3' for r in successes)
    assert sum(p.stat().st_size for p in W.rglob('*') if p.is_file())<256*1024**2
    dump('crosscheck.json',dict(trajectories=json.loads(here('trace_checks.json')),all_comparisons=len(pairs),
         max_identity_error=maxerr,eligible_primary=len(own("primary_six.csv")),full_budget_80_rejects=len(w),
         fraction_of_80_excess=math.fsum(float(r['delta_L1']) for r in w)/math.fsum(float(r['delta_L1']) for r in v),
         original_pair_checks=json.loads(here('pair_checks.json')),scope='execution_addendum'))
