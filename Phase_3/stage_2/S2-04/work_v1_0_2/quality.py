"""1.0.2 source/denominator/resource checks. Executed only under run.py."""
def case(r):return r['group'],r['g'],r['j']
def key(r):return case(r)+(r['method'],)
def compare_tables(k,allowed=()):
    prior=rows(k);current=decode(here(k))
    assert len(prior)==len(current)
    for a,b in zip(prior,current):
        assert all(a[x]==b[x] for x in a if x not in allowed)
    return current
def resources():
    records=[]
    def item(k,phase,g,r):
        def describe(t):
            assert r[t] and all(b['num_threads']==1 for b in r[t])
            return '|'.join(sorted(b['internal_api'] for b in r[t]))
        records.append(dict(source=k,phase=phase,g=g,before=describe('before'),after=describe('after'),
            peak_process_mib=r['peak_mib'],seconds=r.get('seconds',''),success=int(r.get('success',True))))
    for k in sorted(index):
        if k.startswith('logs/') and k.endswith('/session.json'):
            a=json.loads(old(k));item('1.0.0_parent',a['phase'],a['g'],a)
    for r in rows('profile.csv'):
        a=json.loads(old('artifacts/'+r['stage']+'/g'+r['g']+'/worker.json'))
        assert float(r['peak_worker_mib'])==a['peak_mib']
        item('1.0.0_worker',r['stage'],r['g'],a)
    for n in ['release','quality']:item('1.0.1_post',n,0,json.loads(old('artifacts/'+n+'.json')))
    for g in G:item('1.0.2_worker','cap',g,json.loads(here(f'probe/g{g}/worker.json')))
    for k in ['pilot','trial','seal','compare','release']:item('1.0.2_driver',k,0,json.loads(here('logs/'+k+'.json')))
    table('processes.csv',records)
    stats=Counter((r['source'],r['before'],r['after']) for r in records)
    return [dict(source=k[0],before=k[1],after=k[2],n=n) for k,n in sorted(stats.items())]
def diagnostics(rec):
    by={key(r):r for r in rec}
    assert len(by)==17160
    source=rows('counterexamples.csv')
    counts=[]
    sets=defaultdict(set)
    for r in source:
        input_row=by[key(r)]
        if r['reference']=='healthy':
            l1,h=(float(input_row[n]) for n in ('L1_zero','H4_healthy'))
        else:
            ref=by[case(r)+(r['reference'],)]
            l1,h=float(ref['L1']),float(ref['H4'])
        assert float(input_row['L1'])>l1+1e-9 and float(input_row['H4'])<h-max(1.e-8,1.e-9*h)
        sets[case(r)].add((r['method'],r['reference']))
    for s in ['all','healthy','primary','strong','pair','known']:
        for ref in ('all','zero','healthy','physics1','physics5','closed'):
            v=[r for r in source if (s=='all' or r['scope']==s) and (ref=='all' or r['reference']==ref)]
            counts.append(dict(scope=s,reference=ref,comparisons=len(v),cases=len(set(map(case,v))),graphs=len({r['g'] for r in v})))
    table('counterexample_units.csv',counts)
    table('counterexample_keys.csv',[dict(group=q[0],g=q[1],j=q[2],scope=by[q+('zero',)]['scope'],
          row=by[q+('zero',)]['row'],n=len(v),comparisons='|'.join(x+'-'+y for x,y in sorted(v))) for q,v in sorted(sets.items())])
    assert sum(map(len,sets.values()))==len(source)
    counts2=Counter((r['scope'],r['method'],r['reference']) for r in source)
    recheck=decode(read(R/'counterexample_counts_audit.csv'))
    assert len(recheck)==255
    assert all(int(r['H4_better_L1_worse'])==counts2[r['scope'],r['method'],r['reference']] for r in recheck)
    v=[r for r in rec if r['scope']=='primary' and r['method']=='0a-P5' and int(r['wrong_first'])]
    wrong={case(r)+(r['member_hat'],):r for r in v}
    traces=[r for r in rows('traces.csv') if r['branch']=='0a-P' and r['step']=='1' and case(r)+(r['candidate'],) in wrong]
    assert len(traces)==len(wrong)==24
    table('wrong_first_step.csv',[dict(g=r['g'],j=r['j'],candidate=r['candidate'],status=r['status'],raw=r['raw'],
          d_after=r['after'],d_hat=wrong[case(r)+(r['candidate'],)]['d_hat']) for r in traces])
    pair=[r for r in rec if r['scope']=='pair' and r['in_pool']=='1' and r['method']=='closed']
    assert len(pair)==1
    examples=[dict(**{k:a[k] for k in 'g j row gate pool member member2 p_mc published top3'.split()}) for a in pair]
    strong=[r for r in rows('paired.csv') if r['scope']=='strong' and r['method'] in ('0a-P5','B11-S5') and
            r['reference'] in ('healthy','zero') and r['metric'] in ('L1','H4')]
    assert len(strong)==8 and all((float(z['lo'])>0 if z['metric']=='L1' else float(z['hi'])<0) for z in strong)
    table('strong_pairs.csv',strong)
    return dict(counterexample_rows=len(source),unique_cases=len(sets),wrong_first_step=dict(Counter(r['status'] for r in traces)),
                only_pool_pair=examples,known_weak_rows=sum(int(r['weak']) for r in rec if r['scope']=='known' and r['method']=='closed'))
def main():
    previous('release')
    for k in ['review.md','independent_audit.py','audit_summary.json','diagnostic_ideas_audit.csv',
              'derivative_and_update_audit.csv','multi_rod_coupling_audit.csv','update_replay_audit.csv','counterexample_traces_audit.csv']:
        read(R/k)
    for k in ['plan.md','README.md','reproduction.md','score.py','worker.py','engine.py','quality.py','release.py','submit.py','matched_cost.csv','package.json']:
        old(k)
    # A copy captured before the maintenance entry is kept for future reruns.
    timeline=here('protocol_snapshot.md')
    a=timeline.index(b'## S2-04');b=timeline.index(b'## S2-05',a)
    s=timeline[a:b];l=s.index(b'**2026-12-24');h=s.index(b'**',s.index(b'\n',l))
    pre=timeline[:a]+(s[:l]+s[h:]).replace(b'- [x] ',b'- [ ] ',3)+timeline[b:]
    assert H(pre)==rows('reading.csv')[0]['sha256']
    checks=dict(protocol_before_execution=H(pre),protocol_after_execution=H(timeline),old_pre_entry_verified=True)
    rec=compare_tables('recovery.csv',('hi',))
    for k in ['summary.csv','strata.csv']:compare_tables(k)
    diff=decode(here('endpoint_changes.csv'))
    assert len(diff)==sum(r['hi_raw']!=r['hi'] for r in rec)
    assert all(r['lo']==r['lo_raw'] for r in rec)
    assert all(not r['hi'] or 0<=float(r['lo'])<=float(r['hi'])<=.8 for r in rec)
    assert all((r['d_hat_in_ci']=='')==(r['a0_status']!='nonempty') for r in rec)
    assert all(r['coverage']==r['a0_truth_covered'] for r in rec)
    assert all((r['a0_status']=='empty')==(r['interval_empty']=='1') for r in rec)
    for k in ('lower','upper'):
        v=[r for r in diff if (float(r['old_hi'])<.8)==(k=='lower')]
        checks[k]=dict(rows=len(v),cases=len(set(map(case,v))),previously_fixed=sum(int(r['previous_coverage_fix']) for r in v),
            membership_changes=sum(r['d_hat_in_raw']!=r['d_hat_in_ci'] for r in v))
    checks.update(eligible=sum(r['coverage']!='' for r in rec),eligible_changed=0,interval_changes=len(diff),
                  nonempty=sum(r['a0_status']=='nonempty' for r in rec),published=sum(int(r['published']) for r in rec),
                  empty_cases=len({case(r) for r in rec if r['a0_status']=='empty'}))
    # Interior 1-ULP-near values are not lifted to the cap indiscriminately.
    engine=lib('engine',here('engine.py'))
    for rho in [0.,.412,.78,.99]:
        cap=.8/(1-.8*rho)
        assert engine.a0_interval(0.,1,rho,cap)[0]==0.
        assert engine.a0_interval(cap,1,rho,cap)[1]==.8
        assert engine.a0_interval(-3.,1,rho,cap)==('','')
        assert engine.a0_interval(cap+3.,1,rho,cap)==('','')
    assert engine.a0_interval(0.,(1.959963984540054/.6)**2,0.,.8)[1]<.8
    checks['threads']=resources()
    checks.update(diagnostics(rec))
    assert sum(p.stat().st_size for p in W.rglob('*') if p.is_file())<512*1024**2
    dump('checks.json',checks)
    print(json.dumps(checks,ensure_ascii=False,indent=1))
