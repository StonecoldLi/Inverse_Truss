"""Post-score executor checks, checklist delta and evidence index. Never refit using evaluation."""
def changed():
    pinned('checklist_v1.12.md',old)
    b=Path('checklist_v1.12.md').read_bytes()
    lines=b.splitlines(keepends=True)
    assert b'T04-B' in lines[158]
    for n in (161,164):
        assert lines[n-1].startswith(b'- [ ] ')
        lines[n-1]=lines[n-1].replace(b'- [ ] ',b'- [x] ',1)
    after=b''.join(lines)
    diff=[j for j,(x,y) in enumerate(zip(b,after)) if x!=y]
    assert len(after)==len(b) and len(diff)==2
    return after,dict(before=old,after=hashlib.sha256(after).hexdigest(),lines=[161,164],byte_offsets=diff,unchecked=[162,163])
def test_policy():
    m=data('fold0.json')
    cut=m['cuts']['geo10']
    inp=features(next(rows('oof.csv')))
    inp.update(score=cut+1,group_n=1,first='1',top='1|2|3',candidates=4,failed=0,tol_ok=1,logit_in=1.)
    actual=[]
    def test(name,ok):
        assert ok,name
        actual.append(dict(test=name,passed=1))
    for k in ['truth','member','d','fold','condition','g','row','D0','S_half','health_state','raw_top','weak']:
        try:predict_one(dict(inp,**{k:0}),m,cut)
        except ValueError:test('reject_'+k,True)
        else:raise AssertionError(k)
    for k,v in [('logit_d',np.nan),('score',np.inf),('top','1|2|3|4'),('top','1|1'),('logit_in',np.nan),('tol_ok',-1)]:
        try:predict_one(dict(inp,**{k:v}),m,cut)
        except ValueError:test('invalid_'+k+'_'+str(v),True)
        else:raise AssertionError(k)
    for name,patch,q,expected in [
        ('equal_score',{'score':cut},.5,(0,0,0,0)),
        ('one_ulp_above',{'score':np.nextafter(cut,np.inf)},.5,(1,0,1,1)),
        ('equal_q',{},.05,(1,0,1,1)),
        ('low_q_keeps_alarm',{},.049,(1,1,0,0)),
        ('no_improvement',{'tol_ok':0},.5,(0,0,0,0)),
        ('failed',{'failed':1},.5,(0,0,0,0)),
        ('first_tie',{'group_n':2,'first':''},.5,(1,0,1,0)),
        ('over_budget_tie',{'group_n':4,'top':'','first':''},.5,(1,1,0,0)),
        ('no_solution',{'group_n':0,'tol_ok':0,'top':'','first':''},0,(0,1,0,0))]:
        z=decision({**inp,**patch},cut,q,.05)
        test(name,tuple(z[k] for k in ('alarm','refusal','emit','issued'))==expected)
    for n,top,first,q in [(4,'','',0.),(3,'1|2|3','1',1.)]:
        z=predict_one(dict(inp,top=top,first=first,logit_in='',candidates=n),m,cut)
        test('boundary_'+str(q),z['raw_in']==z['cal_in']==q and z['cal_out_given_d']==1-q)
    z=predict_one(inp,m,cut+2)
    test('threshold_only',z['alarm']==1 and z['matched_alarm']==0 and z['actions']==z['extra_reads']==z['trigger']==0)
    table('policy_tests.csv',actual)
    return len(actual)
def semantics(p):
    h=hashlib.sha256()
    for r in rows(p):
        h.update((json.dumps({k:v for k,v in r.items() if k not in ('ms','prob_ms')},sort_keys=True,separators=(',',':'))+'\n').encode())
    return h.hexdigest()
def section(r,s):
    if s.startswith('d'):return r['scope'] in ('primary','strong') and round(100*float(r['d']))==int(s[1:])
    return r['scope']==s
def check_probabilities(allrows):
    # Compute the six events directly from the two masses and labels for each scenario.
    # All-candidate events for the full search are either D itself or structural zeros.
    reference={(r['scope'],r['event']):r for r in rows('reliability/brier.csv')}
    tab=[]
    for c in conds:
        q=[r for r in allrows if r['condition']==c and r['scope']!='pair']
        for s in ['primary','strong','d10','d25','d50','d80']:
            sub=[r for r in q if r['scope']=='healthy' or section(r,s)]
            d=np.array([int(r['scope']!='healthy') for r in sub])
            i=np.array([int(r['member'] in ids(r['top']) and r['scope']!='healthy') for r in sub])
            assert d.sum() in (180,360) and len(sub)-d.sum()==360
            for name,mask,y,field in [
                ('damage',np.ones(len(sub),bool),d,'d'),('in_joint',d>=0,i,'joint_in'),('out_joint',d>=0,d-i,'joint_out'),
                ('in_given_damage',d==1,i,'in'),('out_given_damage',d==1,d-i,'out_given_d'),
                ('damage_restricted',(d-i)==0,i,'restricted')]:
                t=dict(condition=c,scope=s,event=name,n=int(mask.sum()),positive=int(y[mask].sum()))
                for pref in ['raw_','cal_']:
                    v=np.array([float(r[pref+field]) for r in sub])[mask]
                    assert np.isfinite(v).all() and min(v)>=0 and max(v)<=1
                    t[pref+'mean']=float(np.mean(v))
                    t[pref+'brier']=float(np.mean(np.square(v-y[mask])))
                if c=='geo10':
                    for k in ['n','positive','raw_mean','cal_mean','raw_brier','cal_brier']:
                        assert abs(t[k]-float(reference[s,name][k]))<1e-12,(s,name,k)
                tab.append(t)
    table('probability_by_condition.csv',tab)
    assert len(reference)==36 and len(tab)==216
    assert len(list(rows('reliability/bins.csv')))==720 and not list(rows('reliability/failures.csv'))
    return len(tab)
def validate():
    after,delta=changed()
    assert sha(todo) in [old,delta['after']]
    cfg=data('config.json')
    fr=data('freeze.json')
    for src in (cfg['sources'],fr['sha256'],data('routes.json')['routes'],data('routes.json')['origin']):
        for p,h in src.items():pinned(p,h)
    for p,h in [('freeze.json',data('predicted.json')['freeze']),('oof.csv',data('predicted.json')['oof']),
                ('predicted.json',data('score.json')['predicted']),('cases.csv',data('score.json')['cases_sha256'])]:pinned(p,h)
    t={key(r):r for r in rows(T/'truth.csv')}
    oof={triple(r):r for r in rows('oof.csv')}
    cases=list(rows('cases.csv'))
    full={(g,j,c) for g,j in t for c in conds}
    assert len(cases)==len(oof)==len(full)==7200 and full==set(oof)==set(triple(r) for r in cases)
    assert not set(next(iter(oof.values())))&{'member','member2','d','d2','scope','weak','design','role','family','scale','raw_top','hit'}
    source={triple(r):r for r in rows('raw/features.csv')}
    assert full==set(source)
    assert not list(rows('failures.csv'))
    assert len(list(rows('lineage/selection_history.csv')))==63
    assert data('raw/partition.json')['passed']==12
    for name in ['main','bias']:
        negative=list(rows('raw/'+name+'_negative.csv'))
        assert len(negative)==390 and all(int(r['rejected']) for r in negative)
    ref={(x['fold'],x['condition']):x for x in rows('raw/verified_cuts.csv')}
    kkt=[]
    for f,m in enumerate(fr['models']):
        a=cfg['folds'][str(f)]
        assert len(set(a['fit']+a['health']+a['evaluate']))==30 and all(len(v)==10 for v in a.values())
        batch=list(rows(f'routing/f{f}/fit.csv'))
        h=list(rows(f'health{f}.csv'))
        assert len(batch)==240 and len(h)==720
        assert {key(r) for r in batch}=={key(r) for r in t.values() if int(r['fold'])==(f+2)%3 and r['scope'] in ('primary','healthy')}
        for r in batch:
            z=source[key(r)+('geo10',)]
            assert (r['logit_in'],r['logit_d'])==(z['logit_in'],z['logit_d'])
            assert int(r['in_list'])==int(t[key(r)]['member'] in ids(z['top'])) and int(r['target'])==int(t[key(r)]['scope']=='primary')
        q=[r for r in batch if int(r['target'])]
        for param,subset,feature,label in [('p',batch,'logit_d','target'),('q',q,'logit_in','in_list')]:
            coeff=m[param]
            x=np.array([float(r[feature]) for r in subset])
            v=expit(coeff['a']*x+coeff['b'])
            diff=v-np.array([int(r[label]) for r in subset])
            err=max(abs(diff@x+coeff['a']-1),abs(sum(diff)+coeff['b']))
            assert coeff['a']>0 and err<1e-5
            kkt.append(float(err))
        assert len(v)==120 and sorted(v)[5]==m['q_cut']
        for c in conds:
            a=[r for r in h if r['condition']==c]
            assert len(a)==120 and all(t[key(r)]['scope']=='healthy' and int(t[key(r)]['fold'])==(f+1)%3 and source[triple(r)]['score']==r['score'] for r in a)
            cut=sorted(float(r['score']) for r in a)[114]
            assert cut==m['cuts'][c]==float(ref[str(f),c]['cut'])
            assert {r['g']+'r'+r['row'] for r in a}==ids(ref[str(f),c]['keys'])
            for r in a:
                z=predict_one(features(source[triple(r)]),m,cut)
                assert all(str(v)==r[k] for k,v in z.items())

    for r in cases:
        q=t[key(r)]
        assert all(r[k]==v for k,v in q.items())
        for base in [source[triple(r)],oof[triple(r)]]:assert all(r[k]==v for k,v in base.items())
        assert not any(int(r[k]) for k in ('failed','extra_reads','trigger','actions'))
        m=fr['models'][int(r['fold'])]
        assert all(str(v)==r[k] for k,v in predict_one(features(r),m,m['cuts'][r['condition']]).items())
        truth={q['member'],q['member2']}-{''}
        assert int(r['raw_top'])==int(bool(truth) and truth<=ids(r['top']))
        for pref in ['raw_','cal_']:
            p=float(r[pref+'d'])
            assert abs(p-float(r[pref+'joint_in'])-float(r[pref+'joint_out']))<1e-14
            assert float(r[pref+'search_joint_out'])==float(r[pref+'search_out_given_d'])==0 and float(r[pref+'search_in'])==p
        for pref,c in [('','geo10'),('matched_',r['condition'])]:
            alarm=float(r['score'])>m['cuts'][c] and int(r['tol_ok'])==1
            assert int(r[pref+'alarm'])==alarm
            assert int(r['group_n'])==1 and len(ids(r['top']))==3
            reject=alarm and float(r['cal_in'])<m['q_cut']
            assert int(r[pref+'refusal'])==reject
            show=alarm and not reject
            assert int(r[pref+'top_hit'])==int(show and int(r['raw_top']))
            ok=show and {r['first']}==truth
            assert int(r[pref+'hit'])==ok
            if len(truth)==1:
                inside=ok and float(r['lo'])<=float(r['d'])<=float(r['hi'])
                assert int(r[pref+'covered'])==inside and int(r['actual_screen_miss'])==0
    for z in rows('results.csv'):
        sub=[r for r in cases if r['condition']==z['condition'] and section(r,z['scope'])]
        pref='' if z['policy']=='frozen' else 'matched_'
        assert len(sub)==int(z['n'])
        for k in ('alarm','miss_alarm','refusal','issued','top_hit','hit','covered','recovered','extra','wrong'):
            if z[k]!='':assert int(z[k])==sum(int(r[pref+k]) for r in sub)
        assert abs(float(z['l1_mean'])-np.mean([float(r[pref+'l1']) for r in sub]))<1e-12
    assert len([r for r in cases if r['alarm']!=r['matched_alarm']])==len(list(rows('flips.csv')))
    # Confirm access ordering and role-specific input paths from recorded application jobs.
    steps=[]
    for row in rows('timing.csv'):
        job=row['job']
        log=data(row['source'])
        if job.startswith('raw/'):
            assert not log['denied']
            continue
        assert log['status']=='ok' and log['blocked']==0
        assert all(p['num_threads']==1 for p in log['threads'])
        path=Path(row['source']).with_suffix('.csv')
        pinned(path,log['events_sha'])
        opened={a['path'] for a in rows(path) if a['mode']=='r'}
        routed_files={a for a in opened if a.startswith('routing/')}
        if job.startswith('fit_') or job=='predict':
            expected={f'routing/f{job[-1]}/{a}.csv' for a in ('fit','health')} if job!='predict' else {f'routing/f{i}/evaluate.csv' for i in range(3)}
            assert routed_files==expected and not any(k.startswith('../') or k.endswith(('truth.csv','cases.csv')) for k in opened)
        steps.append(log['started'])
    assert steps==sorted(steps)
    report=dict(rows=len(cases),unique=len(full),healthy_threshold_records=2160,cuts=18,folds=3,fit_gradient_max=max(kkt),
                event_checks=check_probabilities(cases),boundary_checks=test_policy(),failed=0,raw_negative=780,
                first_runs_in_order=steps,scientific_sha256_excluding_timing={p:semantics(p) for p in ('raw/features.csv','oof.csv','cases.csv')},
                verified=digest(['results.csv','paired.csv','strata.csv','flips.csv','score.json','freeze.json','report.py','verify.py',
                                 'reliability/brier.csv','reliability/index.html','lineage/dev.csv','policy_tests.csv','probability_by_condition.csv']))
    save('verification.json',report)
    stats.update(n=len(cases),grad=max(kkt),checks=report['boundary_checks'],events=report['event_checks'])
def tick():
    check=data('verification.json')
    for p,h in check['verified'].items():pinned(p,h)
    assert check['failed']==0 and check['rows']==7200
    after,delta=changed()
    assert sha(todo) in (old,delta['after'])
    if sha(todo)==old:todo.write_bytes(after)
    pinned(todo,delta['after'])
    save('checklist_change.json',delta)
    stats.update(lines=delta['lines'],after=delta['after'])
def index():
    manifest=Path('manifest.csv')
    if manifest.exists():
        for x in rows(manifest):
            assert Path(x['path']).stat().st_size==int(x['bytes'])
            pinned(x['path'],x['sha256'])
    else:
        paths=sorted(p for p in Path('.').rglob('*') if p.is_file() and '__pycache__' not in p.parts and not p.name.endswith(('_index.json','_index.csv')))
        table(manifest,[dict(path=p.as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in paths])
    stats.update(files=len(list(rows(manifest))),sha=sha(manifest))
{'verify':validate,'index':index,'tick':tick}[cmd]()
