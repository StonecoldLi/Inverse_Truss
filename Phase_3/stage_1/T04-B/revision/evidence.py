"""Checks against the historical delivery and the independent review, without executing either."""
tail={
'logs/20261222_213032_362353_verify.csv':'3a5fac62215fc408279cd9494a9a8b896f936c2edeb7e6397e1d8d4781a5315a',
'logs/20261222_213032_362353_verify.json':'9943709332c12729efdeae71f34824ff0cf4481447ed77d611ef784a07810cfc',
'logs/20261222_213041_008609_index.csv':'a517973116394613fc8cf27cafc1e72a65f7c78caf989962a5c5e76f5265c9bc',
'logs/20261222_213041_008609_index.json':'825a2e7c6818eaa810caa770ef08db560025cffc7f01c75d1b322c588d30e16a'}
rev={
'audit_summary.json':'527134a648d6088fffbece05a204eb35108cd1cc4fa847dae1f77212542041de',
'boundary_ci_comparison.csv':'6f6189c297057fe937b71b8975b8774d427002c129326b7dbdca14b96c5034d0',
'independent_audit.py':'0895f10b7975023ffb9abb7e60a0c26541afb548892f40296305eb135b702881',
'log_audit_summary.csv':'3da5e2e4ee7097518c3f9adb6098c55ef519781bd83fc0757aa29f4c4041269d',
'recomputed_brier.csv':'e588c04a337f4ca47afac99e8551ba1ef10efa2f7da2e6b917600ff22bd2275d',
'recomputed_main_table.csv':'761dc95cd6a5e6a30b000e4be9f58347d3cec21727d65eedffa192e46d5ead79',
'review.md':'76faf835c4fe2b2445332f47727097de928fedd8f2a24966a07ee2501eb6797e'}
readperms(B,tail)
for p,x in original.items():
    assert (B/p).stat().st_size==int(x['bytes'])
    check(B/p,x['sha256'])
for p,x in tail.items():check(B/p,x)
for p,x in rev.items():check(V/p,x)
stats.update(original=len(original),review=len(rev),post_manifest=len(tail))
def provenance():
    snapshot=(B/'lineage_at_delivery.jsonl').read_bytes()
    assert (B/'lineage/access.jsonl').read_bytes().startswith(snapshot)
    entries=[json.loads(x) for x in snapshot.splitlines()]
    assert len(entries)==3
    seen=[]
    for a in read(V/'log_audit_summary.csv'):
        d=a['dir']
        k=d+'/'+a['file']
        if d=='lineage':
            log=entries[int(k.split('#')[1])-1]
            status=log['ok']
            assert all(r['accepted'] for r in log['events']) and log['python_threads']==1
            time_s=log['elapsed_s']
            start=log['events'][0]['utc']
            src='lineage_at_delivery.jsonl'
            num=len(log['events'])
        else:
            assert k in tail or k in original
            log=obj(B/k)
            assert all(t.get('num_threads',t.get('n'))==1 for t in log['threads']+log.get('threads_end',[]))
            assert not log.get('denied',[]) and not log.get('blocked',0)
            src='original' if k in original else 'post_manifest'
            status=(log.get('status','ok')=='ok' and log.get('ok',True) and 'traceback' not in log)
            time_s=log.get('wall_s',log.get('seconds'))
            start=log.get('start',log.get('started'))
            if d=='raw/logs':
                num=len(log['opens'])
                if not status:assert 'namesof' in log['traceback'] and log['failed_key']==[25,0,'geo10']
            else:
                eventpath=(B/k).with_suffix('.csv')
                check(eventpath,log.get('events_sha',log.get('access_sha')))
                num=len(read(eventpath))
        assert status==(a['status']=='ok') and abs(time_s-float(a['wall_s']))<.000051
        assert num==int(a['n_events']) and not int(a['blocked']) and a['threads_ok']=='True'
        seen.append(dict(file=k,source=src,start=start,wall_s=time_s,ok=int(status),events=num))
    assert len({r['file'] for r in seen})==59 and sum(r['ok'] for r in seen)==58
    table('receipts.csv',seen)
    return len(seen)
def compare(p,q,keys,cols=None):
    def keyed(r):return tuple(r[k] for k in keys)
    x,y=read(B/p),read(V/q)
    index={keyed(r):r for r in x}
    assert len(x)==len(y)==len(index)==len({keyed(r) for r in y})
    assert set(index)==set(map(keyed,y))
    out=[]
    for k in (cols or y[0].keys()):
        errors=[]
        missing=0
        for r in y:
            a,b=index[keyed(r)][k],r[k]
            if a==b:
                missing+=int(not a)
            else:
                assert a!='' and b!='',(k,a,b)
                diff=abs(float(a)-float(b))
                assert diff<1.e-8,(k,a,b)
                errors.append(diff)
        out.append(dict(table=p,column=k,rows=len(x),both_blank=missing,max_abs_error=max(errors,default=0.)))
    return out
def geometry():
    check(A/'manifest.csv','b5501a6cf25b236f070a477e0958da184113a1d6b3c0cc369366c1e1f62c17e7')
    src={r['file']:r['sha256'] for r in read(A/'manifest.csv')}
    graphs=read(B/'lineage/train.csv')+read(B/'lineage/dev.csv')
    assert [r['g'] for r in graphs]==[f'{i:02d}' for i in range(55)]
    assert all(len({r[k] for r in graphs})==55 for k in 'g tag parent project_id geometry_id inputs_sha'.split())
    desc={}
    for r in graphs:
        g=r['g']
        p='registry/'+g+'.npz'
        check(A/p,src[p])
        # No responses, loading, labels or scores. Fixed current storage order is used only for this sanity check.
        with np.load(A/p,allow_pickle=False) as a:
            x=a['xyz_m']
            span=np.ptp(x,axis=0)
            con=a['connectivity']
            adj=set(map(tuple,np.sort(con,axis=1)))
            degree=sorted(np.bincount(con.flatten(),minlength=len(x)).tolist())
            fix=set(a['fixed'].tolist())
            assert len(adj)==int(r['members']) and int(sum(a['free']%3==2))==int(r['free_z'])
            desc[g]=(span,adj,degree,fix)
    pairs=[]
    for i,l in enumerate(graphs):
        for r in graphs[i+1:]:
            if r['role']!='dev' or any(l[k]!=r[k] for k in ('family','members','free_z')):continue
            u,v=l['g'],r['g']
            a,b=desc[u],desc[v]
            rel_diff=float(max(abs(a[0]-b[0])/np.maximum(a[0],b[0])))
            pairs.append(dict(g1=u,g2=v,role1=l['role'],role2=r['role'],family=r['family'],members=r['members'],
                free_z=r['free_z'],max_span_relative=rel_diff,degree_hist_equal=int(a[2]==b[2]),
                edges_equal_as_indexed=int(a[1]==b[1]),supports_equal_as_indexed=int(a[3]==b[3])))
    pairs.sort(key=lambda r:r['max_span_relative'])
    assert len(pairs)==15 and all(r['role1']=='train' for r in pairs)
    for a,b in zip(pairs,obj(V/'audit_summary.json')['block2_lineage_folds']['train_dev_closest_template_pairs']):
        assert (a['g1'],a['g2'],round(a['max_span_relative'],4))==(b['g1'],b['g2'],b['max_rel_bbox_diff'])
    table('open_pairs.csv',pairs)
    return len(pairs)
def support(cases):
    allowed.update(R/f'fit{i}.json' for i in range(3))
    gates=[]
    by_graph=[]
    for i in range(3):
        fit=obj(f'fit{i}.json')
        sub=[r for r in cases if int(r['fold'])==i]
        a,b=fit['raw_cut'],fit['cal_cut']
        assert all((float(r['raw_in'])<a)==(float(r['cal_in'])<b)==(float(r['cal_in'])<float(r['q_cut'])) for r in sub)
        for c in ['ALL','geo10','loadplus','loadminus','support','section','drift']:
            q=[r for r in sub if c=='ALL' or c==r['condition']]
            assert len(q)==(2400 if c=='ALL' else 400)
            for pref in ('','matched_'):
                alerts=[r for r in q if int(r[pref+'alarm'])]
                z=min(alerts,key=lambda r:float(r['cal_in'])) if alerts else None
                low=sum(float(r['cal_in'])<b for r in q)
                refused=sum(int(r[pref+'refusal']) for r in q)
                low_alerts=sum(float(r['cal_in'])<b for r in alerts)
                assert not refused and low_alerts==sum(int(r[pref+'low']) for r in q)==0
                gates.append(dict(fold=i,condition=c,policy='matched' if pref else 'frozen',n=len(q),fit_positive=fit['q_events'],
                    raw_cut=a,cal_cut=b,below=low,alerts=len(alerts),low_among_alerts=low_alerts,refusals=refused,
                    raw_min=z['raw_in'] if z else '',cal_min=z['cal_in'] if z else '',
                    min_ratio=float(z['cal_in'])/b if z else '',key='/'.join([z['condition'],z['g'],z['row']]) if z else ''))
    table('gate_margins.csv',gates)
    base={cell(r) for r in cases if r['scope']=='healthy' and r['condition']=='geo10'}
    assert len(base)==360
    counts=[]
    for c in sorted({r['condition'] for r in cases}):
        z=[r for r in cases if r['scope']=='healthy' and r['condition']==c]
        assert len(z)==360 and base==set(map(cell,z))
        for g in split:
            a=[r for r in z if r['g']==g]
            assert len(a)==12
            by_graph.append(dict(condition=c,g=g,scale=split[g]['scale'],fold=split[g]['fold'],healthy=12,
                frozen=sum(int(r['alarm']) for r in a),matched=sum(int(r['matched_alarm']) for r in a)))
        for mode in ['frozen','matched']:
            fp=[r[mode] for r in by_graph if r['condition']==c]
            counts.append(dict(condition=c,policy=mode,alerts=sum(fp),healthy=360,mothers_with_alert=sum(v>0 for v in fp),mothers=30,
                       **{'count_'+str(i):fp.count(i) for i in range(13)}))
    table('healthy_by_graph.csv',by_graph)
    table('healthy_reuse.csv',counts)
    orig=next(r for r in counts if r['condition']=='geo10' and r['policy']=='frozen')
    assert orig['alerts']==17 and orig['mothers_with_alert']==12
    return dict(healthy_keys=len(base),n_health_checks=2160,geo10_mothers_with_alert=orig['mothers_with_alert'],
        naive_binomial_95=[float(beta.ppf(.025,17,344)),float(beta.ppf(.975,18,343))],
        **{k+'_max_min':max(r[k] for r in gates)/min(r[k] for r in gates) for k in ['raw_cut','cal_cut']})

if job=='audit':
    comparison=compare('results.csv','recomputed_main_table.csv',['condition','scope','axis','level','policy'])
    bcmp=compare('reliability/brier.csv','recomputed_brier.csv',['scope','event'])
    table('review_comparison.csv',comparison+bcmp)
    cases=read(B/'cases.csv')
    assert len(cases)==len({cell(r)+(r['condition'],) for r in cases})==7200
    stats.update(main_max=max(r['max_abs_error'] for r in comparison),brier_max=max(r['max_abs_error'] for r in bcmp),
                 receipts=provenance(),pairs=geometry(),**support(cases))
    save('checks.json',dict(**stats,source=stamp(),review_sha256=rev,post_manifest_sha256=tail))
elif job=='check':
    readperms(R,['checks.json','submitted.json','brier_sensitivity.csv','probability.py','predictions.csv','decomposition.csv',
                 'gate_margins.csv','review_comparison.csv','healthy_reuse.csv','open_pairs.csv','receipts.csv']+
                 [f'fit{i}.json' for i in range(3)])
    assert obj('checks.json')['source']==stamp()
    submitted=obj('submitted.json')
    for p,h in submitted['source'].items():check(p,h)
    check('predictions.csv',submitted['predictions'])
    for i,h in enumerate(submitted['models']):check(f'fit{i}.json',h)
    assert len(read('open_pairs.csv'))==15 and len(read('receipts.csv'))==59
    assert len(read('healthy_reuse.csv'))==12 and len(read('gate_margins.csv'))==42
    comparisons=read('brier_sensitivity.csv')
    cases={cell(r):r for r in read(B/'cases.csv') if r['scope']!='pair' and r['condition']=='geo10'}
    pred={cell(r):r for r in read('predictions.csv')}
    # Independent check of reported point estimates by class averages on case-key joins.
    assert len(comparisons)==108 and len(cases)==1080
    for t in comparisons:
        s=t['scope']
        w=float(t['damage_weight'])
        mask=[k for k,r in cases.items() if (s==r['scope'] or 'd'+str(round(100*float(r['d'])))==s)]
        healthy=[k for k,r in cases.items() if r['scope']=='healthy']
        assert len(mask)==int(t['D']) and len(healthy)==int(t['H'])
        for name,col in [('test','test_brier'),('reference','ref_brier')]:
            m=t[name]
            h=np.mean([float(pred[k][m])**2 for k in healthy])
            d=np.mean([(1-float(pred[k][m]))**2 for k in mask])
            assert abs((1-w)*h+w*d-float(t[col]))<1.e-12
    stats.update(contrasts=len(comparisons),oof=len(pred),eligible=len(cases))
