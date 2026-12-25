"""Evaluation gate. Verify all frozen predictions and their physical inputs before comparison."""
def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a,dtype='<f8').tobytes()).hexdigest()
def main():
    manifest=obj(get('collect',0,W/'submission.json'))
    assert manifest['version']==engine.VERSION and manifest['predictions']==68400
    for k,h in manifest['sha256'].items():pin(ROOT/k,h)
    start=now()
    assert start>=manifest['at']
    evaluator=module('score',pin(W/'score.py'))
    serial=rows(W/'submitted.csv')
    result=[]; failures=[]; stats=[]; sites=set(); all_labels=[]; check=[]; seeds=set()
    for batch,i in enumerate(G):
        budget()
        truth=rows(get('generate',i,'labels.csv'))
        stat=obj(get('generate',i,'generation.json'))
        stats.append(stat)
        all_labels.extend(truth)
        assert len(truth)==len(set(v['row'] for v in truth))==40
        x=arrays(get('generate',i,'identity.npz'))
        frames=arrays(get('generate',i,'frames.npz'))
        op,N,mu,sd,lays,diag=get_design(i)
        specs=bundle(i,x,op,N,mu,sd,lays)
        del op
        free=x['free']
        for j,row in enumerate(truth):
            assert (int(row['g']),int(row['j']))==(i,j)
            if row['scope']=='primary':sites.add((i,row['member']))
            key0=(2026122502,i,int(row['row']))
            assert key0 not in seeds
            seeds.add(key0)
            pair=np.random.Generator(np.random.PCG64(key0)).standard_normal((2,len(free),2))
            assert digest(pair)==row['noise_sha'] and np.array_equal(pair[1]-pair[0],frames['eta'][j])
        # Build each full observation first. Only then gather physical slots in submitted order.
        full={n:frames['signal']+frames['eta']*noise_value(n,free,sd) for n in ['main']+rules['precision']}
        saved={}
        for b,s in enumerate(specs):
            off=(batch*57+b)*40
            for j,t in enumerate(truth):
                v=serial[off+j]
                assert v['cfg']==s['cfg'] and v['ref']==s['ref']
                assert v['input_sha']==digest(full[v['noise']][j,s['slots']])
                y=tuple(val for k,val in v.items() if k not in ('cfg','rate','noise','arm'))
                assert saved.setdefault((v['ref'],j),y)==y
                r=evaluator.score(v,t,split[i])
                result.append(r)
                if r['refusal'] or r['failed'] or r['over_budget'] or r['failure']:
                    failures.append({k:r[k] for k in failure_fields})
        check.append(dict(g=i,paired_rows=40*len(specs),unique_inputs=len(saved),noise_pairs=40,same_input_hash=1,aliases_equal=1))
    assert len(seeds)==1200 and len(sites)==180 and len(result)==len(serial)==68400
    table(W/'labels.csv',all_labels)
    table(W/'scored.csv',result)
    table(W/'failures.csv',failures,failure_fields)
    table(W/'generation.csv',stats)
    table(W/'pairing_checks.csv',check)
    dump(W/'score_status.json',dict(verified_at=start,submission=manifest['at'],submitted_sha256=inputs[key(W/'submitted.csv')],
            sites=len(sites),states=len(seeds),observations=len(result),
            counts={k:sum(r[k] for r in result) for k in ('refusal','failed','over_budget','empty_ci','missing')},
            rows_with_event=len(failures),reasons=dict(Counter(r['failure'] or 'pre_overflow' for r in failures))))
failure_fields='g j case cfg scope refusal failed over_budget alarm failure'.split()
