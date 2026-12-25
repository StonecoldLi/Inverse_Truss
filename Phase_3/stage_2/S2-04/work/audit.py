"""Executor's integrity check. No prediction, refit or generation of H4."""
def main():
    assert g==0
    sessions=[];previous={};versions={};artifacts={}
    for p in sorted((W/'logs').glob('*/session.json')):
        r=obj(pin(p))
        access=rows(pin(p.parent/'access.csv',r['access_sha256']))
        assert not r['denied'] and all(k['allowed']=='1' for k in access)
        assert all(b['num_threads']==1 for b in r['before']+r['after'])
        h=(r['phase'],int(r['g']))
        if r['success'] and not r.get('reused') and r['phase']!='audit':
            previous[h]=r
            assert r['history_unchanged'] and r['peak_mib']<4096 and r['seconds']<900
            for k,v in r['inputs'].items():
                if not (ROOT/k).is_relative_to(W):
                    assert versions.setdefault(k,v)==v
                elif (ROOT/k).parent==W:pin(ROOT/k,v)
            for k,v in r['outputs'].items():
                pin(ROOT/k,v)
                artifacts[k]=v
        sessions.append(dict(session=p.parent.name,phase=h[0],g=h[1],start=r['start'],end=r['end'],
                         seconds=r['seconds'],peak_mib=r['peak_mib'],ok=int(r['success']),reuse=int(r.get('reused',False)),
                         opens=sum(int(a['opens']) for a in access),denied=r['denied'],access_sha=r['access_sha256']))
    for k,h in versions.items():pin(ROOT/k,h)
    for stage in ('known','submit','seal','score','report'):
        for i in (G if stage in ('known','submit','score') else [0]):
            assert (stage,i) in previous
            confirm(stage,i)
    fixed=obj(get('seal',0,'fixed.json'))
    for k,h in fixed['files'].items():pin(ROOT/k,h)
    assert max(previous['known',i]['end'] for i in G)<min(previous['submit',i]['start'] for i in G)
    assert max(previous['submit',i]['end'] for i in G)<fixed['at']<min(previous['score',i]['start'] for i in G)
    for stage in ('known','submit'):
        for i in G:
            w=obj(get(stage,i,'worker.json'))
            assert all(b['num_threads']==1 for b in w['before']+w['after'])
            assert set(w['files'])==set('worker nominal src mc proxies engine frozen ops model w0 w1'.split())
            assert w['reads_during_inference']==0 and w['repeat_identical']
            for k,h in w['files'].values():pin(ROOT/k,h)
    rec=rows(pin(W/'recovery.csv'))
    counts=Counter(r['scope'] for r in rec)
    assert counts=={k:v*11 for k,v in dict(known=360,primary=360,strong=360,pair=120,healthy=360).items()}
    assert len({(r['group'],r['g'],r['j'],r['method']) for r in rec})==len(rec)
    assert sum(int(r['failed'])+int(r['diverged']) for r in rec)==0
    assert all(int(r['gate'])>=int(r['published']) for r in rec if r['scope']!='known')
    assert all(int(r['published'])==0 or len(r['issued'].split('|'))<=3 for r in rec)
    assert max(float(r['L1']) for r in rec if r['scope']=='known' and r['method']=='closed')<1.e-7
    assert all(int(r['passed']) for r in rows(pin(W/'gradients.csv')))
    for r in rows(pin(W/'response.csv')):
        assert sum(int(r[k]) for k in ('better','same','worse','untested'))==int(r['n'])
    typed=Counter()
    for i in G:
        path=get('submit',i,'labels.csv')
        labels=rows(path)
        for a in labels:typed[a['noise_sha']]+=1
    assert len(typed)==1200 and max(typed.values())==1
    duration=sum(r['seconds'] for r in sessions)
    assert duration<14400 and sum(p.stat().st_size for p in W.rglob('*') if p.is_file())<3*1024**3
    table(W/'sessions.csv',sessions)
    table(W/'history.csv',[dict(path=k,sha256=h,checked=1) for k,h in sorted(versions.items())])
    dump(W/'verification.json',dict(version='1.0.0',files_verified=len(artifacts),fixed_at=fixed['at'],
        evidence_files=len(fixed['files']),prior_sessions=len(sessions),prior_phase_seconds=duration,
        max_evaluator_mib=max(r['peak_mib'] for r in sessions),unmodified_external=len(versions),distinct_noise=len(typed),
        cases={k:v//11 for k,v in counts.items()},outputs=len(rec),checked='all'))
