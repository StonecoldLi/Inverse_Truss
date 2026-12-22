"""Freeze anonymous predictions before truth joins. No solver, no threshold selection from evaluation."""
def score():
    assert len(graphs)==30
    ver={};prep=[];meta=[]
    for g in graphs:
        j=obj(f'cache/{g}.json')
        meta.append(j)
        assert sha(f'cache/{g}.npz')==j['sha']
        for d in ['pred','dyn']:
            r=obj(f'{d}/{g}.json')
            for k,v in r['code'].items():assert sha(k)==v
            path=f'{d}/{g}.csv';assert sha(path)==r['sha'] and r['cache']==j['sha']
            if d=='dyn':assert r['modes']==sha(f'modal/data/{g}.npz')
            ver[path]=r['sha']
            prep.extend(rows(f'{d}/{g}_prep.csv'))
    ver['standalone.csv']=sha('standalone.csv')
    dump('freeze.json',ver)
    for p,h in obj('baseline.json')['sha'].items():assert sha(p)==h
    times={(r['g'],r['row'],r['condition'],r['method']):r['standalone_ms'] for r in rows('standalone.csv')}
    assert len(times)==72000
    truth={(r['g'],r['row']):r for r in rows('truth.csv')}
    pred=[];index=set()
    for path in ver:
        if path=='standalone.csv':continue
        for r in rows(path):
            k=r['g'],r['row'],r['condition'],r['method']
            assert k not in index
            index.add(k)
            if k in times:r['ms']=times[k]
            if r['method']=='A0' and r['condition']!='unknown':
                assert 0<=float(r['prob'])<=1 and 0<=float(r['quad_err'])<=1e-7
            pred.append(r)
    assert len(pred)==111600
    out,cuts=evaluate(pred,truth)
    assert len(cuts)==279
    before={(r['g'],r['row'],r['method']):r for r in rows('base.csv')}
    for r in out:
        if r['condition']=='geo10':
            v=before[r['g'],r['row'],r['method']]
            for k in ['score','rate','first','top','cut','above','alarm','hit','top_hit','l1','refusal']:
                assert str(r[k])==v[k] or (k in ('score','rate','cut','l1') and abs(float(r[k])-float(v[k]))<1e-10),(r['g'],k,r[k],v[k])
    table('thresholds.csv',cuts);table('cases.csv',out)
    table('preparation.csv',meta);table('conditions.csv',prep)
    for k in ['layout','gauges','streams']:
        table(k+'.csv',[r for g in graphs for r in rows(f'cache/{g}_{k}.csv')])
    result=dict(n=len(out),cuts=len(cuts),failed=sum(int(r['failed']) for r in out),sha=sha('cases.csv'),submission=sha('freeze.json'))
    dump('score.json',result)
    return result
