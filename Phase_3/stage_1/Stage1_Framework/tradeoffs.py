"""Post hoc decision accounting. Does not alter any candidate, alert or threshold."""
def do_tradeoffs():
    info['code']['tradeoffs.md']=sha(R/'tradeoffs.md')
    folder=R/'logs/costcheck_20261223_170111_760508'
    assert sha(folder/'session.json')=='ec338f9aea0ab928410dc04c93671fe12ca97aa5930bdfb6f02d6af3ff1bb859'
    assert sha(folder/'timing.csv')=='148547f2b3eee56dd1dfdd1f674aca92f02d8f816dccc2d36d7df2d9165dbbb6'
    s=json.loads((folder/'session.json').read_bytes())
    assert s['ok'] and not s['denied'] and sha(folder/'access.csv')==s['access_sha256']
    t=rows(folder/'timing.csv')
    timecheck=[]
    for method in ['A0_direct']+methods:
        a=[v for v in t if v['method']==method]
        ms=np.array([np.median([float(v[k]) for k in ('rep1','rep2','rep3')]) for v in a])
        assert len(ms)==1200 and np.allclose(ms,[float(v['median_ms']) for v in a])
        timecheck.append(dict(method=method,rows=len(a),budget=sum(int(v['rods']) for v in a),
            median_ms=np.median(ms),p95_ms=np.quantile(ms,.95)))
    table(R/'equal_cost.csv',timecheck)
    assert sha(X/'cases.csv')=='9baf087cdf62e7c32a2d2bd02d9ff490e12cbe867f9157bd1926b36e8baefff4'
    assert sha(R/'cases.csv')==json.loads((R/'score.json').read_bytes())['cases_sha']
    checks={(v['g'],v['row']):v for v in rows(R/'residual_check.csv')}
    a=defaultdict(dict)
    for f in (R,X):
        with (f/'cases.csv').open(encoding='utf-8') as fp:
            for v in csv.DictReader(fp):
                c,m,g,r,h=[v[k] for k in ('condition','method','g','row','scope')]
                if (c,m)==('geo10','A0'):
                    ref=checks.pop((g,r))
                    assert v['top']==ref['top'] and v['first']==ref['first'] and v['score']==ref['direct']
                    assert (float(v['cut'])<float(ref['quadratic']))==(float(v['cut'])<float(v['score']))
                if h=='pair' or c in ['projbase','loadplus','loadminus','opp','projplus','projminus','projopp']:continue
                d=float(v['d'])
                provided=int(v['issued'])
                hit=int(v['hit'])
                relief=d-float(v['error']) if hit else 0.
                penalty=float(v['rate']) if provided and not hit else 0.
                loss=d-relief+penalty
                assert abs(loss-float(v['l1']))<1e-12
                a[c,m,h][g,int(r)]=dict(zero=d,correct_saving=relief,wrong_cost=penalty,delta=penalty-relief,
                    loss=loss,issued=provided,hit=hit,wrong=provided-hit,alarm=int(v['alarm']),top=int(v['top_hit']))
    assert not checks and len(a)==28*4*3
    ix=np.random.default_rng(50321).integers(0,30,size=(2000,30))
    def ci(vec):
        assert len(vec)==360
        return list(np.quantile(np.array(vec).reshape(30,12).mean(axis=1)[ix].mean(axis=1),[.025,.975]))
    out=[];pairs=[];per=[]
    for (c,m,h),dd in sorted(a.items()):
        assert Counter(g for g,r in dd)=={g:12 for g in graphs}
        ordered=sorted(dd)
        agg={k:math.fsum(dd[key][k] for key in ordered) for k in dd[ordered[0]]}
        agg.update(n=360,mean_zero=agg['zero']/360,mean_loss=agg['loss']/360,mean_delta=agg['delta']/360)
        lo,hi=ci([dd[k]['delta'] for k in ordered])
        out.append(dict(condition=c,method=m,scope=h,**agg,lo=lo,hi=hi))
        if (c,m) not in [('geo10','A0'),('geo10','Class2'),('gain10','Class2'),('mixGain','Class2'),
                          ('fix01','Class2'),('geo100','A0'),('mixGain2','Class2'),('zGain2','Class2')]:continue
        for g in graphs:
            sub=[q for (i,j),q in dd.items() if i==g]
            per.append(dict(condition=c,method=m,scope=h,g=g,n=len(sub),**{k:math.fsum(v[k] for v in sub) for k in sub[0]}))
        for cr,mr in [('geo10','A0'),('geo10','Class2'),('gain10','Class2')]:
            if (cr,mr)==(c,m):continue
            ref=a[cr,mr,h]
            assert set(ref)==set(dd)
            for score in (['alarm','loss'] if h=='healthy' else ['alarm','top','hit','loss']):
                dif=np.array([dd[k][score]-ref[k][score] for k in ordered])
                lo,hi=ci(dif)
                pairs.append(dict(condition=c,method=m,reference=cr,ref_method=mr,scope=h,n=len(dif),outcome=score,
                    higher=int((dif>1.e-12).sum()),lower=int((dif< -1.e-12).sum()),mean=dif.mean(),lo=lo,hi=hi))
    table(R/'magnitude.csv',out);table(R/'direct_comparisons.csv',pairs);table(R/'magnitude_by_graph.csv',per)
    print(len(out),'loss cells.',len(pairs),'paired outcomes.')
