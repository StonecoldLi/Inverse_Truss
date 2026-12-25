"""Check costs and deviations of model-only cuts against frozen developmental predictions."""
def do_sensitivity():
    s=json.loads((Y/'receipt.json').read_bytes())
    assert s['plan']==sha(Y/'plan.md') and s['code']==sha(Y/'shared.py')
    for f,h in s['outputs'].items():assert sha(Y/f)==h
    for f,h in s['inputs'].items():
        if f.startswith('D0_'):assert sha(R/f)==h
    assert sha(R/'cases.csv')==json.loads((R/'score.json').read_bytes())['cases_sha']
    assert sha(X/'cases.csv')=='9baf087cdf62e7c32a2d2bd02d9ff490e12cbe867f9157bd1926b36e8baefff4'
    assert sha(X/'proposal.csv')==json.loads((X/'submitted.json').read_bytes())['sha256']
    broad={v['condition']:float(v['top3_cap']) for root in [R,X] for v in rows(root/'bounds.csv')
        if v['scope']=='all_class_weighted' and v.get('level','primary')=='primary'}
    con=[]
    for v in rows(Y/'shared.csv'):
        k=v['condition'];a,b=map(float,(v['upper'],v['per_graph_top']))
        assert b<=a+1e-9 and a<=broad[k]+1e-9
        con.append(dict(condition=k,relaxed=broad[k],same_rod=a,per_graph=b,per_graph_detect=v['per_graph_detect']))
    table(Y/'comparison.csv',con)
    cuts={(v['condition'],v['g']):v for v in rows(Y/'diagnostic_cuts.csv')}
    assert len(cuts)==270
    bias={x:'geo10' for x in ('loadplus','loadminus','opp')}
    bias.update({x:'projbase' for x in ('projplus','projminus','projopp')})
    classified=[];parts=defaultdict(list)
    for folder in [R,X]:
        with (folder/'cases.csv').open(encoding='utf8') as fp:
            for v in csv.DictReader(fp):
                g,row,c,m=[v[i] for i in ['g','row','condition','method']]
                ref=bias.get(c,c)
                if (ref,g) not in cuts or m not in ('A0','Class2'):continue
                lim=cuts[ref,g]
                assert int(lim['rods'])==int(v['n_candidates'])
                cut=float(lim[m]);scr=float(v['score'])
                alarm=int(scr>cut and v['tol_ok']=='1' and v['failed']=='0')
                refuse=int(v['failed']=='0' and (not int(v['group_n']) or (alarm and (int(v['group_n'])>3 or not v['top']))))
                send=alarm and not refuse
                actual={x for x in (v['member'],v['member2']) if x}
                chosen=set(v['top'].split('|')) if send else set()
                top=int(bool(actual) and actual<=chosen)
                hit=int(bool(send and v['first'] and {v['first']}==actual))
                a=dict(g=g,row=row,condition=c,method=m,scope=v['scope'],from_condition=ref,score=scr,
                    model_cut=cut,model_alarm=alarm,model_top=top,model_first=hit,model_refusal=refuse,
                    recovered=len(chosen&actual),extra=len(chosen-actual),fail=int(v['failed']),
                    original_cut=v['cut'],original_alarm=int(v['alarm']),original_top=int(v['top_hit']))
                classified.append(a)
                parts[c,m,v['scope']].append(a)
    assert len(classified)==36000 and len(parts)==120
    table(Y/'decisions.csv',classified)
    ix=np.random.default_rng(50321).integers(0,30,size=(2000,30))
    summary=[]
    for (c,m,h),a in sorted(parts.items()):
        n=len(a)
        assert n==(120 if h=='pair' else 360) and len(set((k['g'],k['row']) for k in a))==n
        key='alarm' if h=='healthy' else 'top'
        model=np.array([q['model_'+key] for q in a])
        original=np.array([q['original_'+key] for q in a])
        diff=model-original
        gr=np.array([v['g'] for v in a])
        b=np.array([diff[gr==g].mean() for g in graphs])
        lo,hi=np.quantile(b[ix].mean(axis=1),[.025,.975])
        assert abs(diff.mean()-b.mean())<1.e-12
        summary.append(dict(condition=c,method=m,scope=h,n=n,
            **{k:sum(v[k] for v in a) for k in ('model_alarm','model_top','model_first','model_refusal',
                'recovered','extra','fail','original_alarm','original_top')},paired_event=key,plus=int((diff>0).sum()),
                minus=int((diff<0).sum()),delta=diff.mean(),low=lo,high=hi))
    table(Y/'results.csv',summary)
    print(len(summary),'summary rows,',len(classified),'decisions;',len(con),'monotone caps')
