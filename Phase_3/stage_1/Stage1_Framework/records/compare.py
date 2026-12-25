"""Only after checking the issued-fields receipt, attach evaluation labels. Never feed this output back."""
def do_recordcheck():
    rec=json.loads((J/'receipt.json').read_bytes())
    assert rec['code']==sha(J/'publish.py') and rec['submitted']==sha(R/'proposal.csv')
    for k,h in rec['outputs'].items():assert sha(J/k)==h
    key=lambda a:(a['g'],a['row'])
    issued=rows(J/'decisions.csv')
    diag=rows(J/'comparison.csv')
    assert list(map(key,issued))==list(map(key,diag))
    assert len(issued)==len({key(v) for v in issued})==rec['count']==1200
    assert not set('member member2 d d2 scope role raw_top first amplitude D0 D1'.split()).intersection(issued[0])
    assert not set('member member2 d d2 scope role D0 D1'.split()).intersection(diag[0])
    for row,folder in [('6','trace_20261223_163549_024955'),('18','trace_20261223_163549_690520')]:
        assert next(x['input_sha256'] for x in issued if key(x)==('25',row))==sha(R/'logs'/folder/'observation.json')
    assert sha(R/'cases.csv')==json.loads((R/'score.json').read_bytes())['cases_sha']
    with (R/'cases.csv').open(encoding='utf8',newline='') as f:
        targets={key(r):r for r in csv.DictReader(f) if r['condition']=='geo10' and r['method']=='A0'}
    assert set(targets)==set(map(key,issued))
    detail=[]
    ids=lambda s:set(s.split('|')) if s else set()
    for v,h in zip(issued,diag):
        q=targets[key(v)]
        goal={q[m]:float(q[d]) for m,d in [('member','d'),('member2','d2')] if q[m]}
        reported={v['final_first']:float(v['estimate'])} if v['issued']=='1' else {}
        assert v['score']==q['score'] and v['cut']==q['cut'] and h['raw_top']==q['top']
        assert v['evaluation_fold']==q['fold'] and v['health_fold']!=q['fold']
        for k in ('failed','alarm','refusal','issued'):assert v[k]==q[k]
        sent=ids(v['final_top']);pre=ids(h['raw_top'])
        assert sent== (pre if v['alarm']=='1' and v['refusal']=='0' else set())
        assert sent<=pre and set(reported)<=sent and len(sent)<=3 and len(reported)<=1
        if not reported:assert all(not v[k] for k in ['final_first','estimate','lo_given_first','hi_given_first'])
        else:assert 0<=float(v['lo_given_first'])<=float(v['hi_given_first'])<=.8
        eligible=bool(goal) and set(goal)==set(reported)
        events=dict(raw_top=int(bool(goal) and set(goal)<=pre),top_hit=int(bool(goal) and set(goal)<=sent),
            hit=int(eligible),recovered=len(set(goal)&sent),extra=len(sent-set(goal)))
        assert all(int(q[k])==value for k,value in events.items())
        coverage=''
        if len(goal)==1:
            coverage=int(eligible and float(v['lo_given_first'])<=goal[v['final_first']]<=float(v['hi_given_first']))
        l1=math.fsum(abs(goal.get(k,0)-reported.get(k,0)) for k in set(goal)|set(reported))
        assert abs(float(q['l1'])-l1)<2e-15
        detail.append(dict(g=q['g'],row=q['row'],fold=q['fold'],scope=q['scope'],member=q['member'],d=q['d'],
            member2=q['member2'],d2=q['d2'],below_support=int(h['below_support']),alarm=int(v['alarm']),
            refusal=int(v['refusal']),issued=int(v['issued']),failed=int(v['failed']),**events,
            interval_hit=coverage,l1=l1))
    report=[]
    for scope in ['healthy','primary','strong','pair','10%','25%','50%','80%']:
        for fold in ['all','0','1','2']:
            a=[r for r in detail if (fold=='all' or r['fold']==fold) and
                (r['scope']==scope or (scope.endswith('%') and r['scope'] in ['primary','strong'] and int(100*float(r['d']))==int(scope[:-1])))]
            assert len(a)==dict(healthy=360,primary=360,strong=360,pair=120).get(scope,180)//(1 if fold=='all' else 3)
            nums={k:sum(r[k] for r in a) for k in ['below_support','alarm','refusal','issued','failed','raw_top','top_hit','hit','recovered','extra']}
            if scope in ['healthy','pair']:amount=cond=full=''
            else:
                amount=sum(r['interval_hit'] for r in a)
                cond=amount/nums['hit'] if nums['hit'] else ''
                full=amount/len(a)
            report.append(dict(scope=scope,fold=fold,n=len(a),**nums,interval_hit=amount,coverage_given_true_first=cond,
                coverage_all=full,l1=sum(r['l1'] for r in a)/len(a)))
    overview={r['scope']:r for r in report if r['fold']=='all'}
    assert [overview[k]['alarm'] for k in ['healthy','primary','strong','pair']]==[17,26,106,7]
    assert [overview['primary'][k] for k in ['raw_top','top_hit','hit','interval_hit']]==[14,6,4,2]
    assert [overview[k]['interval_hit'] for k in ['50%','80%']]==[13,0]
    table(J/'outcomes.csv',detail);table(J/'summary.csv',report)
    print({sc:[r['n'],r['below_support'],r['alarm'],r['top_hit'],r['hit'],r['interval_hit']] for sc,r in overview.items()})
