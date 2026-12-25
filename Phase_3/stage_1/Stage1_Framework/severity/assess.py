"""Join already submitted amplitude actions with existing predictions, then score."""
def do_severity_score():
    r=json.loads((V/'receipt.json').read_bytes())
    assert sha(V/'proposal.csv')==r['tables'] and sha(V/'integrate.py')==r['code']
    assert sha(V/'plan.md')==r['plan'] and sha(R/'estimate.py')==r['estimate']
    assert sha(X/'cases.csv')=='9baf087cdf62e7c32a2d2bd02d9ff490e12cbe867f9157bd1926b36e8baefff4'
    assert sha(R/'cases.csv')==json.loads((R/'score.json').read_bytes())['cases_sha']
    old=R/'logs/severity_20261223_170418_672853'
    original=json.loads((old/'receipt.json').read_bytes())
    assert sha(old/'proposal.csv')==original['tables']=='88eecfe733a03b6215b2c4403d7440adb881e2c6b45a73c925486356785aad64'
    seen={}
    for f in [R,X]:
        with (f/'cases.csv').open(encoding='utf8') as fp:
            for v in csv.DictReader(fp):
                if v['condition'] not in ('geo10','gain10','geo100','fix01','mixGain','mixGain2','axGain2') or v['method']=='Mass2':continue
                k=tuple(v[n] for n in ('g','row','condition','method'))
                assert k not in seen
                seen[k]=v
    assert len(seen)==25200
    data=[];groups=defaultdict(list);md=0.;mmed=0.;changes=0
    with (V/'proposal.csv').open(encoding='utf8') as new,(old/'proposal.csv').open(encoding='utf8') as oldfile:
        for a,b in zip(csv.DictReader(new),csv.DictReader(oldfile)):
            k=tuple(a[z] for z in ('g','row','condition','method'))
            assert all(a[z]==b[z] for z in ('g','row','condition','method','prior'))
            md=max(md,abs(float(a['model_mass'])-float(b['model_mass'])))
            mmed=max(mmed,abs(float(a['median'] or 0)-float(b['median'] or 0)))
            changes+=a['rod']!=b['rod']
            q=seen[k]
            if a['method']!='A0' and q['first']:assert a['winner']==q['first']
            truth={q[i]:float(q[d]) for i,d in [('member','d'),('member2','d2')] if q[i]}
            zero=sum(truth.values())
            emit=bool(a['rod'] and q['issued']=='1' and q['first']==a['rod'])
            val=float(a['median']) if emit else 0.
            truth_one=truth.get(a['rod'],0.) if emit else 0.
            hit=int(emit and truth_one>0)
            e=abs(val-truth_one)
            loss=math.fsum([zero,-truth_one,e])
            row=dict(g=a['g'],row=a['row'],condition=a['condition'],method=a['method'],prior=a['prior'],scope=q['scope'],
                fold=q['fold'],role=q['role'],d=q['d'],alarm=int(q['alarm']),raw_top=int(q['raw_top']),valid_top=int(q['top_hit']),
                initial=int(q['issued']),initial_correct=int(q['hit']),initial_loss=float(q['l1']),failed=int(q['failed']),
                available=int(bool(a['rod'])),published=int(emit),wrong=int(emit)-hit,true_member=hit,rate=(val if emit else ''),
                absolute_on_member=(e if hit else ''),zero=zero,loss=loss,vs_zero=loss-zero,vs_original=loss-float(q['l1']))
            if q['scope']!='pair':assert hit<=int(q['hit'])
            assert int(emit)<=int(q['issued'])<=int(q['alarm'])
            data.append(row)
            groups[a['condition'],a['method'],a['prior'],q['scope']].append(row)
    assert len(groups)==168 and len(data)==50400 and changes==0 and mmed<1.e-10 and md<1.e-10
    table(V/'cases.csv',data)
    ix=np.random.default_rng(50321).integers(0,30,size=(2000,30))
    summary=[]
    for (c,m,prior,h),sub in sorted(groups.items()):
        n=len(sub)
        assert n==(120 if h=='pair' else 360) and len(set((v['g'],v['row']) for v in sub))==n
        assert Counter(q['g'] for q in sub)=={g:n//30 for g in graphs}
        row=dict(condition=c,method=m,prior=prior,scope=h,n=n)
        for f in ('alarm','raw_top','valid_top','initial','initial_correct','failed','available','published','wrong','true_member'):
            row[f]=sum(v[f] for v in sub)
        row['no_estimate']=n-row['published']
        row['withheld']=row['initial']-row['published']
        row['on_member_mae']=np.mean([v['absolute_on_member'] for v in sub if v['true_member']]) if row['true_member'] else ''
        for f in ('zero','initial_loss','loss','vs_zero','vs_original'):
            row[f]=np.mean([v[f] for v in sub])
            if f.startswith('vs_'):
                by=np.array([np.mean([v[f] for v in sub if v['g']==g]) for g in graphs])
                row[f+'_low'],row[f+'_high']=np.quantile(by[ix].mean(axis=1),[.025,.975])
        summary.append(row)
    table(V/'results.csv',summary)
    table(V/'failures.csv',[v for v in data if v['failed']],list(data[0]))
    val=rows(V/'validation.csv')
    dump(V/'audit.json',dict(rows=len(data),original_receipt=sha(old/'receipt.json'),original_proposals=original['tables'],
        new_proposals=r['tables'],changed=changes,max_mass_delta=md,max_median_delta=mmed,tests=len(val),
        max_log_error=max(float(x['log_error']) for x in val),max_cdf_error=max(float(x['cdf_error']) for x in val)))
    print('Actions',len(data),'summaries',len(summary),'changed',changes)
