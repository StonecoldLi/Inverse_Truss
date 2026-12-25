"""Evaluate only committed predictions. Reuse the signed-off scoring definitions, not the hidden status during selection."""
def evaluate():
    predictions=read(D/'submitted.csv');requests={r['id']:r for r in read(D/'requests.csv')}
    assert len(predictions)==5376 and len(requests)==1344
    # G is rederived from projected scalar observations as a regression check.
    old={(v['layout'],v['method'],v['id']):v for v in read(B/'submitted.csv')if v['method']in ['node','guide_G','guide_V']}
    checked=fallback=0
    methods=['pair','matched','first']
    submit=[]
    for q in predictions:
        i=q['id'];m=q['method']
        if m=='G_check' or requests[i][m]=='0':
            assert dict(q,method='guide_G')==old['72','guide_G',i]
            if m=='G_check':checked+=1
            else:fallback+=1
        if m in methods:submit.append(q)
    assert checked==1344
    for l in ['8','72']:
        for i in requests:
            node=old[l,'node',i];guide=old[l,'guide_V',i]
            submit.extend([node,guide])
            if l=='72':submit.append(old[l,'guide_G',i])
            submit.append(dict(guide if node['alarm']=='1'else node,method='alarm_only',p=''))
    truth=read(B/'truth.csv');t={r['id']:r for r in truth}
    res=score(truth,submit,read(B/'candidates.csv'),[])
    official={(q['layout'],q['method']):q for q in read(B/'results.csv')}
    by=defaultdict(dict)
    for v in res['scored.csv']:by[v['layout']+'_'+v['method']][v['id']]=v
    assert len(by)==10 and all(set(rows)==set(t) for rows in by.values())
    for v in res['results.csv']:
        if v['method']in ['guide_V','guide_G','node']:
            assert {k:str(a)for k,a in v.items()}==official[v['layout'],v['method']]
        assert v['healthy']==336 and v['targets']==1008
    for file in ['results.csv','scored.csv','confusion.csv']:table(D/file,res[file])
    failures=res['score_failures.csv']
    for p in read(D/'probes.csv'):
        if p['method']=='G_check':continue
        if p['fallback'] or p['status']not in ('unaffected','exclusive'):
            failures.append(dict(id=p['id'],layout=p['layout'],method=p['method'],stage='local_probe',
                reason=p['fallback']or p['status'],detail='rod='+p['member']+' kind='+p['kind']+' allowed='+p['support']))
    table(D/'failures.csv',failures)
    # Group definitions for cross-layout pairing use the very same id set.
    targets={i for i,a in t.items()if a['mech']!='H'}
    healthy=set(t)-targets
    close={v[n]for v in res['hard_pairs.csv'] if v['scope']=='same' and v['close'] for n in ['id1','id2']}
    slices={'targets':targets,'H':healthy,**{k:{i for i in targets if t[i]['mech']==k}for k in ['M','B','BM']},
        'B_or_BM':{i for i in targets if t[i]['mech']in ('B','BM')},
        'weak':{i for i in targets if t[i]['weak']=='1'},
        'lower_same':{i for i in targets if t[i]['kind']=='lower_chord' and t[i]['reverse']=='0'},
        'same_close':close,'no_alarm72':{i for i in targets if not by['72_node'][i]['alarm']},
        'exhausted72':{i for i in targets if by['72_guide_V'][i]['status']=='screen_exhausted'},
        'exhausted8':{i for i in targets if by['8_guide_V'][i]['status']=='screen_exhausted'}}
    for reason in ['unique','tie','zero']:slices['pair_'+reason]={i for i in targets if requests[i]['reason']==reason}
    assert [len(slices[k])for k in ['targets','H','weak','lower_same','same_close']]==[1008,336,164,45,252]
    groups=[];costs=[];paired=[];exceptions=[];cases=[]
    metrics=['false_alarm','alarm','screened','hit3','hit1','joint3','joint1','loc_reject','mech_reject','valid_est']
    for name,vals in by.items():
        for g,caseids in slices.items():
            groups.append(dict(strategy=name,group=g,n=len(caseids),**{k:sum(vals[i][k]for i in caseids)for k in metrics}))
        l,m=name.split('_',1);node=4*int(l)
        rgb=[v['reads']for v in vals.values()]
        nG=3*len(vals) if m in methods+['guide_G'] else 0
        cV=(sum(rgb)-nG*6)//(150 if nG else 152)
        assert nG*6+cV*(150 if nG else 152)==sum(rgb)
        if m in methods:
            assert max(rgb)+node<=488 and cV==sum(q[m]!='0' for q in requests.values())
        costs.append(dict(strategy=name,n=len(vals),node_each=node,local_avg=sum(rgb)/len(vals),mean=node+sum(rgb)/len(vals),
            max=node+max(rgb),inside_488=int(node+max(rgb)<=488),local_total=sum(rgb),all_total=sum(rgb)+node*len(vals),
            health_local=sum(vals[i]['reads']for i in healthy),health_total=sum(vals[i]['reads']+node for i in healthy),
            geometry_rods=nG,V_rods=cV,V_rounds=10*cV))
    comparisons=[('72_'+m,ref)for m in methods for ref in ('72_guide_G','72_node','8_guide_V','72_guide_V')]
    comparisons.extend([('72_pair','72_matched'),('72_pair','72_first'),('72_guide_G','72_node'),
        ('72_guide_G','8_guide_V'),('72_node','8_guide_V'),('8_alarm_only','8_guide_V'),('72_alarm_only','72_guide_V')])
    for new,base in comparisons:
        for g,caseids in slices.items():
            for metric in metrics:
                c=Counter((by[base][i][metric],by[new][i][metric]) for i in caseids)
                paired.append(dict(strategy=new,baseline=base,group=g,event=metric,n=len(caseids),both0=c[0,0],
                    gained=c[0,1],lost=c[1,0],both1=c[1,1],net=c[0,1]-c[1,0]))
        for i in t:
            a=by[new][i];b=by[base][i]
            changes={m:a[m]-b[m]for m in metrics}
            if any(changes.values()):
                exceptions.append(dict(strategy=new,baseline=base,id=i,truth=t[i]['mech'],member=t[i]['member'],**changes))
    for i,q in requests.items():
        a=t[i];flag=bool(int(a['member']))
        for m in methods:
            v=by['72_'+m][i];j=int(q[m])
            role='skip' if not j else ('healthy'if not flag else ('self' if j==int(a['member']) else 'other'))
            cases.append(dict(id=i,method=m,truth=a['mech'],true_rod=a['member'],V_rod=j,role=role,reason=q['reason'],points=q['points'],
                node_alarm=q['alarm'],reads=288+v['reads'],predicted=v['predicted'],**{k:v[k] for k in metrics}))
    table(D/'cases.csv',cases);table(D/'groups.csv',groups);table(D/'costs.csv',costs);table(D/'paired.csv',paired);table(D/'exceptions.csv',exceptions)
    select_counts=Counter(v['reason']for v in requests.values())
    states=Counter(str(x['points'])for x in read(D/'ranking.csv'))
    digest=hashlib.sha256(''.join(i+','+requests[i]['pair']+'\n'for i in sorted(requests,key=int)).encode()).hexdigest()
    assert all((q['pair']=='0')==(q['matched']=='0') for q in requests.values())
    report=dict(original_methods_checked=5,paired_budget_matches=sum((q['pair']=='0')==(q['matched']=='0') for q in requests.values()),
        G_checks=checked,no_upgrade_recoveries=fallback,counts=select_counts,candidate_scores=states,
        sha256_id_member=digest,roles={m:Counter(q['role']for q in cases if q['method']==m)for m in methods},
        trace_flags=len(failures),methods=len(by),total=len(submit))
    dump(D/'summary.json',report)
    print(report)
