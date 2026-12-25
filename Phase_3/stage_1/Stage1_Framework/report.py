"""Generate the research dashboard from scored files only. Original timing receipts stay pinned on replay."""
J=B/'T05a/revision'
jobs=['layout_20261223_161605_085261','predict_20261223_161720_577696','score_20261223_161955_985755',
'limits_20261223_162124_990247','inspect_20261223_162403_050665','axdesign_20261223_162729_969392',
'axprep_20261223_162815_132299','axinfer_20261223_162848_870544','axscore_20261223_163012_928087',
'mechanics_20261223_163343_234096','trace_20261223_163549_024955','trace_20261223_163549_690520']
def sources():
    index=R/'source_pins.json'
    assert sha(index)=='1223c8bd023ab8db45f9871434614e0b46289221c808c8f0448678724095e51e'
    info['changed_docs']=[]
    orig=json.loads(index.read_bytes())
    for k,h in orig.items():
        p=(B.parent/k).resolve()
        assert p.is_relative_to(ROOT)
        allowed.add(p)
        if sha(p)!=h:
            info['changed_docs'].append(k)
            if p.is_relative_to(J):raise AssertionError('T05a release changed')
    if info['changed_docs']:print('Follow-up source versions',info['changed_docs'])
    upstream(C,[f'registry/{g}.npz' for g in range(25,29)])
    upstream(A,[f'cache/{g}.npz' for g in range(25,29)]+['streams.csv','truth.csv'])
def cost_tables():
    times=[];cost=[]
    for job in jobs:
        base=R/'logs'/job
        s=json.loads((base/'session.json').read_bytes())
        assert s['access_sha256']==sha(base/'access.csv') and s['ok'] and not s['denied']
        assert all(z['num_threads']==1 for z in s['pools_start']+s['pools_end'])
        times.append(dict(job=job,seconds=s['seconds'],peak_MiB=s['peak_MiB'],access_count=len(rows(base/'access.csv')),
            cpu=s['cpu'],numpy=s['numpy'],scipy=s['scipy'],session_sha=sha(base/'session.json')))
        if not (base/'timing.csv').exists():continue
        src=rows(base/'timing.csv')
        group=defaultdict(list)
        for v in src:group[v['condition'],v['method']].append(v)
        prep=rows(base/'preparation.csv')
        for (c,m),sub in group.items():
            ms=np.array([float(v['ms']) for v in sub])
            assert len(ms)==1200
            extra=[v for v in prep if v['condition']==c]
            assert len(extra)==30
            cost.append(dict(condition=c,method=m,cases=len(ms),graph_load_s=sum(float(q['load_ms']) for q in extra)/1e3,
                view_preparation_s=sum(float(q['view_ms']) for q in extra)/1e3,online_median_ms=np.median(ms),
                online_p95_ms=np.quantile(ms,.95),nominal_candidates=sum(int(split[v['g']]['members']) for v in sub),
                amplitude_evaluations_per_candidate={'A0':'continuous','Class2':2,'Mass2':2,'Class4':4}[m]))
    assert len(cost)==140
    table(R/'cost.csv',cost)
    table(R/'sessions.csv',times)
    return cost
def combined():
    cases=[('25','6'),('25','18'),('25','2'),('26','14'),('27','39'),('28','47')]
    selected={};counts=[];expo=[]
    score=json.loads((R/'score.json').read_bytes())
    assert score['cases_sha']==sha(R/'cases.csv') and score['upstream_truth']==sha(A/'truth.csv')
    assert json.loads((X/'submitted.json').read_bytes())['sha256']==sha(X/'proposal.csv')
    stress={'projbase','projplus','projminus','projopp','loadplus','loadminus','opp'}
    rawexamples=[]
    for folder in (R,X):
        by=defaultdict(lambda:defaultdict(list))
        with (folder/'cases.csv').open(encoding='utf-8') as f:
            for v in csv.DictReader(f):
                if (v['g'],v['row']) in cases and v['condition']=='geo10' and v['method']=='A0':
                    selected[v['g'],v['row']]=v
                if v['scope'] not in ('healthy','primary'):continue
                by[v['condition'],v['method']][v['g']].append(v)
        for (c,m),dd in by.items():
            assert len(dd)==30
            for subset in ['all','without_design','design_only']:
                a=[r for g,vs in dd.items() if subset=='all' or (subset=='design_only')==(split[g]['design']=='1') for r in vs]
                h=[r for r in a if r['scope']=='healthy']
                d=[r for r in a if r['scope']=='primary']
                assert len(h)==len(d)=={'all':360,'without_design':336,'design_only':24}[subset]
                rec=dict(condition=c,method=m,subset=subset,graphs=len(d)//12,n=len(d),healthy=len(h),
                    false_alarm=sum(int(r['alarm']) for r in h),
                    **{k:sum(int(r[k]) for r in d) for k in ['alarm','raw_top','top_hit','hit','refusal','failed']})
                expo.append(rec)
                if subset=='all':
                    st=dict(condition=c,method=m,primary=len(d),healthy=len(h),false_alarm=rec['false_alarm'])
                    for r in d:
                        name='failed' if int(r['failed']) else 'refused' if int(r['refusal']) else 'first_right' if int(r['hit']) else 'list_only' if int(r['top_hit']) else 'alarm_miss' if int(r['alarm']) else 'not_alarm_in_list' if int(r['raw_top']) else 'not_alarm_not_list'
                        st[name]=1+st.get(name,0)
                    order=['first_right','list_only','alarm_miss','not_alarm_in_list','not_alarm_not_list','refused','failed']
                    assert sum(st.get(k,0) for k in order)==360
                    counts.append({k:st.get(k,0) for k in ['condition','method','primary','healthy','false_alarm']+order})
    assert len(expo)==420 and len(selected)==6
    table(R/'exposure.csv',expo);table(R/'loss_chain.csv',counts)
    streams={(v['g'],v['row']):v for v in rows(A/'streams.csv')}
    assert streams['25','6']['group']==streams['25','18']['group']
    geometry={}
    for g,row in cases:
        v=selected[g,row]
        rawexamples.append(v)
        with np.load(C/f'registry/{g}.npz',allow_pickle=False) as f:
            xyz,edges,nodes,ids=[f[k] for k in ['xyz_m','connectivity','node_ids','member_ids']]
        with np.load(A/f'cache/{g}.npz',allow_pickle=False) as f:
            ni={k:i for i,k in enumerate(nodes)}
            p=int(f['p']);pick=[ni[i] for i in f['nodes'][:p]]
            rid=int(np.flatnonzero(f['row']==int(row))[0])
            delta=f['delta'][rid,:p]
        geometry[g]=dict(nodes=xyz.round(7).tolist(),members=edges.tolist(),pick=pick,labels=ids.tolist(),tag=split[g]['tag'])
        if g=='25' and row in ('6','18'):
            j=R/'logs'/jobs[10 if row=='6' else 11]
            o=json.loads((j/'observation.json').read_bytes())
            pred=json.loads((j/'trace.json').read_bytes())
            assert np.array_equal(o['delta'],delta) and pred['comparisons']['A0']['score']==float(v['score'])
        v['readings']=delta.tolist()
    table(R/'examples.csv',[{k:v for k,v in r.items() if k!='readings'} for r in rawexamples])
    return rawexamples,geometry

def export_data(cost,ex,geo):
    stat=rows(R/'results.csv')+rows(X/'results.csv')
    short={};placed={}
    def key(c,m):return c+'_'+m
    for v in stat:
        name=key(v['condition'],v['method'])
        short.setdefault(name,{})[v['scope']]={k:v[k] for k in ['n','false_alarm','alarm','raw_top','top_hit','hit','mae','mean_l1','refusal','failed','lo','hi','current_total','reference_total','recovered','extra','issued','amplitude_comparable','fp_low','fp_high']}
    for v in cost:short[key(v['condition'],v['method'])].update(ms=[float(v['online_median_ms']),float(v['online_p95_ms'])])
    assert len(short)==140
    for v in rows(R/'exposure.csv'):
        if v['subset']=='without_design':short[key(v['condition'],v['method'])]['unexposed_design']=[int(v[k]) for k in ('n','false_alarm','top_hit')]
    for v in rows(R/'strata.csv')+rows(X/'strata.csv'):
        if v['scope']=='primary' and v['axis'] in ['role','scale','d']:
            short[key(v['condition'],v['method'])].setdefault('group',{})[v['level']]=[int(v[k]) for k in ['n','alarm','top_hit']]
    caps={}
    for v in rows(R/'bounds.csv')+rows(X/'bounds.csv'):
        if v.get('level','primary')=='primary':caps.setdefault(v['condition'],{})[v['scope']]=float(v['top3_cap'])
    for v in rows(X/'budget.csv'):
        p=placed.setdefault(v['condition'],[0,0])
        p[0]+=int(v['Z']);p[1]+=int(v['axial'])
    for v in rows(R/'results.csv'):
        if v['scope']=='primary' and v['method']=='A0':
            c=v['condition'];n=int(v['current_total'])//24
            placed[c]=[n//2,n//2] if c=='strain' else [n,0]
    for v in rows(R/'transfer.csv'):
        if v['regime']=='reuse' and v['scope'] in ['healthy','primary']:
            val=v['alarm'] if v['scope']=='healthy' else v['top_hit']
            short[key(v['condition'],v['method'])].setdefault('reuse',{})[v['scope']]=int(val)
    assert all(len(z['group'])==10 for z in short.values())
    for name,rec in short.items():
        c=name.rsplit('_',1)[0]
        assert sum(placed[c])*24==int(rec['primary']['current_total'])==int(rec['primary']['reference_total'])
        assert set(rec['group'])==set(roles+['S1','S2','S3','S4','S5','0.1','0.25'])
    for v in ex:
        a=geo[v['g']]
        assert len(a['nodes'])>max(max(e) for e in a['members']) and len(a['pick'])==int(v['points'])
        assert set(v['top'].split('|'))<=set(map(str,a['labels'])) and (not v['member'] or v['member'] in set(map(str,a['labels'])))
    tight={}
    for v in rows(Y/'comparison.csv'):
        name=v['condition']
        assert float(v['relaxed'])==caps[name]['all_class_weighted']
        tight[name]={k:float(v[k]) for k in ('same_rod','per_graph','per_graph_detect')}
    assert len(tight)==12
    for v in rows(Y/'results.csv'):
        name=key(v['condition'],v['method'])
        assert v['original_alarm']==short[name][v['scope']]['alarm'] and v['original_top']==short[name][v['scope']]['top_hit']
        if v['scope'] not in ('primary','healthy'):continue
        short[name].setdefault('analytic',{})[v['scope']]=int(v['model_alarm'] if v['scope']=='healthy' else v['model_top'])
    assert sum('analytic' in v for v in short.values())==30
    actions={}
    for v in rows(V/'results.csv'):
        c,m,scope=v['condition'],v['method'],v['scope']
        st=short[key(c,m)][scope]
        assert v['alarm']==st['alarm'] and v['valid_top']==st['top_hit'] and v['initial']==st['issued']
        assert abs(float(v['initial_loss'])-float(st['mean_l1']))<1e-12
        actions[key(c,m)+'_'+v['prior']+'_'+scope]={k:v[k] for k in ('n','alarm','valid_top','initial','initial_correct',
            'published','wrong','true_member','withheld','no_estimate','on_member_mae','zero','loss','initial_loss',
            'vs_zero_low','vs_zero_high')}
    assert len(actions)==168
    return dict(stats=short,caps=caps,tight=tight,sites=placed,examples=ex,geometry=geo,severity=actions,
        align=[v for v in rows(J/'alignment_summary.csv') if v['family']=='actual'],
        force=[v for v in rows(J/'force_tolerance.csv') if v['d']=='0.1'],
        pair={v['condition']:v for v in rows(R/'pair_summary.csv')},D1={v['condition']:v for v in rows(X/'D1_summary.csv') if v['d']=='all'})
def do_report():
    sources()
    cost=cost_tables()
    ex,geo=combined()
    data=export_data(cost,ex,geo)
    tpl=R/'view.tpl'
    info['code']['view.tpl']=sha(tpl)
    src=tpl.read_text(encoding='utf-8')
    assert src.count('__PAYLOAD__')==1
    result=src.replace('__PAYLOAD__',json.dumps(data,ensure_ascii=False,separators=(',',':'),allow_nan=False).replace('</','<\\/'))
    save(R/'report.html',result.encode('utf-8'))
    print('Offline dashboard bytes',len(result.encode('utf-8')))
