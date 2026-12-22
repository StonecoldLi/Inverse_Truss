"""The router writes distinct fit, health and held-out files before any calibration."""
conds=['geo10','support','section','loadplus','loadminus','drift']
codes=['run.py','model.py','pipeline.py']
old='ea1b14fe6552e48334b8eaa6f96fb6ad388547ab55e57ef4f7d305c6cfcd6caf'
def key(r):return r['g'],r['row']
def triple(r):return key(r)+(r['condition'],)
def ids(x):return set(x.split('|')) if x else set()
def do_register():
    if sha(todo)!=old:
        pinned('checklist_v1.12.md',old)
    else:put('checklist_v1.12.md',todo.read_bytes())
    pinned(T/'manifest.csv','ef03de4bef54572b68fa65ba665ca7415ceb3e7f9f5b4434ba538b90f1fe8cdf')
    hashes={r['file']:r['sha256'] for r in rows(T/'manifest.csv')}
    for k in files[1:]:pinned(T/k,hashes[k])
    put('split.csv',(T/'split.csv').read_bytes())
    maps=list(rows('split.csv'))
    assert {int(r['g']) for r in maps}==set(range(25,55)) and len({r['parent'] for r in maps})==len(maps)==30
    assert all(int(r['p'])==(int(r['free_z'])+9)//10 and r['loads']=='C06|W+X' for r in maps)
    assert sum(int(r['p']) for r in maps)==1344
    folds={i:[r['g'] for r in maps if int(r['fold'])==i] for i in range(3)}
    assert all(len(v)==10 for v in folds.values())
    cfg=dict(path='development_exploratory',independent=False,receipt=None,candidate='geo10/A0',conditions=conds,
             sources=digest(['plan.md','checklist_v1.12.md','split.csv','lineage/folds.csv']+newdocs[1:]+[T/k for k in files]),
             loads=['C06','W+X'],health_and_current_each='2*ceil(n_free_z/10)',frames_each=2,trigger=False,added_reads=0,
             search='all',limit=3,amplitude=[0.,.8],prior_D=.5,interval='equal-tail 95%',selection=None,
             p_q='sigmoid(a*x+b), sum BCE + ((a-1)^2+b^2)/2, a>=0',reject='alarm and q < primary fit rank 6/120 or structural',
             alarm='score > H[115 of 120 ascending] and valid improvement, regardless of location abstention',
             resample=dict(unit='parent',draws=2000,seed=11),
             folds={i:dict(fit=folds[(i+2)%3],health=folds[(i+1)%3],evaluate=folds[i]) for i in range(3)})
    for r in rows('lineage/folds.csv'):
        for role,k in zip(('fit','health','evaluate'),('fit','health','eval')):
            assert set(cfg['folds'][int(r['eval_fold'])][role])==ids(r[k+'_g'])
    save('config.json',cfg)
    stats.update(graphs=30,points=1344)
def do_route():
    cfg=data('config.json')
    for p in ('split.csv','plan.md','../T04-A/truth.csv'):pinned(p,cfg['sources'][p])
    for p,name,n in [('baseline','main',1200),('verified','features',7200)]:
        r=data('raw/'+p+'.json')
        assert r['counts']==[17,26,14,6,4] and not r['mismatches'] and r['rows']==n and max(r['max_abs_delta'].values())==0
        pinned('raw/'+name+'.csv',r['sha256'])
    pinned('raw/features.csv','962008f526f6cade2fd535f9eee9c48b5d16d679dbdbcb92c825b47291855dab')
    meta={r['g']:r for r in rows('split.csv')}
    truth={key(r):r for r in rows(T/'truth.csv')}
    raw=list(rows('raw/features.csv'))
    assert len(truth)==1200 and len(raw)==7200 and {triple(r) for r in raw}=={k+(c,) for k in truth for c in conds}
    for g,h in meta.items():
        t=[r for r in truth.values() if r['g']==g]
        assert Counter(x['scope'] for x in t)==dict(healthy=12,primary=12,strong=12,pair=4)
        assert all(all(r[k]==h[k] for k in ('fold','family','design','scale')) for r in t)
        for group,levels in [('primary',[.1,.25]),('strong',[.5,.8])]:
            assert Counter((x['role'],float(x['d'])) for x in t if x['scope']==group)=={(a,b):2 for a in ('upper_chord','lower_chord','web') for b in levels}
    assert not set(raw[0])&(set(next(iter(truth.values())))-{'g','row'})
    assert all(r['candidates']==meta[r['g']]['members'] and not int(r['failed']) for r in raw)
    dest=[]
    for i,fold in cfg['folds'].items():
        fit,health,evaluate=[],[],[]
        for r in raw:
            g=r['g']
            if g in fold['evaluate']:evaluate.append(r);continue
            t=truth[key(r)]
            if g in fold['health']:
                if t['scope']=='healthy':health.append(r)
            elif g in fold['fit'] and r['condition']=='geo10' and t['scope'] in ('primary','healthy'):
                fit.append(dict(g=g,row=r['row'],target=int(t['scope']=='primary'),in_list=int(t['member'] in ids(r['top'])),
                                logit_d=r['logit_d'],logit_in=r['logit_in'],boundary='' if r['logit_in'] else ('inf' if r['top'] else '-inf')))
        for name,values,n in [('fit',fit,240),('health',health,720),('evaluate',evaluate,2400)]:
            assert len(values)==n and {r['g'] for r in values}==set(fold[name])
            dst=f'routing/f{i}/{name}.csv'
            table(dst,values)
            dest.append(dst)
    save('routes.json',dict(origin=digest(['config.json','raw/baseline.json','raw/features.csv','raw/verified.json']),routes=digest(dest)))
    stats.update(n=len(raw),routes=len(dest))
def routed(i,role):
    name=f'routing/f{i}/{role}.csv'
    pinned(name,data('routes.json')['routes'][name])
    a=list(rows(name))
    assert {r['g'] for r in a}==set(data('config.json')['folds'][str(i)][role])
    return a
def do_fit():
    pinned('config.json',data('routes.json')['origin']['config.json'])
    train=routed(f,'fit')
    health=routed(f,'health')
    t=time.perf_counter()
    m=learn(train)
    stats['fit_ms']=1000*(time.perf_counter()-t)
    cuts={}
    for c in conds:
        scores=sorted(float(r['score']) for r in health if r['condition']==c)
        assert len(scores)==120 and np.isfinite(scores).all()
        cuts[c]=scores[114]
    m.update(fold=f,cuts=cuts,sources=digest(codes+['config.json','routes.json']))
    audit=[]
    for r in health:
        z=predict_one(features(r),m,cuts[r['condition']])
        audit.append(dict(fold=f,g=r['g'],row=r['row'],condition=r['condition'],score=r['score'],**z))
    assert all(sum(r['matched_alarm'] for r in audit if r['condition']==c)<=5 for c in conds)
    table(f'health{f}.csv',audit)
    save(f'fold{f}.json',m)
    stats.update(health=len(audit),fit=len(train),p=m['p']['n'],q=m['q']['n'],cut=cuts['geo10'],q_cut=m['q_cut'])
def do_freeze():
    records=[]
    models=[]
    paths=codes+['config.json','routes.json','plan.md','split.csv','raw/physics.py','raw/run.py','raw/features.csv','raw/verified.json']
    for p,h in data('routes.json')['origin'].items():pinned(p,h)
    for i in range(3):
        m=data(f'fold{i}.json')
        paths.extend([f'fold{i}.json',f'health{i}.csv'])
        assert m['fold']==i and m['sources']==digest(codes+['config.json','routes.json'])
        models.append(m)
        for c in conds:
            sub=[r for r in rows(f'health{i}.csv') if r['condition']==c]
            h=m['cuts'][c]
            assert sorted(float(r['score']) for r in sub)[114]==h
            records.append(dict(fold=i,fit=(i+2)%3,threshold=(i+1)%3,condition=c,health_n=len(sub),rank=115,cut=h,
                                geo10_cut=m['cuts']['geo10'],q_cut=m['q_cut'],fit_below=m['below'],
                                ties=sum(float(r['score'])==h for r in sub),**{k:sum(int(r[k]) for r in sub) for k in
                                ['matched_above','matched_alarm','matched_refusal','matched_issued','alarm','refusal','issued']}))
    table('thresholds.csv',records)
    save('freeze.json',dict(status='exploratory development only, pre-OOF application, prior outcomes known',independent=False,
         general_threshold=None,trigger=False,extra_reads=0,models=models,sha256=digest(paths+['thresholds.csv'])))
    stats.update(cuts=len(records),freeze=sha('freeze.json'))
def do_predict():
    frozen=data('freeze.json')
    for p in codes+['config.json','split.csv','routes.json']+[f'fold{i}.json' for i in range(3)]:pinned(p,frozen['sha256'][p])
    out=[]
    times=[]
    for i,m in enumerate(frozen['models']):
        assert m==data(f'fold{i}.json') and i==m['fold']
        for r in routed(i,'evaluate'):
            x=features(r)
            t=time.perf_counter_ns()
            z=predict_one(x,m,m['cuts'][r['condition']])
            times.append((time.perf_counter_ns()-t)/1e6)
            out.append(dict(**r,fold=i,**z))
    assert len(out)==len({triple(r) for r in out})==7200
    table('oof.csv',out)
    save('predicted.json',dict(freeze=sha('freeze.json'),oof=sha('oof.csv'),rows=len(out)))
    stats.update(n=len(out),median_decision_ms=float(np.median(times)),p95_decision_ms=float(np.percentile(times,95)),sum_decision_ms=sum(times))

def evaluate(r,t,prefix):
    truth={k:float(v) for k,v in [(t['member'],t['d']),(t['member2'],t['d2'])] if k}
    show=ids(r[prefix+'final_top'])
    first=r[prefix+'final_first']
    hit=bool(first and {first}==truth.keys())
    est={first:float(r['rate'])} if first else {}
    l1=sum(abs(truth.get(k,0.)-est.get(k,0.)) for k in sorted(truth.keys()|est.keys()))
    z=dict(top_hit=int(bool(truth) and truth.keys()<=show),hit=int(hit),wrong=int(bool(first and first not in truth)),
           valid=int(hit),l1=l1,error=abs(float(r['rate'])-truth[first]) if hit else '',
           recovered=len(show&truth.keys()),extra=len(show-truth.keys()),width=float(r['hi'])-float(r['lo']) if hit else '',
           covered=int(hit and float(r['lo'])<=truth[first]<=float(r['hi'])) if len(truth)==1 else '',
           miss_alarm=int(not int(r[prefix+'alarm'])) if truth else '')
    return {prefix+k:v for k,v in z.items()}
def do_score():
    pred=data('predicted.json')
    pinned('freeze.json',pred['freeze'])
    pinned('oof.csv',pred['oof'])
    for p in codes+['config.json','split.csv']:pinned(p,data('freeze.json')['sha256'][p])
    for p in ('truth.csv','hard_keys.csv','cases.csv'):pinned(T/p,data('config.json')['sources']['../T04-A/'+p])
    truth={key(r):r for r in rows(T/'truth.csv')}
    meta={r['g']:r for r in rows('split.csv')}
    weak={key(r) for r in rows(T/'hard_keys.csv') if r['condition']=='geo10' and r['method']=='A0' and r['group']=='weak' and r['scope']=='primary'}
    assert len(weak)==318,len(weak)
    oldrows={triple(r):r for r in rows(T/'cases.csv') if r['condition'] in conds and r['method']=='A0'}
    assert len(oldrows)==7200
    out=[]
    for r in rows('oof.csv'):
        t=truth[key(r)]
        ref=oldrows[triple(r)]
        assert t['fold']==r['fold'] and r['candidates']==meta[r['g']]['members']
        members={t['member'],t['member2']}-{''}
        raw_hit=int(bool(members) and members<=ids(r['top']))
        assert raw_hit==int(ref['raw_top']) and r['matched_alarm']==ref['alarm'] and r['matched_cut']==ref['cut']
        p=int(meta[r['g']]['p'])
        item={**t,**r,'points':p,'health':2*p,'current':2*p,'weak':int(key(r) in weak) if t['scope']=='primary' else '',
              'raw_top':raw_hit,'actual_screen_miss':0 if len(members)==1 else '',
              'list_miss':1-raw_hit if len(members)==1 else '','probability_eligible':int(t['scope']!='pair')}
        item.update(evaluate(r,t,''))
        item.update(evaluate(r,t,'matched_'))
        for k in ('refusal','alarm','issued','top_hit','hit','l1','valid','recovered','extra'):item['original_'+k]=ref[k]
        if not int(r['matched_low']):
            for k in ('refusal','alarm','issued','top_hit','hit','l1','valid','recovered','extra'):
                assert float(item['matched_'+k])==float(ref[k]),(triple(r),k)
        out.append(item)
    assert len(out)==pred['rows']
    table('cases.csv',out)
    table('failures.csv',[{k:r[k] for k in ('g','row','condition','fold')} for r in out if int(r['failed'])],['g','row','condition','fold'])
    save('score.json',dict(cases_sha256=sha('cases.csv'),rows=len(out),failures=sum(int(r['failed']) for r in out),
                           weak_primary=len(weak),oof=pred['oof'],predicted=sha('predicted.json'),freeze=pred['freeze']))
    stats.update(n=len(out),weak=len(weak),cases=sha('cases.csv'))
