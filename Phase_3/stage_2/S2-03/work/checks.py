"""Executor's consistency checks only. No threshold changes or new decisions."""
def verify_sources():
    history={}
    visits=Counter()
    for stage in ['pilot','design','main','extend','generate','submit','collect','score','report']:
        graphs=G if stage in ('main','extend','generate','submit') else ([35,44,53] if stage=='pilot' else
                 [i for i in G if i not in (35,44,53)] if stage=='design' else [0])
        for i in graphs:
            t=obj(pin(ticket(stage,i)))
            for k,h in t['inputs'].items():
                p=ROOT/k
                pin(p,h)
                if not p.is_relative_to(W):
                    assert history.setdefault(k,h)==h
                    visits[k]+=1
            for k,h in t['outputs'].items():pin(ROOT/k,h)
            if stage in ('pilot','design','main','extend','submit'):
                assert not any(k.endswith(('/truth.csv','/labels.csv','/scored.csv')) for k in t['inputs'])
            if stage=='collect':
                assert not any(k.endswith(('/truth.csv','/labels.csv','/frames.npz','/scored.csv')) for k in t['inputs'])
    refs=[S1/'T04-A_Review_KR/conditions.md',A/'modal/README.md',F/'methods.md',S1/'T04-B/lineage/README.md',
          F/'layout.py',F/'axial/design.py',S/'S2-01/key/decision.md',
          *[S/'S2-02/work'/n for n in ['report.py','scoring.py','generate.py']]]
    todo=S/'astra_phase3_stage2_todo_v1.0_20261223.md'
    for p in refs+[todo]:
        pin(p)
        history[key(p)]=inputs[key(p)]
    file(W/'todo_before_S2-03_20261224.txt',todo.read_bytes())
    table(W/'sources.csv',[dict(path=k,sha256=h,receipt_uses=visits[k],purpose='checklist_before' if k==key(todo) else
                     'reference_only' if not visits[k] else 'evaluation_only' if k.endswith('/truth.csv') else
                     'nominal_or_protocol') for k,h in sorted(history.items())])
    side=[]
    lines=refs[0].read_text(encoding='utf-8-sig').splitlines()
    for r,index in zip(['01','05','10','25','50','100'],[140,161,182,224,245,203]):
        line=next(z for z in lines if z.startswith('|geo'+r+' · '+str(index)+'|'))
        v=line.split('|')
        ns=v[3].split('/')
        side.append(dict(cfg='geo'+r,method='A0',row=index,range_p=v[2],primary_n=360,pre=ns[0],alarm=ns[3],
                         top=v[4].split(' ')[0],healthy_n=360,false_alarm=v[5].split(' ')[0],paired=0,source=key(refs[0])))
    assert [int(z['top']) for z in side]==[0,4,6,11,22,40]
    table(W/'history.csv',side)
    return len(history)
def check_sim():
    seeds=set(); streams=Counter()
    cal,val=rows(W/'cuts.csv'),rows(W/'null_check.csv')
    assert len(cal)==len(val)==1710
    for a,b in zip(cal,val):
        assert all(a[k]==b[k] for k in ('cfg','g','cut','model_id','signature','ref'))
        if int(a['alias']):continue
        for i,v in enumerate([a,b],1):
            z=arrays(pin(W/v['path'],v['sha256']))
            p=z['score']
            assert np.isfinite(p).all() and len(p)==int(v['n'])==(9999 if i==1 else 10000)
            seed=[2026122301,i,0 if v['noise_profile']=='main' else 2,0,*map(int,struct.unpack('<IIII',bytes.fromhex(v['model_id'][:32])))]
            assert v['seed']=='|'.join(map(str,seed)) and v['seed'] not in seeds
            seeds.add(v['seed'])
            if i==1:ref=np.sort(p)
            assert ref[9499]==float(v['cut'])
            top=(p>ref[9499]) & z['improved']
            tail=10000-ref.searchsorted(p,side='left')
            assert np.array_equal(top,(tail<=500)&z['improved']) and np.array_equal(top,z['alarm'])
            assert np.array_equal(top & (z['first_n']>3),z['refusal'])
            assert int(top.sum())==int(v['alarms']) and int(z['refusal'].sum())==int(v['refusals'])
            assert (z['n']<=3).all() and int(v['failures'])==0
            streams['models' if i==1 else 'checks']+=1
            streams['cal_n' if i==1 else 'verify_n']+=len(p)
            streams['cal_refusal' if i==1 else 'verify_refusal']+=int(v['refusals'])
            if i==1:
                streams['reuse_01']+=int(v['source'].startswith('01'))
                streams['q2']+=int(v['q']=='2')
                streams['cal_ties_at_cut']+=int(v['equals'])>1
    assert streams['models']==streams['checks']==len(rows(W/'probes.csv'))
    return dict(streams)
def check_results():
    data=rows(W/'scored.csv')
    y={(r['g'],r['j'],r['cfg']):r for r in data}
    labels={(r['g'],r['j']):r for r in rows(W/'labels.csv')}
    selected=['main10_'+a for a in ('z','axis','site','pool','xyz','z3','one')]
    raw={(r['g'],r['j'],r['cfg']):r for r in rows(W/'submitted.csv') if r['cfg'] in selected}
    grid={}
    for r in rows(W/'grid.csv'):
        if r['level']=='all':
            grid[r['cfg'],r['scope'],r['d']]=r
            assert int(r['n'])==dict(healthy=360,primary=360,strong=360,pair=120,grade=180)[r['scope']]
            assert int(r['parents'])==30
        if int(r['parents'])<=2:assert r['top_hit_lo']==r['alarm_lo']==r['l1_lo']==''
    assert len(grid)==57*8 and len(y)==68400 and len(labels)==1200
    paired=rows(W/'paired_overview.csv')
    samples=np.random.Generator(np.random.PCG64(2026122504)).integers(0,30,(10000,30))
    gaps=[]; details=[]; groups=Counter()
    for line in paired:
        if line['scope']!='primary' or line['metric']!='top_hit':continue
        a,b=line['A'],line['B']
        delta=np.zeros(30)
        added=lost=0
        for (gi,j),t in labels.items():
            if t['scope']!='primary':continue
            u,v=y[gi,j,a],y[gi,j,b]
            d=int(u['top_hit'])-int(v['top_hit'])
            delta[int(gi)-25]+=d
            added+=int(d>0)
            lost+=int(d<0)
            if a not in selected or b not in selected:continue
            groups[line['contrast'],'affected']+=int(d!=0)
            groups[line['contrast'],'pre_changed']+=int(u['pre_hit']!=v['pre_hit'])
            if not d and all(u[k]==v[k] for k in ['pre_hit','alarm','unique_hit']):continue
            trace=dict(contrast=line['contrast'],A=a,B=b,g=gi,j=j,case=t['row'],member=t['member'],role=t['role'],
                       min_kN=t['min_kN'],d=t['d'],top_delta=d)
            for side,arm in zip(['A','B'],[a,b]):
                obs=raw[gi,j,arm]
                trace.update({side+'_'+k:obs[k] for k in ['pre','score','cut','alarm','candidates','first','estimate']})
            details.append(trace)
        assert (added,lost)==(int(line['added']),int(line['lost']))
        assert abs(delta.sum()/360-float(line['A_minus_B']))<1e-12
        q=np.percentile(delta[samples].sum(axis=1)/360,[2.5,97.5])
        gap=max(abs(q-np.array([float(line['lo']),float(line['hi'])])))
        assert gap<1.e-12
        gaps.append(gap)
    assert len(gaps)==len(rows(W/'comparisons.csv'))
    table(W/'case_differences.csv',details)
    return dict(keys=len(y),groups=len(grid),contrasts=len(gaps),max_bootstrap_error=max(gaps),trace_rows=len(details),
                top_changes={k:v for (k,m),v in groups.items() if m=='affected'})
def main():
    sources_n=verify_sources()
    mx=check_sim()
    score=check_results()
    gate=obj(W/'submission.json')
    assert gate['at']<obj(W/'score_status.json')['verified_at']
    assert key(W/'submitted.csv') in gate['sha256']
    dump(W/'validation.json',dict(version=engine.VERSION,sources=sources_n,simulations=mx,results=score,
                                 verified_submission=gate['sha256'][key(W/'submitted.csv')],passed=True))
