"""Score after submission. Never executes the estimator or chooses thresholds on target-fold rows."""
def names(s):return set(s.split('|')) if s else set()
def state(v):return (v['g'],v['row'])
def truth(v):
    return {v[k]:float(v[d]) for k,d in [('member','d'),('member2','d2')] if v[k]}
def num(v,k):return int(v[k])
def decision(v,q,cut):
    target=truth(q)
    raw=names(v['top'])
    assert len(raw)<=3 and (not v['first'] or v['first']==v['top'].split('|')[0])
    alarm=int(float(v['score'])>cut and int(v['tol_ok']) and not int(v['failed']))
    refusal=int(not int(v['failed']) and (num(v,'group_n')==0 or (alarm and (num(v,'group_n')>3 or not raw))))
    send=raw if alarm and not refusal else set()
    first=v['first'] if send and num(v,'group_n')==1 else ''
    chosen=int(bool(first))
    hit=int(bool(first) and {first}==set(target))
    err=abs(float(v['rate'])-target[first]) if hit else ''
    predict={first:float(v['rate'])} if chosen else {}
    l1=sum(abs(target.get(k,0.)-predict.get(k,0.)) for k in sorted(set(target)|set(predict)))
    return dict(alarm=alarm,refusal=refusal,issued=chosen,raw_top=int(bool(target) and set(target)<=raw),
        top_hit=int(bool(target) and set(target)<=send),hit=hit,error=err,l1=l1,recovered=len(send&set(target)),extra=len(send-set(target)))
def verify_roster():
    a=rows(A/'truth.csv')
    t={state(v):v for v in a}
    assert len(t)==len(a)==1200
    assert (H/'split.csv').read_bytes()==(A/'split.csv').read_bytes()==(R/'split.csv').read_bytes()
    for g in graphs:
        sub=[v for v in a if v['g']==g]
        assert all(v['fold']==split[g]['fold'] and v['scale']==split[g]['scale'] and v['family']==split[g]['family'] for v in sub)
        assert Counter(v['scope'] for v in sub)==dict(primary=12,strong=12,healthy=12,pair=4)
        for scope,levels in [('primary',[.1,.25]),('strong',[.5,.8])]:
            b=[v for v in sub if v['scope']==scope]
            assert Counter((v['role'],float(v['d'])) for v in b)=={(c,d):2 for c in roles for d in levels}
            assert len({v['member'] for v in b})==6
        assert all(len(truth(v))=={'primary':1,'strong':1,'healthy':0,'pair':2}[v['scope']] for v in sub)
    return t
def thresholds(groups,t,dest=R):
    out=[];cuts={}
    for (c,m),data in sorted(groups.items()):
        assert set(data)==set(t)
        for f in range(3):
            sub=[v for i,v in data.items() if t[i]['scope']=='healthy' and int(t[i]['fold'])==(f+1)%3]
            assert len(sub)==120 and len(set(v['g'] for v in sub))==10
            s=sorted(float(v['score']) for v in sub)
            cuts[c,m,f]=cut=s[114]
            out.append(dict(condition=c,method=m,fold=f,cal_fold=(f+1)%3,unused=(f+2)%3,healthy=len(sub),rank=115,cut=cut,
                above=sum(v>cut for v in s),ties=s.count(cut),keys='|'.join(sorted(v['g']+'r'+v['row'] for v in sub))))
    table(dest/'thresholds.csv',out)
    return cuts
def metrics(a):
    hit=sum(v['hit'] for v in a)
    n=len(a)
    assert n>0
    z={c:sum(int(v[c]) for v in a) for c in ['alarm','refusal','issued','raw_top','top_hit','hit','recovered','extra','failed']}
    usable=a[0]['condition'] not in ('loadplus','loadminus','opp','projbase','projplus','projminus','projopp')
    return dict(n=n,**z,top_after_alarm=z['top_hit']/z['alarm'] if z['alarm'] else '',valid_rate=hit/n if usable else '',
        top_rate=z['top_hit']/n,mae=sum(v['error'] for v in a if v['hit'])/hit if hit and usable else '',
        mean_l1=sum(v['l1'] for v in a)/n if usable else '',amplitude_comparable=int(usable))
def draw(rng,n):return rng.integers(0,n,size=(2000,n))
def ci(x,ix):
    a=np.array(x,dtype=float)
    return list(np.quantile(a[ix].mean(axis=1),[.025,.975]))
def by_graph(a,metric):
    d=defaultdict(list)
    for v in a:d[v['g']].append(int(v[metric]))
    assert len({len(v) for v in d.values()})==1 and list(sorted(d))==graphs
    return np.array([sum(d[g])/len(d[g]) for g in graphs])
def sections(a):
    yield 'all','all',a
    for name in ['fold','scale','family']:
        for code in sorted(set(v[name] for v in a)):
            yield name,code,[v for v in a if v[name]==code]
    if a[0]['scope'] in ('primary','strong'):
        for name in ['role','d']:
            for code in sorted(set(v[name] for v in a)):
                yield name,code,[v for v in a if v[name]==code]
def summarize(scored,idx,dest=R):
    allstats=[];strata=[];by=[]
    for (c,m),vs in sorted(scored.items()):
        health=[v for v in vs.values() if v['scope']=='healthy']
        f=sum(v['alarm'] for v in health)
        flo,fhi=ci(by_graph(health,'alarm'),idx)
        for scope in ('healthy','primary','strong','pair'):
            a=[v for v in vs.values() if v['scope']==scope]
            lo,hi=ci(by_graph(a,'top_hit' if scope!='healthy' else 'alarm'),idx)
            alim=ci(by_graph(a,'alarm'),idx)
            allstats.append(dict(condition=c,method=m,scope=scope,health_n=len(health),false_alarm=f,false_rate=f/len(health),
                fp_low=flo,fp_high=fhi,**metrics(a),lo=lo,hi=hi,alarm_low=alim[0],alarm_high=alim[1],
                current_total=sum(int(v['current']) for v in a),reference_total=sum(int(v['baseline']) for v in a)))
            for field,value,b in sections(a):
                if field=='all':continue
                strata.append(dict(condition=c,method=m,scope=scope,axis=field,level=value,**metrics(b)))
            for g in graphs:
                b=[v for v in a if v['g']==g]
                by.append(dict(condition=c,method=m,scope=scope,g=g,**metrics(b)))
    table(dest/'results.csv',allstats);table(dest/'strata.csv',strata);table(dest/'by_graph.csv',by)
def contrasts(scored,idx):
    ref=('geo10','A0')
    pairs=[]
    for a in scored:
        c,m=a
        for b in dict.fromkeys([ref,(c,'A0'),('geo10',m)]):
            if a!=b:pairs.append((a,b))
    for k in sizes:
        for m in methods:
            for d in ['gain','rand']:pairs.append(((f'{d}{k:02d}',m),(f'geo{k:02d}',m)))
    for d in ('geo','gain','rand'):
        for k,h in zip(sizes[:-1],sizes[1:]):pairs.append(((f'{d}{h:02d}','A0'),(f'{d}{k:02d}','A0')))
    for a,b in [('projplus','loadplus'),('projminus','loadminus'),('projopp','opp'),('projplus','projbase'),('projminus','projbase'),('projopp','projbase')]:
        for m in methods:pairs.append(((a,m),(b,m)))
    out=[]
    for a,b in dict.fromkeys(pairs):
        for scope,col in [('healthy','alarm'),('primary','top_hit'),('primary','alarm'),('strong','top_hit'),('pair','top_hit')]:
            delta=[];plus=minus=both=neither=0
            for i,v in scored[a].items():
                if v['scope']!=scope:continue
                x=v[col];y=scored[b][i][col]
                plus+=x>y;minus+=x<y;both+=bool(x and y);neither+=not(x or y)
                delta.append(dict(g=v['g'],diff=x-y))
            v=by_graph(delta,'diff')
            lo,hi=ci(v,idx)
            out.append(dict(left=a[0],method=a[1],right=b[0],ref_method=b[1],scope=scope,event=col,n=len(delta),
                gained=plus,lost=minus,both=both,neither=neither,delta=v.mean(),low=lo,high=hi))
    table(R/'paired.csv',out)

def bias(scored,cuts,t):
    out=[];detail=[]
    for c in ('geo10','loadplus','loadminus','opp','projbase','projplus','projminus','projopp'):
        ref='projbase' if c.startswith('proj') else 'geo10'
        for method in methods:
            for scope in ('healthy','primary','strong','pair'):
                for regime in ['reuse','matched']:
                    cond=ref if regime=='reuse' else c
                    items=[]
                    for i,v in scored[c,method].items():
                        if v['scope']!=scope:continue
                        z=decision(v,t[i],cuts[cond,method,int(v['fold'])])
                        items.append(dict(**z,failed=v['failed'],condition=c))
                        if scope=='healthy' and regime=='reuse' and z['alarm']!=v['alarm']:
                            detail.append(dict(condition=c,method=method,g=i[0],row=i[1],score=v['score'],ref_condition=ref,
                                ref_cut=cuts[cond,method,int(v['fold'])],matched_cut=v['cut'],ref_alarm=z['alarm'],matched_alarm=v['alarm']))
                    out.append(dict(condition=c,method=method,scope=scope,regime=regime,cut_from=cond,**metrics(items)))
    table(R/'transfer.csv',out);table(R/'threshold_flips.csv',detail)
def historical(scored,cuts,t):
    same=['geo%02d'%k for k in sizes]+['rand%02d'%k for k in sizes]+['fix01','strain','loadplus','loadminus','unknown']
    def name(c):return 'projopp' if c=='unknown' else c
    logrows=[];bad=[];stats={}
    for c in same:
        stats[c]=dict(condition=c,n=0,top_set_changes=0,first_changes=0,alarm_changes=0,decision_changes=0,max_score_gap=0.,max_amp_gap=0.,max_cut_gap=0.)
    for v in rows(A/'thresholds.csv'):
        if v['method']=='A0' and v['condition'] in same:
            st=stats[v['condition']]
            st['max_cut_gap']=max(st['max_cut_gap'],abs(cuts[name(v['condition']),'A0',int(v['fold'])]-float(v['cut'])))
    def amps(v):return dict(zip(v['top'].split('|'),map(float,v['amplitudes'].split('|')))) if v['amplitudes'] else {}
    with (A/'cases.csv').open(encoding='utf-8-sig') as f:
        for v in csv.DictReader(f):
            c=v['condition']
            if c not in same or v['method']!='A0':continue
            i=state(v)
            q=t[i]
            w=scored[name(c),'A0'][i]
            assert all(q[k]==v[k] for k in q)
            assert v['points']==w['points'] and v['current']==w['current'] and v['health']==w['baseline']
            st=stats[c];st['n']+=1
            st['max_score_gap']=max(st['max_score_gap'],abs(float(v['score'])-float(w['score'])))
            aa,bb=amps(v),amps(w)
            st['max_amp_gap']=max([st['max_amp_gap']]+[abs(aa[k]-bb[k]) for k in aa.keys()&bb.keys()])
            if c=='unknown':
                assert not v['amplitudes'] and not v['rate']
                st['max_amp_gap']=''
            different=names(v['top'])!=names(w['top'])
            st['top_set_changes']+=different
            st['first_changes']+=v['first']!=w['first']
            st['alarm_changes']+=int(v['alarm'])!=w['alarm']
            changed=[k for k in ['alarm','refusal','issued','hit','raw_top','top_hit','recovered','extra'] if int(v[k])!=w[k]]
            st['decision_changes']+=bool(changed)
            if changed or different or v['first']!=w['first']:
                bad.append(dict(condition=c,g=i[0],row=i[1],changed='|'.join(changed),old=v['top'],new=w['top']))
    assert all(s['n']==1200 for s in stats.values())
    table(R/'replay.csv',list(stats.values()))
    table(R/'replay_diff.csv',bad,['condition','g','row','changed','old','new'])
    snapshot=[]
    for v in rows(H/'oof.csv'):
        if v['condition']!='geo10':continue
        i=state(v);base=scored['geo10','A0'][i]
        assert names(base['top'])==names(v['top']) and v['first']==base['first']
        assert abs(float(v['score'])-float(base['score']))<1.e-7
        if v['first']:assert abs(float(v['rate'])-float(base['rate']))<1.e-7
        snapshot.append(dict(g=i[0],row=i[1],scope=t[i]['scope'],cut_archive=v['cut'],cut_recalculated=base['cut'],
            alarm_archive=v['alarm'],alarm_A0=base['alarm'],refusal_archive=v['refusal'],refusal_A0=base['refusal'],
            low=v['low'],archive_top_hit=int(bool(truth(t[i])) and set(truth(t[i]))<=names(v['final_top'])),A0_top_hit=base['top_hit']))
    assert len(snapshot)==1200
    table(R/'K4b_comparison.csv',snapshot)
    fp=sum(int(v['alarm_archive']) for v in snapshot if v['scope']=='healthy')
    hits=sum(v['archive_top_hit'] for v in snapshot if v['scope']=='primary')
    assert fp==17 and hits==6
    print('matched history',sum(s['n'] for s in stats.values()),'diffs',len(bad),'K4b',fp,hits,flush=True)
def do_score():
    t=verify_roster()
    groups=defaultdict(dict)
    with (R/'proposal.csv').open(encoding='utf-8') as f:
        for v in csv.DictReader(f):
            k=v['condition'],v['method'];i=state(v)
            assert i not in groups[k] and math.isfinite(float(v['score']))
            assert int(v['n_candidates'])==int(split[i[0]]['members'])
            groups[k][i]=v
    assert len(groups)==108
    cuts=thresholds(groups,t)
    # All scores were filed before the first case label was opened by this pipeline.
    joined=[];failed=[]
    for (c,m),vs in groups.items():
        for i,v in vs.items():
            q=t[i]
            v.update(q)
            cut=cuts[c,m,int(q['fold'])]
            v.update(cut=cut,**decision(v,q,cut))
            if int(v['failed']):failed.append(v)
            joined.append(v)
    table(R/'cases.csv',joined)
    table(R/'failures.csv',failed,list(joined[0]))
    historical(groups,cuts,t)
    bias(groups,cuts,t)
    ix=draw(np.random.default_rng(50321),30)
    summarize(groups,ix)
    contrasts(groups,ix)
    data=groups['geo10','A0']
    fail=sum(v['alarm'] for v in data.values() if v['scope']=='healthy')
    goal=[v for v in data.values() if v['scope']=='primary']
    assert fail==17 and sum(v['alarm'] for v in goal)==26 and sum(v['top_hit'] for v in goal)==6
    assert sum(v['raw_top'] for v in goal)==14 and sum(v['hit'] for v in goal)==4
    dump(R/'score.json',dict(rows=len(joined),proposal_sha=sha(R/'proposal.csv'),cases_sha=sha(R/'cases.csv'),
        upstream_truth=sha(A/'truth.csv'),graphs=30,health=360,primary=360,strong=360,pair=120,failures=len(failed),
        distinct_primary_rods=len({(v['g'],v['member']) for v in goal})))
    print('rows',len(joined),'failures',len(failed))
