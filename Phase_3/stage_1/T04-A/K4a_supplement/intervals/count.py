"""Score from original frozen case records, not the revision's scored table. Called only by verify.py."""
def count():
    frozen={key(r):r for r in rows(T/(R+'interval_sets.csv'))}
    assert len(frozen)==18000
    groups=defaultdict(list);seen=set();events=[];moved=[]
    for suite,filename in [('main','cases.csv'),('action',A+'cases.csv')]:
        for r in rows(T/filename):
            if suite=='main' and r['method']!='A0':continue
            g,i,arm=k=key(r)
            assert k not in seen and g in graphs
            seen.add(k)
            hp=suite=='action' or arm in targets
            if hp:
                z=frozen.pop(k)
                assert all(z[f]==r[f] for f in ['first','rate','lo','hi'])
            if r['scope'] not in ['primary','strong']:continue
            d=float(r['d']);estimate=float(r['rate']) if r['rate'] else None
            alarm=float(r['score'])>float(r['cut']) and r['tol_ok']=='1' and not int(r['failed'])
            issue=alarm and int(r['group_n'])==1 and r['refusal']=='0' and bool(r['first'])
            correct=issue and r['member']==r['first']
            valid=correct and arm!='unknown'
            assert [alarm,issue,correct,valid]==list(map(int,[r['alarm'],r['issued'],r['hit'],r['valid']]))
            lo=hi=l=h=None
            if valid:
                lo,hi=map(float,[r['lo'],r['hi']]);assert 0<lo<hi<.8
                if hp:l,h=json.loads(z['sets'])[0]
            case=dict(g=g,row=i,suite=suite,arm=arm,member=r['member'],d=d,correct=int(correct),valid=int(valid),
                      estimate=estimate if valid else None,et_lo=lo,et_hi=hi,hpd_lo=l,hpd_hi=h,et=int(valid and lo<=d<=hi) if arm!='unknown' else None,
                      hpd=int(valid and l<=d<=h) if hp else None)
            for level in (r['scope'],'d'+str(round(100*d))):groups[suite,arm,level].append(case)
            if valid and hp:
                events.append(case)
                if case['et']!=case['hpd']:moved.append(case)
    assert not frozen and len(seen)==51600 and sum(len(x) for x in groups.values())==2*30960
    assert {(key(t),t['et'],t['hpd']) for t in rows(T/(R+'changes.csv'))}=={(key(t),str(t['et']),str(t['hpd'])) for t in moved}
    ref=lambda p:{tuple(t[f] for f in ('suite','arm','level')):t for t in rows(T/(R+p))}
    et=ref('coverage.csv');hpd=ref('paired.csv')
    assert len(et)==len(groups)==258 and len(hpd)==90
    ix=np.random.default_rng(11).integers(0,30,size=(2000,30));weights=np.eye(30)[ix].sum(axis=1)
    out=[];diffs=[];tested=0;maxdiff=0.
    average=lambda z:float(np.mean(z)) if z else None
    for k,subset in sorted(groups.items()):
        suite,arm,level=k;n=len(subset)
        assert n==(180 if level.startswith('d') else 360) and Counter(x['g'] for x in subset)==Counter({g:n//30 for g in graphs})
        z=[x for x in subset if x['valid']];m=len(z)
        record=dict(suite=suite,arm=arm,level=level,n=n,correct=sum(x['correct'] for x in subset),valid=m,
                    mae=average([abs(x['estimate']-x['d']) for x in z]),et_max_hi=max([x['et_hi'] for x in z],default=None))
        for col in ('et','hpd'):
            if subset[0][col] is None:continue
            total=sum(x[col] for x in subset)
            record.update({col+'_inside':total,col+'_conditional':total/m if m else None,col+'_e2e':total/n,
                           col+'_width':average([x[col+'_hi']-x[col+'_lo'] for x in z])})
        if k in hpd:
            delta=np.array([sum(r['hpd']-r['et'] for r in subset if r['g']==g) for g in graphs])
            q=np.quantile((weights@delta)*100/n,[.025,.975])
            record.update(hpd_at_upper=sum(r['hpd_hi']==.8 for r in z),gain=sum(r['hpd']>r['et'] for r in z),
                     loss=sum(r['et']>r['hpd'] for r in z),delta_pp=float(100*delta.sum()/n),
                     lo_pp=float(q[0]),hi_pp=float(q[1]),graphs=30,draws=2000)
        for source in [et,hpd]:
            if k not in source:continue
            for name,v in source[k].items():
                if name in ('suite','arm','level'):continue
                tested+=1
                if v=='' or record.get(name) is None:
                    if not (v=='' and record.get(name) is None):diffs.append(dict(suite=suite,arm=arm,level=level,metric=name,frozen=v,recomputed=record.get(name)))
                else:
                    err=abs(float(v)-record[name]);maxdiff=max(maxdiff,err)
                    if err>1e-10:diffs.append(dict(suite=suite,arm=arm,level=level,metric=name,frozen=v,recomputed=record[name]))
        out.append(record)
    table('discrepancies.csv',diffs,'suite arm level metric frozen recomputed'.split())
    assert not diffs,diffs[:3]
    table('summary.csv',out);table('valid_pairs.csv',events);table('changed_keys.csv',moved)
    return dict(keys=len(seen),single=30960,et_groups=len(et),hpd_groups=len(hpd),checked_cells=tested,max_diff=maxdiff,valid_pairs=len(events),
                changed=len(moved),gained=sum(x['hpd'] for x in moved),lost=sum(x['et'] for x in moved))
