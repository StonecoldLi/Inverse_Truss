"""Scoring from frozen outputs. No access to physical model, FE caches, or generation streams."""
def main():
    fold={r['g']:int(r['fold']) for r in rows(P/'split.csv')}
    assert Counter(fold.values())=={0:10,1:10,2:10}
    pred=list(rows(R/'predictions.csv'))
    truth={(r['g'],r['row']):r for r in rows(P/'truth.csv')}
    previous={(r['g'],r['row']):r for r in rows(P/'cases.csv') if r['condition']=='strain' and r['method']=='A0'}
    timing={(r['g'],r['row'],r['condition']):r for r in rows(R/'timing.csv')}
    assert truth.keys()==previous.keys() and len(truth)==1200 and len(timing)==len(pred)==2400
    raw=[]
    for v in pred:
        g,j,arm=v['g'],v['row'],v['condition']
        r=truth[g,j]
        assert fold[g]==int(r['fold'])
        raw.append(dict(**r,**{k:a for k,a in v.items() if k not in ('g','row')},ms=timing[g,j,arm]['ms'],prob_ms=timing[g,j,arm]['prob_ms']))
    cuts={};cutlist=[]
    for arm in ('strain','energy'):
        for f in range(3):
            h=[r for r in raw if r['condition']==arm and r['scope']=='healthy' and fold[r['g']]==(f+1)%3]
            keys=[v['g']+'r'+v['row'] for v in h]
            assert len(keys)==len(set(keys))==120 and len({v['g'] for v in h})==10
            cut=sorted(float(r['score']) for r in h)[114]
            cuts[arm,f]=cut
            cutlist.append(dict(condition=arm,fold=f,cal_fold=(f+1)%3,unused=(f+2)%3,n=120,rank=115,cut=cut,keys='|'.join(keys)))
    table('thresholds.csv',cutlist)
    scored=[];errors=Counter();diffs=[]
    for r in raw:
        g,j,arm=r['g'],r['row'],r['condition']
        cut=cuts[arm,fold[g]]
        truthvec={r[k]:float(r[h]) for k,h in [('member','d'),('member2','d2')] if r[k]}
        above=float(r['score'])>cut;alarm=above and int(r['tol_ok']) and not int(r['failed'])
        rawtop=set(r['top'].split('|')) if r['top'] else set()
        size=int(r['group_n'])
        refusal=size==0 or (alarm and (size>3 or not rawtop))
        show=rawtop if alarm and not refusal else set()
        issued=bool(show and size==1 and r['first'])
        ok=issued and set(truthvec)=={r['first']}
        guess={r['first']:float(r['rate'])} if issued else {}
        l1=sum(abs(truthvec.get(k,0.)-guess.get(k,0.)) for k in sorted(truthvec.keys()|guess.keys()))
        q=dict(**r,cut=cut,above=int(above),alarm=int(alarm),refusal=int(refusal),issued=int(issued),
               raw_top=int(bool(truthvec) and truthvec.keys()<=rawtop),top_hit=int(bool(truthvec) and truthvec.keys()<=show),
               hit=int(ok),wrong=int(issued and not ok),l1=l1,error=abs(float(r['rate'])-float(r['d'])) if ok else '',
               recovered=len(truthvec.keys()&show),extra=len(show-truthvec.keys()),
               inside=int(ok and float(r['lo'])<=float(r['d'])<=float(r['hi'])),
               width=float(r['hi'])-float(r['lo']) if ok else '')
        if arm=='strain':
            orig=previous[g,j]
            for k in 'scope member member2 role fold top first candidates group_n tol_ok failed above alarm refusal issued raw_top top_hit hit recovered extra'.split():
                if str(q[k])!=orig[k]:diffs.append(dict(g=g,row=j,field=k))
            for k in 'score cut rate amplitudes l1 prob lo hi'.split():
                new,old=[[float(v) for v in str(x).split('|') if v] for x in (q[k],orig[k])]
                if len(new)!=len(old) or not np.allclose(new,old,rtol=1e-10,atol=1e-8):diffs.append(dict(g=g,row=j,field=k))
                errors[k]=max([errors[k]]+[abs(x-y) for x,y in zip(new,old)])
        scored.append(q)
    table('mismatches.csv',diffs,['g','row','field'])
    assert not diffs,diffs[:3]
    table('cases.csv',scored)
    table('failures.csv',[{k:r[k] for k in ['g','row','condition']} for r in scored if int(r['failed'])],['g','row','condition'])
    frame=pd.DataFrame(scored)
    for col in 'g row d error width prob failed ms prob_ms'.split():frame[col]=pd.to_numeric(frame[col])
    assert not frame.duplicated(['condition','g','row']).any()
    boot=np.random.default_rng(11).integers(0,30,(2000,30))
    summary=[];pair=[];changes=[];bygraph=[]
    measures=['alarm','raw_top','top_hit','hit','wrong','refusal','l1']
    def pct(z):
        dist=np.mean(z[boot],axis=1)
        return np.quantile(dist,[.025,.975])
    for scope in ['healthy','primary','strong','d10','d25','d50','d80','pair']:
        if scope.startswith('d'):sub=frame[frame.scope.isin(['primary','strong'])&(frame.d==int(scope[1:])*.01)]
        else:sub=frame[frame.scope==scope]
        a,b=[sub[sub.condition==key].set_index(['g','row']).sort_index() for key in ('strain','energy')]
        assert a.index.equals(b.index) and len(a) in (120,180,360)
        arrays=[]
        for z in (a,b):
            if scope not in ('healthy','pair'):assert z.groupby(['g','role','d']).size().eq(2).all()
            stats=z.groupby(level=0)[measures].mean()
            assert len(stats)==30 and z.groupby(level=0).size().nunique()==1
            arrays.append(stats)
            for gid,v in stats.iterrows():bygraph.append(dict(scope=scope,condition=z.condition.iat[0],g=gid,n=len(z)//30,**v.to_dict()))
            r=dict(scope=scope,condition=z.condition.iat[0],n=len(z),failed=z.failed.sum(),recovered=z.recovered.sum(),extra=z.extra.sum(),
                   alarm_conditional=z.top_hit.sum()/z.alarm.sum() if z.alarm.sum() and scope!='healthy' else '',
                   mae_hit=z.error.mean(),inside=z.inside.sum(),intervals=z.width.count(),width_mean=z.width.mean(),
                   ms_median=z.ms.median(),ms_p95=z.ms.quantile(.95),prob_ms_median=z.prob_ms.median(),prob_ms_p95=z.prob_ms.quantile(.95))
            for k in measures:
                lo,hi=pct(stats[k].to_numpy())
                r[k]=z[k].sum() if k!='l1' else z.l1.mean()
                r[k+'_mean']=stats[k].mean()
                r[k+'_lo']=lo;r[k+'_hi']=hi
            if scope!='pair':
                h=frame[(frame.scope=='healthy')&(frame.condition==r['condition'])]
                r['brier_combined']=((h.prob**2).sum()+((1-z.prob)**2).sum())/(len(h)+len(z)) if scope!='healthy' else ''
            else:r['brier_combined']=''
            summary.append({k:(v if pd.notna(v) else '') for k,v in r.items()})
        for k in measures:
            if scope=='healthy' and k not in ('alarm','wrong','refusal','l1'):continue
            diff=b[k]-a[k];mult=1 if k=='l1' else 100
            vals=(arrays[1][k]-arrays[0][k]).to_numpy()*mult
            lo,hi=pct(vals)
            pair.append(dict(scope=scope,metric=k,unit='ratio' if k=='l1' else 'pp',n=len(a),added=int(sum(diff>0)),removed=int(sum(diff<0)),
                             delta=vals.mean(),lo=lo,hi=hi,draws=2000))
        if not scope.startswith('d'):
            for key in a.index[(a.alarm!=b.alarm)|(a.top_hit!=b.top_hit)|(a.hit!=b.hit)]:
                changes.append(dict(scope=scope,g=key[0],row=key[1],**{f'{arm}_{k}':z.at[key,k] for arm,z in [('strain',a),('energy',b)]
                                                                     for k in ['alarm','top','top_hit','hit','score','cut']}))
    table('summary.csv',summary);table('paired.csv',pair);table('switches.csv',changes);table('by_graph.csv',bygraph)
    return dict(legacy=len(previous),maxima=dict(errors),n=len(scored),failures=int(frame.failed.sum()),thresholds=len(cuts))
