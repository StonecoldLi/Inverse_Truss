def score():
    key=lambda r:(int(r['g']),int(r['row']),r['condition'])
    receipt=json.loads(read(sorted(D.glob('physical_*.json'))[-1]))
    assert receipt['ok'] and receipt['outputs']['predictions.csv']==sha(read(D/'predictions.csv'))
    old={key(a):a for a in rows(R/'cases.csv')};z={key(a):a for a in rows(D/'predictions.csv')}
    truth={(int(a['g']),int(a['row'])):a for a in rows(P/'truth.csv')}
    fold={int(a['g']):int(a['fold']) for a in rows(P/'split.csv')}
    assert old.keys()==z.keys() and len(z)==2400
    cuts=[];tt={};scored=[];bad=[];paired=[];checks=[]
    timing={key(r):r for r in rows(R/'timing.csv')}
    extra={key(r):float(r['ms']) for r in rows(D/receipt['result']['timing'])}
    for r in rows(R/'thresholds.csv'):
        arm=r['condition'];f=int(r['fold']);a=(f+1)%3
        use=[i for i in z if i[2]==arm and truth[i[:2]]['scope']=='healthy' and fold[i[0]]==a]
        assert len(use)==120 and {str(g)+'r'+str(j) for g,j,_ in use}==set(r['keys'].split('|'))
        t=np.partition([float(z[i]['score']) for i in use],114)[114]
        assert abs(t-float(r['cut']))<1e-7
        cuts.append(dict(condition=arm,fold=f,cal=a,n=120,rank=115,cut=t,old=r['cut'],error=abs(t-float(r['cut'])),keys=r['keys']))
        tt[arm,f]=t
    assert len(tt)==6
    lookup={}
    for i,v in z.items():
        g,j,arm=i;s=truth[g,j];o=old[i];raw=set(filter(None,v['top'].split('|')))
        score=float(v['score']);tol=int(v['tol_ok']);cut=tt[arm,fold[g]]
        alarm=score>cut and tol==1;refusal=int(v['group_n'])==0 or (alarm and not raw)
        show=raw if alarm and not refusal else set()
        true={s[a]:float(s[b]) for a,b in [('member','d'),('member2','d2')] if s[a]}
        issued=bool(v['first'] and show);hit=issued and set(true)=={v['first']}
        pred={v['first']:float(v['rate'])} if issued else {}
        l1=sum(abs(true.get(k,0)-pred.get(k,0)) for k in sorted(set(pred)|set(true)))
        out=dict(alarm=int(alarm),refusal=int(refusal),raw_top=int(bool(true) and set(true)<=raw),top_hit=int(bool(true) and set(true)<=show),hit=int(hit),wrong=int(issued and not hit),l1=l1)
        ds=abs(score-float(o['score']));amps=[float(x) for x in v['amplitudes'].split('|') if x];prior=[float(x) for x in o['amplitudes'].split('|') if x]
        da=max([0.]+[abs(a-b) for a,b in zip(amps,prior)])
        for k in ['first','top','group_n','tol_ok']:
            if o[k]!=v[k]:bad.append(dict(g=g,row=j,condition=arm,field=k))
        for k,x in dict(**out,score=score).items():
            if not np.isclose(float(o[k]),x,rtol=1e-10,atol=1e-7):bad.append(dict(g=g,row=j,condition=arm,field=k))
        assert da<1e-7 and len(amps)==len(prior)
        rec=dict(g=g,row=j,condition=arm,scope=s['scope'],d=float(s['d']),fold=fold[g],score=score,score_abs=ds,score_norm=ds/max(1,float(o['score'])),amp_error=da,**out)
        scored.append(rec);lookup[i]=rec
    table('failures',bad,['g','row','condition','field']);assert not bad,bad[:4]
    def sub(r,scope):return (r['scope'] in ('primary','strong') and abs(r['d']-int(scope[1:])/100)<1e-10) if scope.startswith('d') else r['scope']==scope
    draws=np.random.default_rng(11).integers(0,30,(2000,30))
    for r in rows(R/'paired.csv'):
        k=r['metric'];scope=r['scope'];mul=100 if k!='l1' else 1
        v=np.array([lookup[g,j,'energy'][k]-a[k] for (g,j,t),a in sorted(lookup.items()) if t=='strain' and sub(a,scope)])
        assert len(v)==int(r['n'])
        vals=v.reshape(30,-1).mean(1)*mul;lo,hi=np.quantile(vals[draws].mean(1),[.025,.975])
        assert np.allclose([vals.mean(),lo,hi],[float(r[a]) for a in ('delta','lo','hi')],atol=1e-8,rtol=0)
        assert (int((v>0).sum()),int((v<0).sum()))==(int(r['added']),int(r['removed']))
        paired.append(dict(scope=scope,metric=k,n=len(v),gain=(v>0).sum(),loss=(v<0).sum(),delta=vals.mean(),lo=lo,hi=hi,unit=r['unit']))
    for r in rows(R/'summary.csv'):
        scope=r['scope'];arm=r['condition']
        ids=[i for i,a in lookup.items() if i[2]==arm and sub(a,scope)]
        counts={k:sum(lookup[i][k] for i in ids) for k in ['alarm','top_hit','raw_top','hit','wrong','refusal']}
        assert all(int(r[k])==value for k,value in counts.items())
        m,p95=np.quantile([extra[i] for i in ids],[.5,.95])
        oldcost={}
        for met in ['ms','prob_ms']:
            med,high=np.quantile([float(timing[i][met]) for i in ids],[.5,.95])
            assert np.allclose([med,high],[float(r[met+'_median']),float(r[met+'_p95'])],rtol=1e-10)
            oldcost[met+'_median']=med;oldcost[met+'_p95']=high
        checks.append(dict(scope=scope,condition=arm,n=len(ids),**counts,**oldcost,check_ms=m,check_ms_p95=p95))
    table('scored',scored);table('cuts',cuts);table('paired',paired);table('totals',checks)
    return dict(n=len(scored),cuts=len(tt),checks=len(checks),pairs=len(paired),max_score_abs=max(r['score_abs'] for r in scored),max_score_norm=max(r['score_norm'] for r in scored),max_amp=max(r['amp_error'] for r in scored),failures=len(bad))
