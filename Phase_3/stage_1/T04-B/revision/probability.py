"""Sensitivity of P(D) only. Preserve q, health cut, alerts, ranking and reporting."""
maps=['raw50','cal50','floor50','raw33','cal33','floor33']
def fit(f):
    p=f'routing/f{f}/fit.csv'
    batch=read(checked(p))
    assert obj(checked('routes.json'))['routes'][p]==sha(B/p)
    m=fr['models'][f]
    assert m['p']['a']<1 and m['q']['a']>0 and m['fold']==f
    assert all(int(split[r['g']]['fold'])==(f+2)%3 for r in batch)
    assert len(batch)==len(set(cell(r) for r in batch))==240 and len(set(r['g'] for r in batch))==10
    x=np.array([float(r['logit_d']) for r in batch])
    y=np.array([int(r['target']) for r in batch])
    assert sum(y)==120
    # The constraint a >= 1 binds because the unconstrained solution is below one.
    def deriv(b):return float((expit(x+b)-y).sum()+b)
    b=brentq(deriv,-241,241,xtol=1e-14)
    g=float((expit(x+b)-y)@x)
    assert abs(deriv(b))<1e-9 and g>=0
    q=np.sort([float(r['logit_in']) for r in batch if r['target']=='1'])
    qt=float(expit(q[5]))
    mapped=float(expit(q[5]*m['q']['a']+m['q']['b']))
    assert abs(mapped-m['q_cut'])<1e-14 and int((q<q[5]).sum())==5
    save(f'fit{f}.json',dict(evaluate=f,fit=(f+2)%3,graphs=sorted({r['g'] for r in batch}),n=len(batch),
        a=1.,b=b,gradient_a=g,gradient_b=deriv(b),q_events=sum(int(r['in_list']) for r in batch if r['target']=='1'),
        raw_cut=qt,cal_cut=mapped,source=stamp(),fit_sha=sha(B/p)))
    stats.update(fold=f,fit=len(batch),b=b,q_raw=qt)
def predict():
    fmodels=[obj(f'fit{i}.json') for i in range(3)]
    assert all(m['source']==stamp() and m['evaluate']==i for i,m in enumerate(fmodels))
    data=read(checked('oof.csv'))
    assert len(data)==7200 and set(data[0]).isdisjoint(['scope','member','member2','weak','hit','d','d2','raw_top'])
    out=[]
    for r in data:
        if r['condition']!='geo10':continue
        f=int(r['fold'])
        m=fmodels[f]
        assert r['g'] not in m['graphs'] and split[r['g']]['fold']==str(f)
        raw=float(r['raw_logit_d'])
        cal=float(r['cal_logit_d'])
        assert abs(fr['models'][f]['p']['a']*raw+fr['models'][f]['p']['b']-cal)<1.e-10
        logits=np.array([raw,cal,raw+m['b']])
        probs=expit(np.r_[logits,logits-np.log(2.)])
        assert abs(probs[0]-float(r['raw_d']))<1e-14 and abs(probs[1]-float(r['cal_d']))<1e-14
        assert np.all(probs[3:]<=probs[:3])
        out.append(dict(g=r['g'],row=r['row'],fold=f,**dict(zip(maps,probs))))
    assert len(out)==len({cell(r) for r in out})==1200
    table('predictions.csv',out)
    save('submitted.json',dict(source=stamp(),rows=len(out),freeze=sha(B/'freeze.json'),oof=sha(B/'oof.csv'),
         models=[sha(f'fit{i}.json') for i in range(3)],predictions=sha('predictions.csv'),target='P(D) only; no decisions'))
    stats.update(rows=len(out),maps=6)
def score():
    meta=obj('submitted.json')
    assert meta['source']==stamp()
    check('predictions.csv',meta['predictions'])
    data={cell(r):r for r in read(checked('cases.csv')) if r['condition']=='geo10'}
    pred={cell(r):r for r in read('predictions.csv')}
    assert set(pred)==set(data) and len(pred)==1200
    use=[r for r in data.values() if r['scope']!='pair']
    assert len(use)==1080
    ref={r['scope']:r for r in read(checked('reliability/brier.csv')) if r['event']=='damage'}
    truth=np.array([int(t['scope']!='healthy') for t in use])
    logs=np.array([float(t['raw_logit_d']) for t in use])
    risk=np.array([[float(pred[cell(t)][k]) for k in maps] for t in use])
    loss=(risk-truth[:,None])**2
    idx=np.array([int(r['g'])-25 for r in use])
    folds=np.array([int(r['fold']) for r in use])
    ix=np.random.default_rng(11).integers(0,30,size=(2000,30))
    h=truth==0
    assert int(sum(h))==360
    H=np.array([loss[h&(idx==i)].mean(0) for i in range(30)])
    comparisons=[('cal50','raw50'),('cal33','raw33'),('floor50','raw50'),('floor33','raw33'),
                 ('raw33','raw50'),('cal33','cal50'),('floor33','floor50'),('floor50','cal50'),('floor33','cal33')]
    details=[]
    parts=[]
    checks=[]
    for s in ['primary','strong','d10','d25','d50','d80']:
        ds=np.array([(round(float(t['d'])*100)==int(s[1:])) if s.startswith('d') else t['scope']==s for t in use])
        assert sum(ds)==(180 if s.startswith('d') else 360)
        D=np.array([loss[ds&(idx==i)].mean(0) for i in range(30)])
        assert all((ds&(idx==i)).sum()==sum(ds)//30 for i in range(30))
        for key,w in [('50_50',.5),('67_33',1/3)]:
            # Standardize each graph to a hypothetical class share, then average graphs.
            weighted=(1-w)*H+w*D
            means=weighted.mean(0)
            boot=weighted[ix].mean(1)
            original=int(abs(w-sum(ds)/sum(h|ds))<1e-13)
            for a,b in comparisons:
                i,j=maps.index(a),maps.index(b)
                dv=boot[:,i]-boot[:,j]
                lo,hi=np.percentile(dv,[2.5,97.5])
                row=dict(scope=s,H=int(sum(h)),D=int(sum(ds)),mix=key,damage_weight=w,original_counts=original,
                         test=a,reference=b,test_brier=means[i],ref_brier=means[j],delta=means[i]-means[j],
                         lo=lo,hi=hi,dH=(H[:,i]-H[:,j]).mean(),dD=(D[:,i]-D[:,j]).mean(),draws=len(ix))
                assert abs((1-w)*row['dH']+w*row['dD']-row['delta'])<1.e-13
                if original and (a,b)==('cal50','raw50'):
                    for k,v in [('delta',row['delta']),('delta_lo',lo),('delta_hi',hi),('raw_brier',means[j]),('cal_brier',means[i])]:
                        checks.append(abs(float(ref[s][k])-v))
                details.append(row)
        for group,mask in [('healthy',h),('damage',ds),('damage_high',ds&(logs>2)),('damage_rest',ds&(logs<=2))]:
            for f in (-1,0,1,2):
                x=mask if f<0 else mask&(folds==f)
                n=int(sum(x))
                diff=loss[x,1]-loss[x,0]
                parts.append(dict(scope=s,group=group,fold='all' if f<0 else str(f),n=n,
                     raw_brier=loss[x,0].mean() if n else '',cal_brier=loss[x,1].mean() if n else '',
                     mean_difference=diff.mean() if n else '',contribution=diff.sum()/sum((ds|h) if f<0 else ((ds|h)&(folds==f))),
                     increased_risk=int(sum(risk[x,1]>risk[x,0])),decreased_risk=int(sum(risk[x,1]<risk[x,0]))))
    assert len(checks)==30 and max(checks)<1e-12
    table('brier_sensitivity.csv',details)
    table('decomposition.csv',parts)
    stats.update(cases=len(use),comparisons=len(details),primary_recheck_max=float(max(checks)))
if job.startswith('fit'):fit(int(job[-1]))
elif job=='predict':predict()
else:score()
