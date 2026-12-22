def ids(s):return set(s.split('|')) if s else set()
def metric(r,q,cut):
    truth={k:float(v) for k,v in [(q['member'],q['d']),(q['member2'],q['d2'])] if k}
    raw=ids(r['top']);size=int(r['group_n']);fail=int(r['failed'])
    assert len(raw)<=3 and (not r['first'] or r['first']==r['top'].split('|')[0])
    above=float(r['score'])>cut
    alarm=bool(above and int(r['tol_ok']) and not fail)
    refusal=not fail and (size==0 or (alarm and (size>3 or not raw)))
    show=raw if alarm and not refusal else set()
    issued=bool(show and size==1 and r['first'])
    first=r['first'] if issued else ''
    hit=bool(first and {first}==truth.keys())
    known=r.get('condition')!='unknown'
    error=abs(float(r['rate'])-truth[first]) if hit and known else ''
    est={first:float(r['rate'])} if issued and known else {}
    l1=sum(abs(truth.get(k,0.)-est.get(k,0.)) for k in sorted(truth.keys()|est.keys())) if known else ''
    return dict(cut=cut,above=int(above),alarm=int(alarm),refusal=int(refusal),issued=int(issued),raw_top=int(bool(truth) and truth.keys()<=raw),
        top_hit=int(bool(truth) and truth.keys()<=show),hit=int(hit),error=error,l1=l1,valid=int(hit and known),
        recovered=len(show&truth.keys()),extra=len(show-truth.keys()),in_screen=int(int(r['candidates'])==int(split[q['g']]['members']) or truth.keys()<=ids(r['screen'])) if truth else '')
def evaluate(pred,truth):
    from collections import defaultdict
    h=defaultdict(list)
    def label(r):return truth[r['g'],r['row']]
    for r in pred:
        q=label(r)
        if q['scope']=='healthy':h[r['condition'],r['method'],(int(q['fold'])+2)%3].append((r['g'],r['row'],float(r['score'])))
    cuts={};receipt=[]
    for k,vs in sorted(h.items()):
        cond,method,f=k
        scores=sorted(z[-1] for z in vs)
        assert len(scores)==len(set(z[:2] for z in vs))==120 and np.isfinite(scores).all()
        gg=sorted(set(z[0] for z in vs));assert len(gg)==10 and all(int(split[g]['fold'])==(f+1)%3 for g in gg)
        cut=cuts[k]=scores[114]
        receipt.append(dict(condition=cond,method=method,fold=f,cal_fold=(f+1)%3,unused=(f+2)%3,n=120,rank=115,cut=cut,
            above=sum(s>cut for s in scores),graphs=namesof(gg),keys=namesof(g+'r'+str(j) for g,j,s in vs)))
    out=[]
    for r in pred:
        q=label(r);k=r['condition'],r['method'],int(q['fold'])
        out.append({**q,**r,**metric(r,q,cuts[k])})
    return out,receipt
def check():
    frozen=obj('submitted.json')
    assert frozen['sha']==sha('replay.csv') and frozen['code']==sha('core.py')
    pairs={};tr={};layout={g:[] for g in graphs}
    for r in rows(A/'layout.csv'):
        if r['g'] in layout:layout[r['g']].append(r)
    for g,v in layout.items():
        x=load(A/f'registry/{g}.npz')
        assert len(v)==int(split[g]['p']) and np.array_equal(x['pick'],[int(r['slot']) for r in v])
        for k,r in enumerate(v):
            j=int(r['slot']);assert r['node']==x['node_ids'][j] and int(r['dof'])==3*j+2 and int(r['rank'])==k+1
    for r in rows(A/'private/cases.csv'):
        if r['pool']!='dev' or r['noise']=='clean':continue
        g=r['g'];s=split[g]
        assert r['fold']==s['fold'] and r['parent']==s['parent'] and r['loads']=='C06|W+X'
        k=tuple(r[a] for a in ('g','group','member','member2','d','d2','innovation_id'))
        pairs.setdefault(k,{})[r['noise']]=r['row']
        scope=('primary' if float(r['d']) in [.1,.25] else 'strong') if r['kind']=='single' else r['kind']
        tr[g,r['row']]=dict(g=g,row=r['row'],fold=s['fold'],scale=s['scale'],family=s['family'],design=s['design'],
              floor=sum(float(s[k])==.01 for k in ['sigma_C06','sigma_WX']),scope=scope,
              **{k:r[k] for k in ('role','member','member2','d','d2')})
    assert len(pairs)==1200 and len(tr)==2400
    cross=[dict(g=k[0],row=v['main'],fixed_row=v['fixed']) for k,v in pairs.items()]
    table('noise_keys.csv',cross)
    old={(r['g'],r['row'],r['method']):r for r in rows(B/'eval/cases.csv') if r['pool']=='dev' and r['method'] in ('A0','Simple','P10')}
    pred=[]
    for r in rows('replay.csv'):
        if (r['g'],r['row']) in tr:pred.append(dict(r,condition='geo10' if old[r['g'],r['row'],r['method']]['noise']=='main' else 'fix01'))
    out,cuts=evaluate(pred,tr)
    assert len(old)==len(out)==7200
    errors=[];maxima=Counter()
    for r in out:
        k=r['g'],r['row'],r['method'];a=old[k]
        for name in 'g row fold scope member member2 role method top first group_n tol_ok alarm raw_top top_hit hit refusal candidates'.split():
            if str(r[name])!=a[name]:errors.append(dict(g=k[0],row=k[1],method=k[2],field=name,new=r[name],old=a[name]))
        for name in 'd d2 rate amplitudes score cut l1'.split():
            x,y=[list(map(float,z[name].split('|'))) if isinstance(z[name],str) and z[name] else ([] if z[name]=='' else [float(z[name])]) for z in (r,a)]
            err=max([abs(v-w) for v,w in zip(x,y)]+[0])
            maxima[name]=max(maxima[name],err)
            if len(x)!=len(y) or not np.allclose(x,y,rtol=1e-10,atol=1e-9):errors.append(dict(g=k[0],row=k[1],method=k[2],field=name,new=r[name],old=a[name]))
    table('replay_mismatch.csv',errors,'g row method field new old'.split())
    assert not errors,(len(errors),errors[:3])
    keys={}
    for a in rows(B/'eval/calibration_keys.csv'):
        if a['pool']=='dev' and a['method'] in ('A0','P10','Simple'):
            keys.setdefault((a['method'],a['noise'],a['eval_fold']),set()).add(a['g']+'r'+a['row'])
    for c in cuts:assert ids(c['keys'])==keys[c['method'],'main' if c['condition']=='geo10' else 'fixed',str(c['fold'])]
    table('base_cuts.csv',cuts)
    base=[r for r in out if r['condition']=='geo10']
    assert {(q['g'],q['row']) for q in base}=={(r['g'],r['row']) for r in cross}
    table('base.csv',base)
    table('truth.csv',[tr[g,j] for g,j in sorted({(q['g'],q['row']) for q in base},key=lambda t:(t[0],int(t[1])))])
    results={}
    for m in ('A0','Simple','P10'):
        h=[r for r in base if r['method']==m and r['scope']=='healthy']
        d=[r for r in base if r['method']==m and r['scope']=='primary']
        assert len(h)==len(d)==360
        results[m]=[sum(r['alarm'] for r in h)]+[sum(r[k] for r in d) for k in ('alarm','raw_top','top_hit','hit')]
    assert results['A0']==[17,26,14,6,4] and results['Simple'][3]==7 and results['P10'][3]==9
    write('original_contrasts.csv',(B/'eval/headline.csv').read_bytes())
    report=dict(passed=True,time=now(),scores=len(out),cuts=len(cuts),maxdiff=dict(maxima),main=results,sha={k:sha(k) for k in ('truth.csv','base.csv','replay.csv','base_cuts.csv','noise_keys.csv')})
    dump('baseline.json',report);return results
