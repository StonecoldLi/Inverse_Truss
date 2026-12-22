"""Post-submission scoring. No inference code imported."""
from collections import defaultdict
KEY=('g','row')
ARM=['base']+[a+'_'+b for a in ['independent','shared','restricted'] for b in ['active','random','repeat']]
def stream(path):
    pin(path)
    return table(path)
def key(r):return tuple(r[k] for k in KEY)
def arm(r):
    return 'base' if r['strategy']=='base' else r['permission']+'_'+r['strategy']
def ids(s):return s.split('|') if s else []
def ratio(a,b):return a/b if b else None
def summarize_cases(t):
    t=t.copy()
    t['ones']=1
    groups=['arm','scope','cohort']
    blocks=[]
    for axis in ['all','family','scale','design','floor','g','fold','family_scale']:
        col=axis
        if axis=='all':t[col]='all'
        if axis=='family_scale':t[col]=t.family+'_'+t.scale
        q=t.groupby(groups+[col])
        out=q[['trigger','above','tol_ok','alarm','refusal','issued','failed','raw_top','top_hit','wrong','hit','valid',
               'covered','recovered','extra','top_n','raw_n','clipped','candidates','fits','read_add','new_site','used_health_add',
               'online_health_add','switch_add','load_add','acquire_add','read_total','sensors_total','archive_total',
               'archive_sites','archive_frames','archive_loads','initial_n','read_hit_gain','read_hit_loss','alarm_gain','alarm_loss',
               'raw_gain','raw_loss','same_input_flip','same_input_alarm_flip']].sum(min_count=1)
        out['graphs']=q.g.nunique();out['n']=q.size()
        out['median_ms']=q.ms.median();out['p95_ms']=q.ms.quantile(.95)
        out['median_prob_ms']=q.prob_ms.median();out['p95_prob_ms']=q.prob_ms.quantile(.95)
        out['mae_if_hit']=q.error.mean();out['width_if_hit']=q.width.mean()
        out['mean_l1']=q.l1.mean();out['sum_l1']=q.l1.sum();out['mean_brier']=q.brier.mean()
        out['conditional_coverage']=out.covered/out.hit.replace(0,np.nan)
        out['e2e_coverage']=out.covered/out.n
        out['top_after_alarm']=out.top_hit/out.alarm.replace(0,np.nan)
        for k in ['trigger','alarm','top_hit','hit','raw_top','wrong','refusal','valid','failed']:
            out[k+'_rate']=out[k]/out.n
        for k in ['read_add','new_site','used_health_add','online_health_add','switch_add','load_add','acquire_add']:
            out[k+'_per100']=100*out[k]/out.n
        out['signed_candidates_mean']=out.top_n/out.n
        out['raw_candidates_mean']=out.raw_n/out.n
        out['rods_searched_mean']=out.candidates/out.n
        out['fits_mean']=out.fits/out.n
        out['axis']=axis
        out=out.reset_index().rename(columns={col:'level'})
        out['false_alarm']=out.alarm.where(out.scope=='healthy')
        out['false_rate']=out.alarm_rate.where(out.scope=='healthy')
        out['rod_recall']=out.recovered.where(out.scope=='pair')/(out.n*2)
        out['extra_per_case']=out.extra/out.n
        blocks.append(out)
    result=pd.concat(blocks,ignore_index=True)
    frame('strata',result[result.axis!='all'])
    frame('summary',result[result.axis=='all'])
    return result[result.axis=='all'].copy()
def paired_cases(t):
    """All-case and conditional paired ratios. Resample the same graph indices on both arms."""
    pairs=[(arm,'base') for arm in ARM[1:]]
    for p in ['independent','shared','restricted']:
        pairs.extend([(p+'_active',p+'_'+b) for b in ['random','repeat']])
    for mode in ['active','random','repeat']:
        pairs.extend((a+'_'+mode,b+'_'+mode) for a,b in [('shared','independent'),('restricted','shared'),('restricted','independent')])
    metrics=['raw_top','top_hit','alarm','wrong','hit','top_n','l1','read_add']
    store=[];strata=[];gains=[]
    source=t[t.arm=='base'].sort_values(['g','row'])
    for scope in ['healthy','primary','strong','pair']:
        z=source[source.scope==scope].reset_index(drop=True)
        n=4 if scope=='pair' else 12
        assert len(z)==30*n
        work=t[t.scope==scope]
        labels=z.g.to_numpy().reshape(30,n)[:,0]
        index=np.random.default_rng(11).integers(0,30,size=(2000,30))
        mult=np.array([np.bincount(v,minlength=30) for v in index])
        arrays={}
        for k,q in work.groupby('arm'):
            w=q.sort_values(['g','row']).reset_index(drop=True)
            assert z[['g','row','trigger']].equals(w[['g','row','trigger']])
            arrays[k]=w[metrics].to_numpy().reshape(30,n,-1)
        for cohort,mask in [('all',np.ones(len(z),bool)),('trigger',z.trigger==1),('silent',z.trigger==0)]:
            active=np.asarray(mask).reshape(30,n)
            gd=active.sum(axis=1)
            count=int(gd.sum())
            if not count:continue
            boot_n=mult@gd
            valid=boot_n>0
            assert valid.all() or cohort!='all'
            for name,v in arrays.items():
                vals=(v*active[:,:,None]).sum(1)
                means=vals.sum(0)/count
                boot=(mult[valid]@vals)/boot_n[valid,None]
                limits=np.quantile(boot,[.025,.975],axis=0)
                for j,metric in enumerate(metrics):
                    strata.append(dict(scope=scope,cohort=cohort,arm=name,metric=metric,n=count,graphs=int((gd>0).sum()),
                            estimate=means[j],lo=limits[0,j],hi=limits[1,j],draws=int(valid.sum())))
            for a,b in pairs:
                left=arrays[a];right=arrays[b]
                diff=(left-right)*active[:,:,None]
                plus=(diff>0).sum((0,1));minus=(diff<0).sum((0,1))
                vals=diff.sum(1)
                boot=(mult[valid]@vals)/boot_n[valid,None]
                lo,hi=np.quantile(boot,[.025,.975],axis=0)
                for j,m in enumerate(metrics):
                    israte=m in ['raw_top','top_hit','alarm','wrong','hit']
                    units=100 if israte else 1
                    same_both=int(((left[:,:,j]>0)&(right[:,:,j]>0)&active).sum()) if israte else None
                    store.append(dict(scope=scope,cohort=cohort,a=a,b=b,metric=m,unit='pp' if israte else 'native',
                        graphs=int((gd>0).sum()),n=count,positive=int(plus[j]),negative=int(minus[j]),both=same_both,
                        delta=units*vals[:,j].sum()/count,lo=units*lo[j],hi=units*hi[j],draws=int(valid.sum())))
                if cohort=='all':
                    for i,j in np.argwhere(np.any(diff[:,:,[1,2]]!=0,axis=2)):
                        gains.append(dict(g=labels[i],row=int(z.row[i*n+j]),scope=scope,trigger=int(z.trigger[i*n+j]),a=a,b=b,
                                delta_top=int(diff[i,j,1]),delta_alarm=int(diff[i,j,2])))
    frame('intervals',pd.DataFrame(strata));frame('paired',pd.DataFrame(store));frame('switch_keys',pd.DataFrame(gains))
    return pd.DataFrame(strata)
def brier_data(t):
    bins=[];summ=[]
    for scope in ('primary','strong'):
        q=t[t.scope.isin([scope,'healthy'])]
        for name,d in q.groupby('arm'):
            assert len(d)==720
            p=d.prob.to_numpy()
            target=(d.scope==scope).astype(int).to_numpy()
            assert ((p>=0)&(p<=1)).all()
            pos=np.minimum(9,(p*10).astype(int))
            ECE=0.
            for k in range(10):
                ix=pos==k
                pp=float(p[ix].mean()) if ix.any() else None
                tt=float(target[ix].mean()) if ix.any() else None
                bins.append(dict(scope=scope,arm=name,bin=k,n=int(ix.sum()),pred=pp,observed=tt))
                if ix.any():ECE+=abs(pp-tt)*ix.mean()
            summ.append(dict(scope=scope,arm=name,healthy=int((1-target).sum()),target=sum(target),brier=d.brier.mean(),ece=ECE))
    csvout('probability',summ);csvout('reliability',bins)
    # Fixed 10-bin calibration chart. Empty cells omitted, count given by circle area.
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="1040" viewBox="0 0 1180 1040">',
         '<rect width="100%" height="100%" fill="white"/>',
         '<g font-family="Arial, sans-serif" font-size="15" fill="#1e3545">',
         '<text x="22" y="28">Single-member posterior   /   horizontal: predicted   ·   vertical: observed   ·   area: bin count   ·   axes 0–1</text>']
    for i,r in enumerate(summ):
        x=29+230*(i%5);y=65+243*(i//5)
        svg.extend([f'<g transform="translate({x} {y})">',
            f'<text y="0">{r["arm"]}</text>',f'<text y="18">{r["scope"]}  ·  Brier {r["brier"]:.4f}</text>',
            '<rect y="30" width="172" height="172" fill="#f1f5f7" stroke="#526878"/>',
            '<path d="M0 202 L172 30" stroke="#627986" stroke-dasharray="4,4"/>'])
        for m in bins[i*10:i*10+10]:
            if m['n']:svg.append(f'<circle cx="{172*m["pred"]:.2f}" cy="{202-172*m["observed"]:.2f}" r="{.68*np.sqrt(m["n"]):.2f}" fill="#00786c" fill-opacity=".62" stroke="#00554b"><title>n={m["n"]}</title></circle>')
        svg.append('</g>')
    save('reliability.svg',('\n'.join(svg)+'\n</g></svg>\n').encode())

def score():
    pred=table(W/'predictions.csv')
    assert len({(arm(r),*key(r)) for r in pred})==len(pred)==12000
    assert all(0<=float(r['prob'])<=1 and len(ids(r['top']))<=3 for r in pred)
    truth={key(r):r for r in stream(P/'truth.csv')}
    old={key(r):r for r in stream(P/'base.csv') if r['method']=='A0'}
    assert len(old)==len(truth)==1200 and old.keys()==truth.keys()
    h=defaultdict(list)
    for r in pred:
        t=truth[key(r)]
        if t['scope']=='healthy':h[arm(r),(int(t['fold'])+2)%3].append((r['g'],r['row'],float(r['score'])))
    cuts={};records=[]
    for (name,f),v in sorted(h.items()):
        assert len(v)==len(set((g,j) for g,j,s in v))==120
        assert {int(truth[g,j]['fold']) for g,j,s in v}=={(f+1)%3}
        assert all(np.isfinite(s) for g,j,s in v)
        cut=sorted(a[2] for a in v)[114]
        cuts[name,f]=cut
        records.append(dict(arm=name,fold=f,cal_fold=(f+1)%3,unused=(f+2)%3,n=len(v),rank=115,cut=cut,above=sum(s>cut for g,j,s in v),
                graphs='|'.join(sorted({g for g,j,s in v})),keys='|'.join(g+'r'+j for g,j,s in v)))
    assert len(cuts)==30
    csvout('thresholds',records)
    requests={(arm(r),*key(r)):r for r in table(W/'revealed.csv')}
    assert len(requests)==10800
    out=[];cost=[];max_error=0.;match=[]
    for r in pred:
        a=arm(r);k=key(r);f=truth[k];rec=old[k]
        assert (r['g'],r['row'])==k
        real={m:float(d) for m,d in [(f['member'],f['d']),(f['member2'],f['d2'])] if m}
        t=bool(real);pair=len(real)==2
        raw=set(ids(r['top']))
        threshold=cuts[a,int(f['fold'])]
        above=float(r['score'])>threshold
        failed=bool(int(r['failed']));group=int(r['group_n'])
        alarm=above and int(r['tol_ok']) and not failed
        refuse=not failed and (not group or (alarm and (group>3 or not raw)))
        signed=raw if alarm and not refuse else set()
        issue=bool(signed and group==1 and r['first'])
        offered={r['first']:float(r['rate'])} if issue else {}
        hit=bool(t and offered.keys()==real.keys())
        l1=sum(abs(real.get(i,0)-offered.get(i,0)) for i in real.keys()|offered.keys())
        err=l1 if hit else None
        covered=int(hit and float(r['lo'])<=float(f['d'])<=float(r['hi'])) if t and not pair else None
        width=float(r['hi'])-float(r['lo']) if hit else None
        brier=(float(r['prob'])-int(t))**2 if not pair else None
        raw_top=int(t and real.keys()<=raw)
        top_hit=int(t and real.keys()<=signed)
        metrics=dict(cut=threshold,above=int(above),alarm=int(alarm),refusal=int(refuse),issued=int(issue),
                       wrong=int(t and issue and not hit),hit=int(hit),valid=int(hit),raw_top=raw_top,top_hit=top_hit,
                       recovered=len(signed&real.keys()),extra=len(signed-real.keys()),raw_n=len(raw),top_n=len(signed),
                       error=err,l1=l1,width=width,covered=covered,brier=brier)
        if a=='base':
            for u in ['score','cut','rate','amplitudes']:
                oldval=list(map(float,ids(rec[u])))
                newval=list(map(float,ids(str(dict(r,**metrics)[u]))))
                assert len(oldval)==len(newval) and np.allclose(oldval,newval,rtol=1.e-10,atol=1.e-9),(k,u,oldval,newval)
                max_error=max([max_error]+[abs(x-y) for x,y in zip(oldval,newval)])
            for u in 'top first group_n tol_ok above alarm hit raw_top top_hit refusal'.split():
                assert str(dict(r,**metrics)[u])==rec[u],(k,u,r)
            match.append(dict(g=r['g'],row=r['row'],delta_score=float(r['score'])-float(rec['score']),
                              delta_cut=threshold-float(rec['cut']),matched=1))
        old_hit=int(rec['top_hit']);old_raw=int(rec['raw_top']);old_alarm=int(rec['alarm'])
        trig=int(r['trigger'])
        acted=int(a!='base')*trig
        if a=='base':assert trig==int(float(r['score'])>4 and int(r['tol_ok']))
        per=r['permission'];repeat=r['strategy']=='repeat'
        req=requests.get((a,*k),{})
        p,n,q=map(int,[r['p'],r['n'],r['q']])
        c06={'base':p,'independent':n+p,'shared':n,'restricted':q}[per]
        sites={'base':p,'independent':n,'shared':n,'restricted':q}[per]
        extra_site=int(acted and not repeat)
        use=int(acted and not (repeat and per!='independent'))
        work=dict(node=req.get('node',''),eligible=int(req.get('pool',0)),dispersion=req.get('z_span',''),shared=int(req.get('shared',0)),
                  read_add=acted,read_total=2*p+acted,new_site=extra_site,initial_n=p,sensors_total=p+extra_site,
                  used_health_add=use,used_health_total=2*p+use,online_health_add=0,switch_add=0,load_add=0,acquire_add=acted,
                  archive_total=c06+p,archive_sites=sites,archive_frames=2+int(per=='independent'),archive_loads=2,
                  fits=int(r['candidates'])*(1+acted))
        changes=dict(read_hit_gain=max(0,top_hit-old_hit),read_hit_loss=max(0,old_hit-top_hit),
                    raw_gain=max(0,raw_top-old_raw),raw_loss=max(0,old_raw-raw_top),
                    alarm_gain=max(0,int(alarm)-old_alarm),alarm_loss=max(0,old_alarm-int(alarm)),
                    same_input_flip=int(not acted and old_hit!=top_hit),same_input_alarm_flip=int(not acted and old_alarm!=int(alarm)))
        out.append(dict(**{**r,**f},arm=a,**metrics,**work,**changes))
    csvout('base_match',match)
    csvout('cases',out)
    all0=pd.read_csv(W/'cases.csv',dtype={'g':str,'row':int,'member':str,'member2':str,'node':str},float_precision='round_trip')
    j=all0[all0.scope.isin(['primary','strong'])]
    assert (j.groupby(['arm','scope','g','role','d']).size()==2).all() and len(j)==7200
    assert not all0.duplicated(['g','row','arm']).any()
    assert (all0.groupby(['g','row']).trigger.nunique()==1).all()
    assert (all0[all0.trigger==0].groupby(['g','row']).score.nunique()==1).all()
    # Same sensor and same covariance must yield identical outputs, even on distinct strategies.
    j=all0[all0.read_add==1]
    assert (j.groupby(['g','row','node','shared'])[['score','prob']].nunique()==1).all().all()
    frame('failures',all0[all0.failed==1])
    frame('threshold_flips',all0[(all0.same_input_flip==1)|(all0.same_input_alarm_flip==1)])
    tabs=pd.concat([all0.assign(cohort='all'),all0.assign(cohort=np.where(all0.trigger==1,'trigger','silent'))],ignore_index=True)
    summary=summarize_cases(tabs)
    bounds=paired_cases(all0)
    brier_data(all0)
    joint=[]
    for a in ARM:
        def val(scope,col):
            q=bounds[(bounds.arm==a)&(bounds.scope==scope)&(bounds.metric==col)&(bounds.cohort=='all')]
            assert len(q)==1
            return q.iloc[0]
        hh=val('healthy','alarm');tt=val('primary','top_hit')
        joint.append(dict(arm=a,health=360,primary=360,fp=hh.estimate,fp_lo=hh.lo,fp_hi=hh.hi,top=tt.estimate,
                        top_lo=tt.lo,top_hi=tt.hi,point_ok=int(hh.estimate<=.05 and tt.estimate>=.8),
                        interval_ok=int(hh.hi<=.05 and tt.lo>=.8)))
    csvout('targets',joint)
    return dict(scored=len(out),baseline_matched=len(match),max_diff=max_error,thresholds=len(records),
                failures=int(all0.failed.sum()),counterexamples=int(all0.same_input_alarm_flip.sum()))
def verify():
    pins={}
    for before in STAGES[:STAGES.index(phase)]:
        q=obj(W/(before+'.json'))
        for k,v in q['inputs'].items():
            assert pins.setdefault(k,v)==v
        if before in ('choose','submit'):
            assert all(set(z)==set('ids nodes T rho sigma p'.split()) for z in q['cache_reads'].values())
            assert len(q['cache_reads'])==30
        assert q['events']==len(table(W/(before+'_events.csv')))
    for k,v in pins.items():
        assert pin(P/k)==v,k
    initial=table(W/'initial.csv')
    assert len(initial)==1200 and all(len(r['valid'])==2*len(json.loads(r['delta'])) for r in initial)
    r=table(W/'cases.csv')
    assert len(r)==12000 and len({(q['g'],q['row'],q['arm']) for q in r})==12000
    c=table(W/'requests.csv')
    assert len(c)==10800 and len({(q['g'],q['row'],arm(q)) for q in c})==10800
    assert len(table(W/'failures.csv'))==sum(int(q['failed']) for q in r)
    assert len(table(W/'base_match.csv'))==1200 and len(table(W/'thresholds.csv'))==30
    assert (W/'reliability.svg').read_text(encoding='utf-8').endswith('</svg>\n')
    totals={}
    for q in r:
        assert int(q['read_add'])==int(q['arm']!='base')*int(q['trigger'])
        assert int(q['load_add'])==int(q['switch_add'])==0
        if q['arm']=='base':
            totals.setdefault(q['scope'],[]).append(q)
    counts=[sum(int(q['alarm']) for q in totals['healthy'])]+[sum(int(q[k]) for q in totals['primary']) for k in ('alarm','raw_top','top_hit','hit')]
    assert counts==[17,26,14,6,4]
    return dict(pins=len(pins),records=len(r),pre_committed=len(c),base=counts,success=True)
