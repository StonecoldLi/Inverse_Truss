"""After score freeze. Independent controls on channels and candidate fitting, plus hard-case tables."""
from scipy.integrate import quad
def audit():
    assert sha('cases.csv')==obj('score.json')['sha'] and sha('freeze.json')==obj('score.json')['submission']
    for k,h in obj('freeze.json').items():assert sha(k)==h
    for k,h in obj('baseline.json')['sha'].items():assert sha(k)==h
    for k in ['results','failures']:write(k+'.csv',Path('stat/'+k+'.csv').read_bytes())
    local('experiment.py');local('inference.py')
    c=rows('cases.csv')
    scoremap={(r['g'],r['row'],r['method'],r['condition']):r for r in c}
    assert len(scoremap)==len(c)==111600
    delta=[(i,r['g'],r['row'],r['method'],a['l1'],r['l1']) for i,(a,r) in enumerate(zip(rows('history/base.csv'),rows('base.csv')))
           if abs(float(a['l1'])-float(r['l1']))>1e-12]
    assert all(scoremap[g,j,m,'geo10']['scope']=='pair' for i,g,j,m,x,y in delta)
    table('l1_correction.csv',[dict(g=g,row=j,method=m,before=x,after=y) for i,g,j,m,x,y in delta])
    prior={};errors=[]
    fx={(r['g'],r['fixed_row']):r['row'] for r in rows('noise_keys.csv')}
    controls=[]
    for r in rows(B/'eval/cases.csv'):
        if r['pool']!='dev':continue
        g,j,m=r['g'],r['row'],r['method'];lab='geo10' if r['noise']=='main' else 'fix01'
        if lab=='fix01':j=fx[g,j]
        if m in ('A0','Simple','P10'):
            v=scoremap[g,j,m,lab]
            assert all(v[k]==r[k] for k in ['g','first','top','member','member2','hit','top_hit','raw_top','alarm','scope','fold','refusal'])
            if m=='A0':
                for k in ['prob','lo','hi']:
                    if r[k]!='':errors.append(abs(float(v[k])-float(r[k])))
        if r['noise']=='main' and m in ('B','C10','A0','Simple','P10'):
            if g=='25' and j=='6':
                controls.append({k:r[k] for k in ['g','row','seed','method','member','d','top','in_screen','score','cut','top_hit']})
            if m=='A0' and r['scope']=='primary':prior[g,j]=float(r['D0'])
    assert max(errors)<1e-7 and len(prior)==360
    table('screen_control.csv',controls)
    hard=[];survival=[]
    for k in ['weak','other','screen','support','pair']:
        subset=[r for r in c if (k in ('weak','other') and r['scope']=='primary' and (prior[r['g'],r['row']]<=1)==(k=='weak'))
            or (k=='screen' and r['g']=='25' and r['row']=='6') or (k=='support' and r['condition']=='support') or (k=='pair' and r['scope']=='pair')]
        sel=['g','row','method','condition','scope','member','member2','d','d2','top','in_screen','raw_top','alarm','top_hit','hit','recovered','extra','refusal','failed']
        frame=pd.DataFrame([{**{z:r[z] for z in sel},'D0_original':prior.get((r['g'],r['row']))} for r in subset])
        frame['group']=k
        for col in 'alarm raw_top top_hit hit recovered extra refusal failed'.split():frame[col]=frame[col].astype(int)
        grp=frame.groupby(['condition','method','scope','group'])
        counts=grp[['alarm','raw_top','top_hit','hit','recovered','extra','refusal','failed']].sum()
        counts['n']=grp.size();counts['graphs']=grp.g.nunique()
        hard.append(counts.reset_index());survival.append(frame)
    assert sum(v<=1 for v in prior.values())==318
    write('hard_groups.csv',pd.concat(hard).to_csv(index=False,line_terminator='\n').encode('utf-8-sig'))
    write('hard_keys.csv',pd.concat(survival).to_csv(index=False,line_terminator='\n').encode('utf-8-sig'))
    invalid=[]
    for err in ['hidden','nan','invalid','wrong_axis','nonpositive']:
        yy=dict(delta_mm=np.ones((2,1)),valid=np.ones((2,1),dtype=bool),sigma_mm=np.ones(1))
        if err=='hidden':yy['truth']=0
        if err=='nan':yy['delta_mm'][0]=np.nan
        if err=='invalid':yy['valid'][0]=False
        if err=='wrong_axis':yy['sigma_mm']=np.ones(2)
        if err=='nonpositive':yy['sigma_mm'][0]=0.
        try:validate(yy)
        except AssertionError:invalid.append(err)
    assert len(invalid)==5
    equal=[];spots=[];dyn=[];costs_same=[];first_pass=[];rawtime=[]
    for g in graphs:
        x=cache_load(g);p=int(x['p']);s=x['sigma'];n=len(x['nodes']);ids=x['ids'];m=len(ids)
        shape=x['delta'].shape
        assert shape==(40,n,2)
        assert len({(n*v+99)//100 for v in [1,5,10,25,50,100]})==6
        orig=load(A/f'replay/{g}.npz')
        assert np.array_equal(x['delta'][:,:p],orig['delta_mm'][x['row']])
        perm=np.argsort(x['rand'])
        assert np.array_equal(x['T'][:,x['rand']][:,perm],x['T'])
        assert np.array_equal(x['delta'][:,x['rand']][:,perm],x['delta'])
        for name,ok in [('fix01',np.all(s==.01)),('prop05',np.all(s>.01)),('rand100',True)]:
            if not ok:continue
            alt='geo10' if name!='rand100' else 'geo100'
            if name!='rand100':
                assert np.array_equal(x[name],x['delta'][:,:p]) and np.allclose(x[name+'_sd'],s,rtol=1e-12,atol=0)
            for row in x['row'].astype(str):
                for method in ['A0','Simple','P10']:
                    u,v=[scoremap[g,row,method,k] for k in [alt,name]]
                    assert np.isclose(float(u['score']),float(v['score']),atol=1e-9,rtol=1e-9)
                    assert u['top']==v['top'] and u['tol_ok']==v['tol_ok']
                    equal.append(dict(g=g,row=row,method=method,standard=alt,other=name,scope=u['scope'],top=u['top'],
                        score1=u['score'],score2=v['score'],threshold1=u['cut'],threshold2=v['cut'],alarm1=u['alarm'],alarm2=v['alarm'],
                        changed=int(u['alarm']!=v['alarm']),changed_hit=int(u['top_hit']!=v['top_hit'])))
        for label,Y,T,cost in conditions(x):
            # Full budget replay, first case of each other design. Preserve all members of each tie.
            h=x['rho'];a=np.einsum('ij,ij->i',T,T)
            for i in range(40 if label.startswith(('budget','repeat')) else 1):
                row=str(x['row'][i]);ref=scoremap[g,row,'A0',label]
                b=T@Y[i];c0,d=coef(a,b,h);z=np.linalg.norm(Y[i])
                residual=np.linalg.norm(Y[i]-c0[:,None]*T,axis=1)
                r,_=rank(residual,d,z,np.arange(m),ids)
                ds=abs(r['score']-float(ref['score']))
                assert set(ref['top'].split('|'))==set(r['top'].split('|')) and np.isclose(r['score'],float(ref['score']),atol=1e-7,rtol=1e-10),(label,g,ds)
                assert r['first']==ref['first'] and r['group_n']==int(ref['group_n']) and r['tol_ok']==int(ref['tol_ok'])
                assert int(r['score']>float(ref['cut']) and r['tol_ok'])==int(ref['alarm'])
                if ref['top']:
                    for j1,j2 in zip(r['top'].split('|'),ref['top'].split('|')):
                        if j1!=j2:assert abs(residual[list(ids).index(j1)]-residual[list(ids).index(j2)])<=1.e-7+1.e-10*z
                    if label!='unknown':
                        def aligned(t):return sorted(zip(t['top'].split('|'),map(float,t['amplitudes'].split('|'))))
                        assert all(k1==k2 and abs(d1-d2)<1.e-8 for (k1,d1),(k2,d2) in zip(aligned(r),aligned(ref)))
                spots.append(dict(g=g,row=row,condition=label,abs_score=ds,match=1,order_changed=int(r['top']!=ref['top']),direct=r['top'],submitted=ref['top'],group_n=r['group_n']))
            if label in ['repeat_shared','repeat_ind']:
                shared=label=='repeat_shared'
                Q=np.linalg.inv(np.array([[2,int(shared)],[int(shared),2]])*s[0]**2)
                z=np.stack((x['delta'][:,:6,0],x['repeat' if shared else 'repeat_ind'][:,:6]),-1)
                expected=np.einsum('rpi,ij,rpj->r',z,Q,z)
                assert np.allclose((Y*Y).sum(1),expected,rtol=1e-10)
                raw=x['T'][:,:6,0]
                assert np.allclose(a,(raw**2).sum(1)*Q.sum(),rtol=1e-10)
                assert np.allclose(Y@T.T,(z@Q).sum(2)@raw.T,rtol=1e-10,atol=1e-8)
            if g=='45' and (label.startswith(('geo','rand')) or label=='strain'):
                for r in rows(A/'private/cases.csv'):
                    if r['kind']!='blind':continue
                    j=int(r['i']);dd=float(r['d'])
                    y=T[j]*dd/(1-dd*h[j])
                    verdict=fit(y,pack(T,h),ids,True)[0]['A0']
                    first_pass.append(dict(g=g,row=r['row'],condition=label,member=ids[j],d=dd,signal=np.linalg.norm(y),
                        top=verdict['top'],unique=int(verdict['first']==ids[j]),gain_pass=verdict['tol_ok']))
        # Additional same-algorithm timings, standardizing matvec and residual evaluation across prefixes.
        for label,Y,T,cost in conditions(x):
            if label not in ('geo01','geo05','geo10','geo25','geo50','geo100'):continue
            h=x['rho'];a=np.einsum('ij,ij->i',T,T)
            for i,day in enumerate(x['row']):
                start=tic();y=Y[i];z=np.linalg.norm(y);b=T@y;c0,d=coef(a,b,h)
                rr,_=rank(np.sqrt(np.maximum(0,z**2+c0*(a*c0-2*b))),d,z,np.arange(m),ids)
                total=elapsed(start)
                v=scoremap[g,str(day),'A0',label]
                assert rr['top']==v['top'] and np.isclose(rr['score'],float(v['score']),rtol=1e-10,atol=1e-8)
                rawtime.append(dict(g=g,row=day,condition=label,scope=v['scope'],ms=total))
        # Rebuild one visible pair per graph. Integrate the original model directly in d on the issued rod.
        arr=load(f'modal/data/{g}.npz')
        for label in ['freq','shape','joint']:
            j=next((i for i,row in enumerate(arr['row']) if scoremap[g,str(row),'A0',label]['first']),None)
            if j is None:
                assert all(not scoremap[g,str(row),'A0',label]['lo'] for row in arr['row'])
                dyn.append(dict(g=g,row='',condition=label,first='',score_error='',mass=''))
                continue
            row=str(arr['row'][j]);k=list(x['row'].astype(str)).index(row)
            rec=scoremap[g,row,'A0',label];bar=list(ids).index(rec['first'])
            use=arr['valid'][j];y=[];w=[]
            for name,mask in [('freq',use),('shape',np.repeat(use,p))]:
                if label in (name,'joint'):
                    y.extend(arr[name+'_y'][j,mask]);w.extend(arr[name+'_T'][bar,mask])
            y=np.array(y);w=np.array(w)
            ys=(x['delta'][k,:p]/(np.sqrt(2)*s)).ravel() if label=='joint' else np.zeros(1)
            ts=(x['T'][bar,:p]/(np.sqrt(2)*s)).ravel() if label=='joint' else np.zeros(1)
            norm=y@y+ys@ys
            def improve(d):
                delta=ys-ts*d/(1-d*x['rho'][bar]);e=y-w*d
                return norm-delta@delta-e@e
            d=float(rec['rate']);best=improve(d)
            assert abs(best-float(rec['score']))<1e-6*max(1,best)
            assert max(improve(v) for v in np.linspace(0,.8,161))<=best+1e-6
            lo,hi=map(float,[rec['lo'],rec['hi']])
            def integral(left,right):
                # bracket the posterior support using the supplied interval and mode; independent adaptive rule
                bnds=sorted(set(v for v in [lo,hi,d] if left<v<right))
                return quad(lambda a:np.exp(.5*(improve(a)-best)),left,right,points=bnds,epsabs=1e-14,limit=300)[0]
            mass=integral(lo,hi)/integral(0,.8)
            assert abs(mass-.95)<1e-6,(g,label,mass)
            dyn.append(dict(g=g,row=row,condition=label,first=ids[bar],score_error=abs(best-float(rec['score'])),mass=mass))
    assert len(equal)==6600 and len(first_pass)==468 and len(spots)==5580 and len(dyn)==90
    table('same_inputs.csv',equal);table('noiseless_F1.csv',first_pass);table('static_checks.csv',spots)
    table('modal_intervals.csv',dyn)
    if not Path('comparable_timing.csv').exists():table('comparable_timing.csv',rawtime)
    else:
        prev=rows('comparable_timing.csv')
        assert len(prev)==len(rawtime) and all((r['g'],r['row'],r['condition'])==(t['g'],str(t['row']),t['condition']) for r,t in zip(prev,rawtime))
        rawtime=[dict(r,ms=float(r['ms'])) for r in prev]
    f=pd.DataFrame(rawtime);f=f[f.scope=='primary'];q=f.groupby('condition').ms
    z=pd.DataFrame(dict(n=q.size(),median=q.median(),p95=q.quantile(.95))).reset_index()
    write('comparable_cost.csv',z.to_csv(index=False,line_terminator='\n').encode('utf-8-sig'))
    return dict(official_rows=7200,posterior_fields=len(errors),max_posterior_diff=max(errors),same_inputs=len(equal),changed=sum(i['changed'] for i in equal),
            hit_changes=sum(i['changed_hit'] for i in equal),weak=318,controls=invalid,L1_repaired=len(delta),noiseless=len(first_pass),
            static_checks=len(spots),within_tie_changes=sum(r['order_changed'] for r in spots),max_static=max(r['abs_score'] for r in spots),modal_checks=sum(bool(r['first']) for r in dyn),
            modal_undefined=sum(not r['first'] for r in dyn),max_coverage_error=max(abs(r['mass']-.95) for r in dyn if r['first']))
