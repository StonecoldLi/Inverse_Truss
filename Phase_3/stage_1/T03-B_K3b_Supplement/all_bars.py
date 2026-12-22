"""Graph-first aggregation of all damage states and the separate repeat-health population."""
labels=['A0','Simple','P10','U3','M3','Role3','R3_11','R3_29','R3_47']
def qlabel(m,s):
    return m if not s else m+'_'+str(s)
def census(sp,t,cuts):
    active=sp[sp.role=='dev']
    c={(r.noise,r.eval_fold,qlabel(r.method,r.seed)):r.cut for r in cuts.itertuples() if r.pool=='dev'}
    used={g:set() for g in active.index}
    for r in t[t.pool=='dev'].itertuples():
        used[r.g].update(m for m in [r.member,r.member2] if pd.notna(m))
    tags=dict(zip(active.tag,active.index))
    for r in read(B/'proxy/evaluation/legacy_members.csv').itertuples():
        if r.tag in tags:used[tags[r.tag]].add(r.member)
    assert sum(map(len,used.values()))==287
    for r in read(V/'census/exposure.csv').itertuples():assert ids(r.excluded_ids)==used[r.g]
    blocks=[];switch=[]
    for g,row in active.iterrows():
        with np.load(A/f'registry/{g}.npz',allow_pickle=False) as f:
            m=f['member_ids'].astype(str)
            role=f['member_role'];sigma=f['sigma']
            equal(sigma,row[['sigma_C06','sigma_WX']].to_numpy(dtype=float),'nominal sigma')
        b=len(m)
        assert b==row.members and len(set(role))==3 and used[g]<=set(m)
        floor=int((sigma==.01).sum())
        meta=obj(V/f'census/{g}.json')
        assert meta['methods']==labels and meta['fields']==['score','positive','k1','k2','k3','first','rate']
        arr=np.load(V/f'census/{g}.npy',allow_pickle=False)
        h=np.load(V/f'risk/{g}.npy',allow_pickle=False)
        assert arr.shape==(2,2,b,9,7) and h.shape==(2,768,9)
        assert np.isfinite(arr).all() and not np.isnan(h).any()
        assert (np.array_equal(arr[0],arr[1]) and np.array_equal(h[0],h[1]))==(floor==2)
        own=np.arange(b)[None,:,None]
        cut=np.array([[c[ns,row.fold,k] for k in labels] for ns in ['main','fixed']])
        fp=h>cut[:,None,:]
        alarm=(arr[...,0]>cut[:,None,None,:])&(arr[...,1]>0)
        raw=np.any(arr[...,2:5]==own[...,None],axis=-1)
        top=raw&alarm
        first=(arr[...,5]==own)&alarm
        assert not (first&~top).any()
        amp=arr[...,6]
        d=np.array([.1,.25])[None,:,None,None]
        err=np.abs(amp-d)
        loss=np.where(first,err,d+amp*alarm)
        variables=[raw,alarm,top,first,err*first,loss]
        for j,name in enumerate(labels):
            switch.append(dict(g=g,scale=row.scale,loads_at_floor=floor,method=name,n=2*b,healthy=768,
                main_cut=cut[0,j],fixed_cut=cut[1,j],alarm_switch=int((alarm[0,:,:,j]!=alarm[1,:,:,j]).sum()),
                raw_switch=int((raw[0,:,:,j]!=raw[1,:,:,j]).sum()),effective_switch=int((top[0,:,:,j]!=top[1,:,:,j]).sum()),
                health_switch=int((fp[0,:,j]!=fp[1,:,j]).sum())))
        for exposure,keep in [('all',np.ones(b,bool)),('other',~np.isin(m,list(used[g])))]:
            weights=np.zeros(b)
            for r in set(role):
                select=(role==r)&keep
                assert select.any()
                weights[select]=1./(6*select.sum())
            assert abs(weights.sum()-.5)<1e-12
            # 2 levels x 3 classes. Each class of rods receives 1/6 per level.
            rates=[np.einsum('ndbj,b->nj',u,weights) for u in variables]
            counts=[u[:,:,keep,:].sum(axis=(1,2)) for u in variables[:4]]
            for i,noise in enumerate(['main','fixed']):
                for j,name in enumerate(labels):
                    blocks.append(dict(g=g,design=row.design,scale=row.scale,family=row.family,loads_at_floor=floor,
                        exposure=exposure,noise=noise,method=name,n=2*int(keep.sum()),healthy=768,
                        fp_count=int(fp[i,:,j].sum()),fp=fp[i,:,j].mean(),
                        **{k:rates[num][i,j] for num,k in enumerate(['raw_avg','alarm_avg','top_avg','first_avg','mae_sum_avg','l1_sum_avg'])},
                        **{k:counts[num][i,j] for num,k in enumerate(['raw_count','alert_count','top_count','first_count'])}))
    save('noise_switches_by_graph',switch)
    df=pd.DataFrame(blocks)
    assert len(df)==1080
    h=pd.concat([read(V/f'risk/h{j}.csv') for j in range(3)])
    hc=df[df.exposure=='all'].merge(h,on=['g','noise','method'],validate='one_to_one',suffixes=('','_file'))
    assert len(hc)==540 and (hc.fp_count==hc.fp_file).all() and (hc.healthy==hc.n_file).all()
    part=df[(df.design==0)&(df.exposure=='other')].copy()
    part['exposure']='other_design_out'
    full=pd.concat([df,part],ignore_index=True)
    save('census_graph',full)
    s=read(V/'census/summary.csv')
    g=full.groupby(['exposure','noise','method'])
    out=g[['n','raw_count','alert_count','top_count','first_count','healthy','fp_count']].sum()
    out['graphs']=g.size()
    for src,dest1 in [('alarm_avg','alarm'),('raw_avg','raw'),('top_avg','top_rate'),('first_avg','first_rate'),('l1_sum_avg','loss'),('fp','false_rate_from_separate_repeat')]:
        out[dest1]=g[src].mean()
    out['after_alarm']=out.top_rate/out.alarm
    out['mae_hit']=g.mae_sum_avg.mean()/out.first_rate
    s=s.set_index(['exposure','noise','method']).sort_index()
    assert s.index.equals(out.index) and len(out)==54
    for k in s.columns:
        keep=s[k].notna()
        equal(out.loc[keep,k],s.loc[keep,k],k,3e-12)
    out['fp_added_from_risk']=s.false_rate_from_separate_repeat.isna()
    save('census_summary',out.reset_index())
    note('census_summaries_fp_filled',[len(s),int(out.fp_added_from_risk.sum())])
    p=read(V/'census/paired.csv')
    assert len(p)==600 and not p.duplicated(['exposure','noise','metric','a','b']).any()
    pairs=[]
    for key1,z in p.groupby(['exposure','noise','metric']):
        ex,ns,k=key1
        a=full[(full.exposure==ex)&(full.noise==ns)].pivot(index='g',columns='method',values=k)
        a['R3_mean']=a[['R3_11','R3_29','R3_47']].mean(axis=1)
        for r in z.itertuples():
            delta=(a[r.a]-a[r.b]).values*(1 if k=='l1_sum_avg' else 100)
            value=estimate(delta)
            equal(value,[r.mean,r.lo,r.hi],key1+(r.a,r.b),4e-11)
            assert r.graphs==len(a)
            # Numerical equality within 1e-12 pp is a tie for the descriptive sign count.
            pairs.append(dict(exposure=ex,noise=ns,metric=k,a=r.a,b=r.b,graphs=len(a),mean=value[0],lo=value[1],hi=value[2],
                plus=int((delta>1e-12).sum()),minus=int((delta< -1e-12).sum()),source_plus=r.gain,source_minus=r.loss))
    assert all(v['plus']==v['source_plus'] and v['minus']==v['source_minus'] for v in pairs)
    save('census_paired',pairs)
    note('census_contrasts',len(pairs))
    strata(df[df.exposure=='all'])
def strata(df):
    # Methods get equal influence across seeds only within a graph. No new operating point.
    cols=['raw_avg','top_avg','alarm_avg','fp','first_avg','l1_sum_avg']
    avg=df[df.method.str.startswith('R3_')].groupby(['g','noise','loads_at_floor','scale','n','healthy'])[cols].mean().reset_index()
    avg['method']='R3_mean'
    t=pd.concat([df,avg],ignore_index=True)
    slices={'all':t,'floor2':t[t.loads_at_floor==2],'floor1':t[t.loads_at_floor==1],'floor0':t[t.loads_at_floor==0],
            'changed':t[t.loads_at_floor!=2]}
    slices.update({k:q for k,q in t.groupby('scale')})
    out=[];effects=[]
    for axis,d in slices.items():
        for (noise,name),q in d.groupby(['noise','method']):
            v={k:q[k].mean() for k in cols}
            out.append(dict(axis=axis,noise=noise,method=name,graphs=len(q),n=q.n.sum(),healthy=q.healthy.sum(),**v))
        for metric in cols:
            z=d.pivot(index='g',columns=['noise','method'],values=metric)
            for l,r in [(('fixed',k),('main',k)) for k in labels+['R3_mean']]+[
                    ((ns,a),(ns,b)) for ns in ['main','fixed'] for a,b in [('M3','U3'),('Role3','M3'),('R3_mean','M3'),('R3_mean','Role3'),('R3_mean','A0')]]:
                vals=(z[l]-z[r]).values*(1 if metric=='l1_sum_avg' else 100)
                mid,lo,hi=estimate(vals)
                effects.append(dict(axis=axis,metric=metric,left='_'.join(l),right='_'.join(r),graphs=len(z),
                   mean=mid,lo=lo if len(z)>=10 else None,hi=hi if len(z)>=10 else None,
                   plus=int((vals>1e-12).sum()),minus=int((vals< -1e-12).sum())))
    save('noise_and_scale',out);save('contrasts_by_stratum',effects)
