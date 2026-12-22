"""Recompute contrasts, effective counts, and diagnostics on immutable submissions."""
def draws(n):
    return np.random.default_rng(20261222).integers(n,size=(2000,n))
def estimate(d,idx=None):
    if idx is None:idx=draws(len(d))
    return [d.mean(),*np.quantile(d[idx].mean(axis=1),[.025,.975])]
def paired(x):
    # Recreate the original, sequential random-number stream. Other intervals reset the stream.
    rng=np.random.default_rng(11)
    n=[30,18,12,10,10,10,6,6,6,6,6]
    for k in range(6):
        for i in n:
            sample=rng.integers(i,size=(2000,i))
            if k==4 and i==30:initial=sample
    kr=read(K/'paired_review.csv')
    assert len(kr)==180 and not kr.duplicated(['pool','contrast','seed']).any()
    out=[];diffs=[]
    for pool,w in kr.groupby('pool'):
        target='dev' if pool.startswith('dev') else 'held'
        scope='continuous' if pool=='held_cont' else 'primary'
        q=x[(x.pool==target)&(x.scope==scope)&(x.noise=='main')]
        if pool=='dev_design_out':q=q[q.design==0]
        p=q.pivot(index=['g','row','member','role','d'],columns=['method','seed'],values='top_hit').sort_index()
        assert not p.isna().any().any()
        meta=p.index.to_frame(index=False)
        assert (meta.groupby(['g','role']+([] if pool=='held_cont' else ['d'])).size()==2).all()
        ng=meta.g.nunique()
        for r in w.itertuples():
            left,right=r.contrast.split('-')
            seeds=[11,29,47] if r.seed=='mean' else [int(r.seed)]
            def col(k):
                return np.stack([p[(k,0 if (k,0) in p else s)].to_numpy() for s in seeds])
            l=col(left);b=col(right)
            counts=[float(a.sum(1).mean()) for a in [l,b,l>b,l<b,(l*b)]]
            delta=(l-b).mean(0).reshape(ng,-1).mean(1)*100
            ci=estimate(delta,initial if r.interval_source=='T03-B' else None)
            assert ng==r.graphs and len(p)==r.cases
            equal(counts+ci,[r.left_top,r.right_top,r.gains,r.losses,r.shared,r.delta_pp,r.low95_pp,r.high95_pp],(pool,r.contrast,r.seed),5.1e-7)
            out.append([pool,r.contrast,r.seed,ng,len(p),*counts,*ci,r.interval_source,
                        counts[-1]/counts[1] if counts[1] else np.nan,int((delta>0).sum()),int((delta<0).sum())])
            if r.seed!='mean':
                for idx in np.flatnonzero(l[0]!=b[0]):
                    diffs.append(dict(pool=pool,contrast=r.contrast,seed=r.seed,**meta.loc[idx].to_dict(),
                                      left=int(l[0,idx]),right=int(b[0,idx])))
    save('pairs_kr',pd.DataFrame(out,columns=list(kr.columns)+['retained_fraction','graphs_plus','graphs_minus']))
    save('discordant_keys',diffs)
    note('KR_counts_and_intervals',len(out))
def third(x):
    out=[];discord=[]
    for root,name in [(B,'third'),(V,'transfer')]:
        q=x[(x.branch==root.name)&(x.kind!='bias')].set_index(key)
        t=read(root/name/'cases.csv').set_index(key).rename(columns={
            'pred_error_inc_mm':'inc_error_mm','healthy_error_inc_mm':'healthy_inc_error_mm',
            'pred_error_total_mm':'total_error_mm','healthy_error_total_mm':'healthy_total_error_mm'})
        assert t.index.is_unique and q.index.is_unique and q.index.isin(t.index).all()
        m=t.loc[q.index].copy()
        equal(q.valid,m.exact,'third exact')
        equal(q.alarm,m.alarm,'third alarm')
        equal(q.top_hit,m.top_hit,'third top')
        equal(q.issued+q.pair_issued*2,m.submitted,'third issued')
        a=m.inc_error_mm-m.healthy_inc_error_mm
        b=m.total_error_mm-m.healthy_total_error_mm
        equal(m.better,(a<0)&(b<0),'third better')
        equal(m.worse,(a>0)&(b>0),'third worse')
        m['branch']=root.name
        m['exact_better']=m.exact*m.better;m['other_better']=(1-m.exact)*m.better
        m['exact_worse']=m.exact*m.worse;m['submit_any']=m.submitted.gt(0).astype(int)
        d=m.reset_index()
        group=d.groupby(['branch','pool','noise','scope','method','seed'])
        v=group[['alarm','submit_any','top_hit','exact','better','worse','exact_better','other_better','exact_worse']].sum()
        v['n']=group.size()
        out.append(v.reset_index())
        discord.append(d[(d.noise=='main')&(d.scope=='primary')&(d.pool=='dev')&((d.other_better==1)|(d.exact_worse==1))])
        note(root.name+'_third_matched_bias_absent_extra',[len(m),int(((x.branch==root.name)&(x.kind=='bias')).sum()),len(t)-len(m)])
    save('third_cross',pd.concat(out));save('third_counterexamples',pd.concat(discord))
def diagnosis(x,sp,truth):
    control=x[x.method.isin(['Mask','Shuffle','B','R3','RMask','RShuffle'])&
              (x.noise=='main')&x.scope.isin(['primary','healthy'])].copy()
    control['above']=(control.score>control.cut).astype(int)
    control['above_raw']=control.above*control.raw_top
    control['gate_drop']=control.above*(control.tol_ok==0)
    group=control.groupby(['pool','method','seed','scope','g'])
    v=group[['raw_top','above','above_raw','gate_drop','alarm','top_hit','hit']].sum()
    v['n']=group.size();v['scores']=group.score.nunique();v['lists']=group.top.nunique(dropna=False)
    v['fixed_list']=group.top.first().where(v.lists==1)
    save('controls_by_graph',v.reset_index())
    cols=['raw_top','above','above_raw','gate_drop','alarm','top_hit','hit','n']
    save('controls',v.groupby(level=[0,1,2,3])[cols].sum().reset_index())
    g=control[(control.method=='Mask')&(control.seed==11)&(control.g=='13')]
    assert len(g)==g.alarm.sum()==16 and g.score.nunique()==1 and set(g.top)=={'433|456|48'}
    assert set(g[g.top_hit==1].row)=={18,64} and set(g[g.top_hit==1].member)=={'433'}
    save('mask_13',g[['g','row','member','scope','d','seed','score','cut','top','alarm','top_hit']])
    # Report both independent metrics and a mutually exclusive partition of joint failures.
    j=x[(x.pool=='dev')&x.method.str.startswith('J')].copy()
    jp=j[j.scope=='pair'].copy()
    assert len(jp)==18*240 and jp.pair_tried.notna().all()
    group=['noise','method']
    jp['path']=np.select([jp.failed==1,jp.in_screen==0,jp.pair_tried==0,jp.alarm==0,jp.refusal==1,jp.pair_issued==0,jp.pair_hit==0],
            ['cap','screen_miss','both_present_not_tried','tried_silent','tried_refuse','tried_no_pair','wrong_pair'],default='exact_pair')
    flow=jp.groupby(group).path.value_counts().unstack(fill_value=0)
    assert (flow.sum(axis=1)==120).all()
    v=jp.groupby(group)[['in_screen','pair_tried','failed','alarm','pair_issued','top_hit','pair_hit']].sum()
    v['n']=120
    for k,target in [('primary',360),('healthy',360),('strong',360)]:
        h=j[j.scope==k].groupby(group)
        assert (h.size()==target).all()
        v['n_'+k]=target;v[k+'_pair_issued']=h.pair_issued.sum();v[k+'_failure']=h.failed.sum()
    save('joint',v.join(flow).reset_index())
    save('joint_trace',jp[key+['noise','member','member2','in_screen','pair_count','pair_tried','failed','alarm','top','pair_first','pair_issued','top_hit','pair_hit','path']])
    third(x)
    # Directly pair by innovation as well as damage, avoiding accidental joins on row.
    t=truth[(truth.pool=='dev')&(truth.noise!='clean')]
    join=['g','kind','group','d','d2','innovation_id','member','member2']
    z=t[t.noise=='main'].merge(t[t.noise=='fixed'],on=join,validate='one_to_one')
    assert len(z)==1200
    same=[]
    for graph,v in z.groupby('g'):
        with np.load(A/'replay'/(graph+'.npz'),allow_pickle=False) as f:
            l=v.row_x.to_numpy();r=v.row_y.to_numpy()
            assert np.array_equal(f['valid'][l],f['valid'][r])
            floor=int((sp.loc[graph,['sigma_C06','sigma_WX']].to_numpy(dtype=float)==.01).sum())
            same_input=np.all(f['delta_mm'][l]==f['delta_mm'][r],axis=(1,2))&np.all(f['sigma_mm'][l]==f['sigma_mm'][r],axis=1)
            assert (same_input==(floor==2)).all()
            same.append(dict(g=graph,both_at_floor=floor==2,loads_at_floor=floor,matched=len(l),identical=int(same_input.sum()),
                same_baseline_id=int((v.baseline_id_x==v.baseline_id_y).sum())))
    save('paired_inputs',same)
    note('paired_inputs_equal',[len(z),sum(r['identical'] for r in same)])
    q=x[(x.pool=='dev')&x.method.isin(['A0','P10','Simple','U3','M3','Role3','R3'])].copy()
    a=z[['g','row_x','row_y']].rename(columns={'row_x':'row','row_y':'fixed_row'})
    p=q[q.noise=='main'].merge(a,on=['g','row'],validate='many_to_one').merge(
        q[q.noise=='fixed'].rename(columns={'row':'fixed_row'}),on=['g','method','seed','fixed_row','scope'],validate='one_to_one',suffixes=('_main','_fixed'))
    assert len(p)==10800
    p['loads_at_floor']=p.g.map({r['g']:r['loads_at_floor'] for r in same})
    matched=p[p.loads_at_floor==2]
    equal(matched.score_main,matched.score_fixed,'sample same score',0)
    assert matched.top_main.fillna('').equals(matched.top_fixed.fillna(''))
    p['gain']=(p.top_hit_fixed>p.top_hit_main).astype(int);p['loss']=(p.top_hit_fixed<p.top_hit_main).astype(int)
    p['alarm_switched']=(p.alarm_fixed!=p.alarm_main).astype(int)
    f=p.groupby(['loads_at_floor','scope','method','seed'])
    v=f[['alarm_main','alarm_fixed','alarm_switched','raw_top_main','raw_top_fixed','top_hit_main','top_hit_fixed','gain','loss']].sum()
    v['n']=f.size();v['graphs']=f.g.nunique()
    save('sample_noise',v.reset_index())
    save('same_input_switches',p[(p.loads_at_floor==2)&(p.alarm_switched==1)][['g','row','fixed_row','scope','method','seed','score_main','score_fixed','cut_main','cut_fixed','alarm_main','alarm_fixed','top_main','top_hit_main','top_hit_fixed']])
