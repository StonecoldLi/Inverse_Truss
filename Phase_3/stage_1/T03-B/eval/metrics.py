"""Frozen-score aggregation. Evaluated in score.py's monitored process."""
BASE=['pool','noise','method','seed']
def rates(a,by):
    gb=a.groupby(by,dropna=False)
    out=gb[['alarm','hit','pair_hit','wrong','top_hit','raw_top','raw_first','valid',
            'err05','refusal','failed','recovered','extra','issued','pair_issued']].sum()
    out['n']=gb.size();out['n_graph']=gb.g.nunique()
    out['mae_hit']=gb.error.mean()
    out['l1_sum']=gb.l1.sum();out['l1_mean']=gb.l1.mean()
    out['e2e_95']=gb.covered.mean();out['covered95']=gb.covered.sum(min_count=1)
    out['width95_hit']=gb.width.mean();out['interval_n']=gb.width.count()
    out['conditional_95']=out.covered95/out.interval_n.replace(0,np.nan)
    out['damage_brier']=gb.brier.mean();out['prob_n']=gb.brier.count()
    out['median_ms']=gb.ms.median();out['p95_ms']=gb.ms.quantile(.95)
    out['median_prob_ms']=gb.prob_ms.median();out['p95_prob_ms']=gb.prob_ms.quantile(.95)
    out['median_with_probability_ms']=gb.combined_ms.median()
    out['p95_with_probability_ms']=gb.combined_ms.quantile(.95)
    out['screen_hits']=gb.in_screen.sum(min_count=1);out['candidate_recall']=gb.in_screen.mean()
    out['sum_candidates']=gb.candidates.sum()
    out['sum_pairs']=gb.pair_count.sum(min_count=1);out['nominal_recall']=gb.nom_recall.mean()
    out['cap_short']=gb.cap_short.sum(min_count=1);out['fallback']=gb.fallback.sum(min_count=1)
    out['score_mean']=gb.score.mean();out['score_sd']=gb.score.std()
    for k in ('alarm','hit','pair_hit','top_hit','raw_top','valid','err05'):
        out[k+'_rate']=out[k]/out.n
    out['top_after_alarm']=out.top_hit/out.alarm.replace(0,np.nan)
    q=out.reset_index()
    q['pair_recall']=np.where(q.scope=='pair',q.recovered/(2*q.n),np.nan)
    q['extra_per_case']=q.extra/q.n
    q['probability']=np.select([q.method.isin(['C10','P10']),q.method.isin(['A0','C95','C99']),q.method.isin(nets)],
        ['shortlist_only','all_members','network'],default='')
    return q
def results(a):
    a['combined_ms']=a.ms+a.prob_ms
    a['reference']=np.where(a.kind=='bias',a.scope,'nominal')
    damage=a[a.target==1].copy()
    health=a[a.target==0].copy()
    damage['exposure']=np.select([damage.design==1,damage.pool=='held'],['design','same_parent'],default='development')
    health['exposure']=np.select([health.design==1,health.pool=='held'],['design','same_parent'],default='development')
    for path,cols in [('results',[]),('scale',['stratum']),('size',['scale']),('family',['family']),
            ('strata',['family','scale']),('graphs',['g','family','scale','design','fold','sigma_C06']),
            ('by_rate',['d','role']),('exposure',['exposure']),('signal',['d0_group'])]:
        v=damage
        if path=='by_rate':v=damage[(damage.kind=='single')&(damage.scope!='continuous')]
        elif path=='signal':
            v=damage[damage.D0.notna()].copy()
            v['d0_group']=np.where(v.D0<=1,'D0<=1','D0>1')
        hcols=[] if path in ('by_rate','signal') else cols
        x=rates(v,BASE+['scope','reference']+cols)
        keys=BASE+['reference']+hcols
        gb=health.groupby(keys,dropna=False)
        h=gb.agg(health_n=('row','size'),false_alarm=('alarm','sum'),health_brier=('brier','mean'),
              health_prob_n=('brier','count'),health_refusal=('refusal','sum'),health_failed=('failed','sum'),
              health_score_mean=('score','mean'),health_score_sd=('score','std'),health_ms=('ms','median'))
        h['health_ms95']=gb.ms.quantile(.95)
        q=x.merge(h.reset_index(),on=keys,how='left',validate='many_to_one')
        need(len(q)==len(x) and q.health_n.notna().all(),path)
        q['false_rate']=q.false_alarm/q.health_n
        full=(q.prob_n==q.n)&(q.health_prob_n==q.health_n)
        q['brier']=np.where(full,(q.health_brier*q.health_n+q.damage_brier*q.n)/(q.n+q.health_n),np.nan)
        q['brier_observed']=(q.health_brier*q.health_prob_n+q.damage_brier*q.prob_n)/(q.prob_n+q.health_prob_n).replace(0,np.nan)
        emit(path+'.csv',q)
        if path=='graphs':effects(q)
        if path=='results':
            main=q[(q.scope=='primary')&(q.pool=='dev')&(q.noise=='main')]
            need(len(main)==45 and (main.n==360).all() and (main.health_n==360).all(),'main')
            emit('main.csv',main)
            pair=q[q.scope=='pair']
            emit('pairs.csv',pair)
            emit('bias.csv',q[q.scope.str.startswith('bias_')])
            # Ensure no drift in the physically identical full fallback and no scored denominator holes.
            for label,n in [('primary',360),('strong',360),('pair',120)]:
                s=q[(q.pool=='dev')&(q.scope==label)]
                need(len(s)==90 and (s.n==n).all() and (s.health_n==360).all(),label)
            assert ((q.valid==q.hit+q.pair_hit)&(q.err05<=q.valid)).all()
def effects(q):
    out=[]
    h=q[(q.pool=='dev')&(q.scope=='primary')]
    for keys,s in h.groupby(['method','seed','noise']):
        need(len(s)==30,'graph effects')
        within=s.health_score_sd.median();between=s.health_score_mean.std()
        lx=np.log(s.sigma_C06/.01)
        def cor(a,b):
            if a.nunique()>1 and b.nunique()>1:return a.corr(b)
            return None
        def rows(k):return '|'.join(s.loc[s[k]>0,'g'])
        out.append(dict(zip(('method','seed','noise'),keys),graphs=len(s),false_alarm=s.false_alarm.sum(),
            false_alarm_graphs=rows('false_alarm'),alarm=s.alarm.sum(),alarm_graphs=rows('alarm'),
            num_alarm_graphs=(s.alarm>0).sum(),peak_alarm=s.alarm.max(),top_hit=s.top_hit.sum(),
            healthy_within_median=within,healthy_between=between,ratio=between/within if within>0 else None,
            corr_log_sigma=cor(lx,s.health_score_mean),corr_alarm_false=cor(s.alarm,s.false_alarm)))
    emit('effects.csv',out)
def contrast(a):
    v=a[(a.pool=='dev')&(a.target==1)]
    index=['g','family','scale','stratum','noise','scope','row','role','d']
    wide=v.pivot(index=index,columns=['method','seed'],values='top_hit')
    need(len(wide)==1680 and not wide.isna().any().any() and len(wide.columns)==45,'paired dimensions')
    wide.columns=[m+'_'+str(s) for m,s in wide.columns]
    p=wide.reset_index()
    cells=p[p.scope!='pair'].groupby(['noise','role','g','d']).size()
    need(len(cells)==720 and (cells==2).all(),'two in each rate x role x mother')
    emit('paired_keys.csv',p)
    contrasts=[('B','A0'),('C10','B'),('C10','P10'),('C10','A0'),('B','Simple'),('Bplus','B'),('BX','B'),
            ('B','Local'),('B','Mask'),('B','Shuffle'),('B','NoSigma'),('B','MeanPool'),('B','Balanced'),
            ('C95','B'),('C99','B'),('P10','Simple'),('PairC','PairP')]
    rng=np.random.default_rng(11)
    out=[];per_graph=[]
    for (ns,scope),all_rows in p.groupby(['noise','scope']):
        for axis in ('all','S1-S3','S4-S5','C1','C2','F1','S1','S2','S3','S4','S5'):
            w=all_rows if axis=='all' else all_rows[(all_rows.stratum==axis)|(all_rows.family==axis)|(all_rows.scale==axis)]
            names=sorted(w.g.unique());n=len(names);count=4 if scope=='pair' else 12
            need(n>=3 and len(w)==n*count and list(w.g)==[g for g in names for _ in range(count)],'structure weighting')
            idx=rng.integers(n,size=(2000,n))
            for left,right in contrasts:
                def col(k,sd):return w[k+'_'+str(0 if k in fixed else sd)].to_numpy(dtype=np.int8)
                repeat=(0,) if left in fixed and right in fixed else seeds
                diffs=[]
                for sd in repeat:
                    diff=col(left,sd)-col(right,sd)
                    diffs.append((sd,diff,(diff>0).sum(),(diff<0).sum()))
                if len(repeat)>1:
                    avg=np.array([t[1] for t in diffs],dtype=float).mean(0)
                    diffs.append(('mean',avg,np.mean([t[2] for t in diffs]),np.mean([t[3] for t in diffs])))
                for sd,diff,gain,loss in diffs:
                    # Each mother has exactly 2 rods x 3 roles x 2 rates. The arithmetic mean equals the stipulated weights.
                    unit=diff.reshape(n,count).mean(1)
                    boot=unit[idx].mean(axis=1)
                    lo,hi=np.percentile(boot,[2.5,97.5])
                    out.append(dict(scope=scope,noise=ns,scale=axis,contrast=left+'-'+right,seed=sd,n_graph=n,
                        n=len(w),gain=gain,loss=loss,net=gain-loss,equal_weight_diff=unit.mean(),lo=lo,hi=hi,draws=2000))
                    if axis=='all':
                        per_graph.extend(dict(scope=scope,noise=ns,contrast=left+'-'+right,seed=sd,g=g,n=count,delta=d) for g,d in zip(names,unit))
    emit('paired.csv',out);emit('paired_graphs.csv',per_graph)
    emit('headline.csv',[r for r in out if r['scope']=='primary' and r['noise']=='main' and r['scale']=='all' and r['contrast'] in ('B-A0','C10-B','C10-P10','B-Simple')])
def rerank(a):
    keys=['g','row','seed']
    v=a[a.pool=='dev']
    u=v[v.method=='B'].set_index(keys).sort_index()
    for method in ('C10','Mask','Shuffle','PairC','PairP','C95','C99'):
        z=v[v.method==method].set_index(keys).sort_index()
        need(z.index.equals(u.index),method)
        if method=='C10':
            need(np.array_equal(u.in_screen[u.target==1].to_numpy(),z.in_screen[z.target==1].to_numpy()),'B/C10 screen')
            c=z
        if method=='PairP':pairp=z
        if method=='PairC':pairc=z
        if method in ('C95','C99'):
            aa=v[v.method=='A0'].set_index(['g','row'])
            sub=aa.loc[z.index.droplevel(-1)]
            need((z.fallback==1).all() and np.array_equal(z.top_hit.to_numpy(),sub.top_hit.to_numpy())
              and np.array_equal(z.alarm.to_numpy(),sub.alarm.to_numpy()),'full fallback '+method)
    need((pairc.pair_count==pairp.pair_count).all() and (pairc.candidates==pairp.candidates).all(),'equal pair budget')
    base=['pool','scope','noise','fold','member','d','family','scale','role']
    d=u[base].copy()
    for m,t in [('B',u),('C10',c)]:
        for k in ('score','alarm','top','first','rate','raw_top','in_screen','hit','top_hit','valid'):
            d[m+'_'+k]=t[k]
    d=d[d.scope.isin(['primary','strong'])].copy()
    d['missed_screen']=1-d.C10_in_screen
    d['reordered']=((d.B_first!=d.C10_first)&(d.B_first!='')&(d.C10_first!='')).astype(int)
    d['raw_gain']=((d.C10_raw_top==1)&(d.B_raw_top==0)).astype(int)
    d['raw_loss']=((d.C10_raw_top==0)&(d.B_raw_top==1)).astype(int)
    d['alarm_changed']=(d.C10_alarm!=d.B_alarm).astype(int)
    d['top_gain']=((d.C10_top_hit==1)&(d.B_top_hit==0)).astype(int)
    d['top_loss']=((d.C10_top_hit==0)&(d.B_top_hit==1)).astype(int)
    both=(d.B_first==d.member)&(d.C10_first==d.member)
    d['both_raw_first']=both.astype(int)
    d['B_abs_same_correct']=(d.B_rate-d.d).abs().where(both)
    d['C10_abs_same_correct']=(d.C10_rate-d.d).abs().where(both)
    d['delta_abs_same_correct']=d.C10_abs_same_correct-d.B_abs_same_correct
    d=d.reset_index()
    emit('rerank_cases.csv',d)
    emit('prior_example.csv',d[(d.g=='25')&(d.row==6)])
    gg=d.groupby(['scope','noise','seed'])
    h=gg[['missed_screen','reordered','raw_gain','raw_loss','alarm_changed','top_gain','top_loss','both_raw_first']].sum()
    h['n']=gg.size()
    for k in ('B_abs_same_correct','C10_abs_same_correct','delta_abs_same_correct'):h[k]=gg[k].mean()
    emit('rerank.csv',h.reset_index())
    x=v[v.scope.isin(['healthy','primary'])&v.method.isin(['B','Mask','Shuffle'])].copy()
    mask=[]
    for (ns,sd,scope),h in x.groupby(['noise','seed','scope']):
        mats=h.pivot(index=['g','row'],columns='method',values=['score','alarm','raw_top','top_hit'])
        for method in ('Mask','Shuffle'):
            eps=(mats['score','B']-mats['score',method]).abs()
            mask.append(dict(seed=sd,scope=scope,noise=ns,method=method,n=len(h)//3,
                same_alarm=(mats['alarm','B']==mats['alarm',method]).sum(),abs_median=eps.median(),max_abs=eps.max(),
                count_alarm=mats['alarm',method].sum(),raw_top=mats['raw_top',method].sum(),effective=mats['top_hit',method].sum()))
    emit('control_change.csv',mask)
def reliability(a):
    v=a[(a.pool=='dev')&a.scope.isin(['primary','healthy'])&a.prob.notna()].copy()
    v['bin']=(10*v.prob).astype(int).clip(0,9)
    h=v.groupby(['noise','method','seed','bin']).agg(n=('prob','size'),mean_probability=('prob','mean'),observed=('target','mean'),brier=('brier','mean')).reset_index()
    emit('reliability.csv',h)
    for ns,hh in h.groupby('noise'):
        panels=list(hh.groupby(['method','seed']))
        cw=232;ch=232;W=5*cw;H=77+math.ceil(len(panels)/5)*ch
        items=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
          '<rect width="100%" height="100%" fill="white"/><g font-family="Microsoft YaHei,Arial,sans-serif" fill="#152f38">',
          f'<text x="18" y="26" font-size="18">开发健康与主档概率可靠性　{"主噪声" if ns=="main" else "固定 0.01 mm"}</text>',
          '<text x="18" y="51" font-size="13">横轴为分箱平均预测损伤概率，纵轴为实际损伤比例。十等宽箱，空箱不画，点面积随例数增加。橙色为候选集内条件概率，灰线为理想一致线。</text>']
        for i,((method,sd),data) in enumerate(panels):
            x=i%5*cw+42;y=i//5*ch+98;l=162
            col='#b65313' if method in ('C10','P10') else '#00776d'
            label=method+(f' / {sd}' if sd else '')+f'  (n={data.n.sum()})'
            items.extend([f'<text x="{x}" y="{y-14}" font-size="14" fill="{col}">{label}</text>',
              f'<rect x="{x}" y="{y}" width="{l}" height="{l}" fill="#f7fafa" stroke="#cdd6d6"/>',
              f'<path d="M{x} {y+l}l{l} -{l}" stroke="#9eb3b7" stroke-dasharray="5,4" fill="none"/>'])
            for k in (0,.5,1):
                items.extend([f'<text x="{x+l*k}" y="{y+l+20}" text-anchor="middle" font-size="11">{k}</text>',
                              f'<text x="{x-11}" y="{y+l*(1-k)+3}" text-anchor="end" font-size="11">{k}</text>'])
            for q in data.itertuples():
                items.append(f'<circle cx="{x+l*q.mean_probability:.3f}" cy="{y+l*(1-q.observed):.3f}" r="{math.sqrt(4+q.n/12):.2f}" fill="{col}" fill-opacity=".78"><title>n={q.n}, p={q.mean_probability:.5f}, y={q.observed:.5f}</title></circle>')
        emit('reliability_'+ns+'.svg',''.join(items+['</g></svg>']))
def aggregate(a):
    for col in ('D0','prob_ms','cap_short','fallback','pair_count','nom_recall','nom_n','prob','brier','width','error','covered','rate','lo','hi','in_screen'):
        a[col]=pd.to_numeric(a[col],errors='raise')
    results(a)
    contrast(a)
    rerank(a)
    reliability(a)
    supplemental(a)

def supplemental(a):
    """Marginal paired differences (not ratios), failure-path counts, and actual online times."""
    v=a[a.pool=='dev'].copy()
    v['scale_group']=v.stratum
    v['first_ok']=v.hit+v.pair_hit
    v['known_recall']=np.where(v.scope=='pair',v.recovered/2,v.top_hit)
    v['screen_cost']=np.where(v.method=='B',v.k10,v.candidates)
    # Separate candidate omission and ranking losses from alarms. Priority for physical screening only.
    reduced=v.method.isin(['P10','C10','PairP','PairC'])
    v['reason']=np.select([v.failed==1,v.target==0,v.top_hit==1,reduced&(v.in_screen==0),
        v.refusal==1,v.alarm==0],['failure','healthy','covered','missed_screen','refusal','no_alarm'],default='rank')
    keys=['method','seed','noise','scope','stratum']
    p=v.groupby(keys+['reason']).size().unstack(fill_value=0)
    p['n']=p.sum(axis=1)
    emit('paths.csv',p.reset_index())
    for row in ('screen_cost','pair_count'):
        v[row]=pd.to_numeric(v[row],errors='raise')
    k=v.groupby(keys)
    time=k.agg(n=('row','size'),median_ms=('ms','median'),mean_candidates=('candidates','mean'),
          mean_screen=('screen_cost','mean'),median_prob_ms=('prob_ms','median'),median_joint_ms=('combined_ms','median'))
    time['pairs']=k.pair_count.sum(min_count=1)
    time['p95_ms']=k.ms.quantile(.95)
    time['p95_prob_ms']=k.prob_ms.quantile(.95)
    time['p95_joint_ms']=k.combined_ms.quantile(.95)
    emit('costs.csv',time.reset_index())
    # Re-sample whole parents after forming within-parent means. Fixed methods never contribute duplicate rows.
    key=['noise','scope','stratum','g']
    measures=('alarm','first_ok','l1','known_recall','in_screen')
    h=v.groupby(key+['method','seed'])[list(measures)].mean().unstack(['method','seed'])
    out=[];rng=np.random.default_rng(11)
    record=[('B','A0'),('C10','B'),('C10','P10'),('PairC','PairP')]
    for (noise,scope),all_ in h.groupby(level=['noise','scope']):
        for scale in ('all','S1-S3','S4-S5'):
            rows=all_ if scale=='all' else all_[all_.index.get_level_values('stratum')==scale]
            n=len(rows);idx=rng.integers(n,size=(2000,n))
            for m,b in record:
                for metric in measures:
                    if scope=='healthy' and metric!='alarm':continue
                    if metric=='known_recall' and scope!='pair':continue
                    if metric=='in_screen' and (m,b) not in (('C10','P10'),('PairC','PairP')):continue
                    values=np.stack([(rows[metric,m,s]-rows[metric,b,s if b not in fixed else 0]).to_numpy() for s in seeds])
                    need(np.isfinite(values).all(),(scope,scale,m,b,metric))
                    for sd,d in zip([*seeds,'mean'],[*values,values.mean(axis=0)]):
                        lo,hi=np.percentile(d[idx].mean(1),[2.5,97.5])
                        out.append(dict(noise=noise,scope=scope,scale=scale,contrast=m+'-'+b,seed=sd,
                            measure=metric,n_graph=n,n=n*(4 if scope=='pair' else 12),delta=d.mean(),lo=lo,hi=hi,draws=2000))
    emit('paired_metrics.csv',out)
