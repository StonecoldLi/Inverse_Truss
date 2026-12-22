"""Included by recheck.py after the read-only audit hook is installed."""
key=['g','row','method','seed']
level=['method','seed','pool','noise','eval_fold']
def ids(x):return set(x.split('|')) if x else set()
def cut_check(root,t):
    rev=root==V
    d=root/('evaluation' if rev else 'eval')
    z=read(d/('calibration.csv' if rev else 'calibration_keys.csv'))
    c=read(d/'thresholds.csv').rename(columns={'selection_dev_fold':'selection','above':'strict_above'})
    assert len(c)==(324 if rev else 408) and len(z)==(29000 if rev else 37000)
    assert not c.duplicated(level).any() and not z.duplicated(level+['g','row']).any()
    assert (c.cal_fold==(c.eval_fold+1)%3).all() and (c.dropna(subset=['selection']).eval_fold.add(2)%3==c.dropna(subset=['selection']).selection).all()
    assert ((z.eval_fold+1)%3==z.cal_fold).all()
    groups=z.groupby(level)
    eligible={(pool,noise,fold):set(zip(j.g,j.row)) for (pool,noise,fold),j in t[t.kind=='healthy'].groupby(['pool','noise','fold'])}
    c=c.set_index(level).sort_index()
    cuts=[]
    for index,q in c.iterrows():
        h=groups.get_group(index)
        n=len(h)
        allowed=eligible[index[2],index[3],q.cal_fold]
        assert set(zip(h.g,h.row))==allowed and n==q.n
        rank=(95*(n+1)+99)//100
        assert rank==q['rank'] and (n,rank) in [(120,115),(32,32),(36,36)]
        cut=np.partition(h.score.to_numpy(),rank-1)[rank-1]
        assert cut==q.cut and (h.score>cut).sum()==q.strict_above
        cuts.append(dict(zip(level,index),n=n,rank=rank,cut=cut,above=int(q.strict_above)))
    note(root.name+'_cuts_and_rows',[len(cuts),len(z)])
    return pd.DataFrame(cuts),z
def revision_predictions(c,z,t):
    parts=[]
    for typ in ['single','bias','learn','pair']:
        p=read(V/'pred'/(typ+'.csv'))
        parts.append(p)
    p=pd.concat(parts,ignore_index=True).merge(t[['g','row','pool','fold','noise','kind','member','member2']],on=['g','row'],validate='many_to_one')
    assert len(p)==137850 and not p.duplicated(key+['eval_fold']).any()
    bad=p[p.converged==0]
    assert len(bad)==15 and len(bad[['g','row']].drop_duplicates())==5
    save('iteration_caps',bad[['g','row','method','pool','kind','noise','converged','sweeps','kkt']])
    p=p[p.noise!='clean'].copy()
    h=p[(p.kind=='healthy')&((p.eval_fold<0)|((p.eval_fold+1)%3==p.fold))].copy()
    h['eval_fold']=(h.fold+2)%3
    a=h.set_index(key+['eval_fold']).score.sort_index()
    b=z.set_index(key+['eval_fold']).score.sort_index()
    assert a.index.equals(b.index) and a.equals(b)
    u=p[(p.eval_fold<0)|(p.eval_fold==p.fold)].set_index(key).sort_index()
    j=c.set_index(key).sort_index()
    assert u.index.equals(j.index)
    for name in ['top','first','pair_first','pair_rates']:
        assert u[name].fillna('').equals(j[name].fillna('')),name
    for name in ['score','tol_ok','group_n','rate','ms','pair_count','prob']:
        equal(u[name],j[name],name,0)
    equal(u.converged.eq(0),j.failed,'failed')
    equal(u.candidates,j.n_screen,'candidates')
    joint=u[(u.kind=='pair')&u.pair_count.notna()].fillna({'screen':'','pair_set':''})
    index=[]
    for r in joint.itertuples():
        pair=frozenset((r.member,r.member2))
        screen=ids(r.screen)
        proposals={frozenset(v.split(',')) for v in ids(r.pair_set)}
        assert all(len(s)==2 and s<=screen for s in proposals) and len(proposals)==r.pair_count<=45
        index.append((*r.Index,int(pair<=screen),int(pair in proposals)))
    a=pd.DataFrame(index,columns=key+['in_screen','pair_tried']).set_index(key)
    equal(a,j.loc[a.index,a.columns],'joint')
    note('frozen_new_prediction_and_joint_rows',[len(u),len(a)])
def rederive(c):
    names=['alarm','refusal','issued','pair_issued','raw_top','top_hit','hit','pair_hit','valid','recovered','top_n','error','l1']
    cols=['member','member2','d','d2','group_n','first','rate','pair_first','pair_rates','top','tol_ok','score','cut','failed']
    out=[]
    f=c[cols].fillna({k:'' for k in ['member','member2','first','pair_first','pair_rates','top']})
    for m,n,d,e,size,one,amp,pair,ab,top,ok,s,cut,fail in f.itertuples(index=False,name=None):
        true={k:v for k,v in [(m,d),(n,e)] if k}
        offered={}
        nameset=ids(top)
        assert len(nameset)==(len(top.split('|')) if top else 0)<=3
        alarm=bool(ok and not fail and s>cut)
        refuse=bool(not fail and (size==0 or (alarm and (size>3 or not nameset))))
        show=nameset if alarm and not refuse else set()
        if show and size==1:
            if one:offered={one:amp}
            elif pair:offered=dict(zip(pair.split('|'),map(float,ab.split('|'))))
        assert set(offered)<=show and all(0<=a<=.8 for a in offered.values())
        right=bool(true and true.keys()==offered.keys())
        err=sum(abs(true.get(i,0)-offered.get(i,0)) for i in true.keys()|offered.keys())
        out.append((alarm,refuse,len(offered)==1,len(offered)==2,bool(true and true.keys()<=nameset),
                    bool(true and true.keys()<=show),right and not n,right and bool(n),right,len(show&true.keys()),len(show),
                    err/len(true) if right else np.nan,err))
    a=np.array(out,float)
    for i,k in enumerate(names):
        equal(a[:,i],c[k],k,1e-13)
        c[k]=a[:,i] if k in ('error','l1') else a[:,i].astype(int)
    return c
def check_cases(sp,t):
    both=[];cuts=[]
    for root,dirname in [(B,'eval'),(V,'evaluation')]:
        q,z=cut_check(root,t)
        cuts.append(q)
        c=read(root/dirname/'cases.csv')
        assert len(c)==(158600 if root==B else 125800) and not c.duplicated(key).any()
        a=t.set_index(['g','row']).loc[pd.MultiIndex.from_frame(c[['g','row']])].reset_index()
        for name in ['g','row','kind','pool','role','member','member2','noise','fold','d','d2']:
            assert a[name].fillna('').equals(c[name].fillna('')),name
        scope=np.select([a.kind=='bias',a.kind!='single',a.d.isin([.1,.25]),a.d.isin([.5,.8])],['bias_'+a.effect,a.kind,'primary','strong'],default='continuous')
        assert (scope==c.scope).all()
        for k in ['scale','family','design','members']:assert c[k].equals(c.g.map(sp[k]))
        assert (c.target==c.member.notna()).all()
        if root==V:revision_predictions(c,z,t)
        r=q.rename(columns={'eval_fold':'fold'}).set_index(level[:-1]+['fold'])
        equal(c.cut,r.loc[pd.MultiIndex.from_frame(c[level[:-1]+['fold']])].cut,'cut',0)
        c=rederive(c)
        failure=read(root/'failures.csv')
        assert set(map(tuple,failure[key].values))==set(map(tuple,c.loc[c.failed==1,key].values))
        assert len(failure)==(12 if root==V else 0)
        c['branch']=root.name
        both.append(c)
        note(root.name+'_scored_and_failed',[len(c),len(failure)])
    x=pd.concat(both,ignore_index=True)
    assert not x.duplicated(key).any()
    assert len(x[x.scope.isin(['healthy','primary','strong','continuous'])])==219000
    g=x.groupby(['branch','pool','noise','scope','target','method','seed'])
    table=g[['alarm','issued','pair_issued','raw_top','top_hit','hit','pair_hit','valid','refusal','failed']].sum()
    table['n']=g.size();table['graphs']=g.g.nunique()
    table['screen_hits']=g.in_screen.sum(min_count=1)
    table['top_after_alarm']=table.top_hit/table.alarm.replace(0,np.nan)
    table['top_all']=table.top_hit/table.n
    table['conditional_mae']=g.error.mean()
    table['mean_l1']=g.l1.mean()
    table['median_ms']=g.ms.median()
    table['p95_ms']=g.ms.quantile(.95)
    table['fallback']=g.fallback.sum(min_count=1)
    save('funnel',table.reset_index())
    q=pd.concat(cuts,ignore_index=True)
    save('cut_replay',q)
    return q,x
