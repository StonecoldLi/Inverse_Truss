"""Offline comparison of 59 non-healthy hits. This is an exploratory study.
Training/test split is explicit. Never split one real specimen into 'independent structures'.
Only the calibration--all healthy strikes of one group--uses group membership at deployment.
"""
from label_join import *
def source(dest):
    # Keep a small, joined numeric extract. No raw time series needed after this step.
    hits=read(R/'modal_hits.csv');conds=read(R/'modal_conditions.csv')
    truth={r['name']:r for r in conds};assert len(truth)==28
    old=read(OLD/'exp_inference_by_record.csv');by=read(OLD/'exp_inference_by_condition.csv')
    given={r['condition']:r for r in by};assert set(given)==set(truth)
    modal=read(T/'modal_identification_result.csv')
    x=np.load(ALIGN/'X_exp_M1only.npy',allow_pickle=False)
    z=np.load(ALIGN/'X_exp_M1only_corrected.npy',allow_pickle=False)
    offset=json.loads((ALIGN/'domain_corrections.json').read_text('utf8'))
    rows=[]
    assert len(hits)==len(old)==len(modal)==len(x)==len(z)==69
    for i,(q,a,r)in enumerate(zip(hits,old,modal)):
        name=q['source_label'];g=int(q['group']);c=int(q['condition']);t=int(q['rep'])
        assert a['condition']==name==r['condition']and a['test']==q['test']==r['test']
        assert a['group']==r['group']=='z'+str(g)and a['hit']==r['hit']==q['rep']
        assert int(truth[name]['condition'])==c and int(truth[name]['group'])==g
        state=parse(truth[name]['state']);sub=given[name]
        assert (c==1)==(a['is_healthy']=='True')==(sub['is_healthy_cond']=='True')==(not any(state))
        assert set(k for k,u in zip(BARS,state)if u)=={int(u)for u in sub['true_damaged_bars'].split(',')if u}
        u=normal(np.array([float(b) for b in r['M1_shape'].split(';')]))
        if u@x[i,2:7]<0:u=-u
        assert np.max(abs(x[i,2:7]-u))<1e-12 and x[i,0]==float(r['M1_freq_Hz'])
        assert abs(z[i,1]-x[i,1]+offset['z'+str(g)]['f1_offset'])<1e-12
        assert np.array_equal(z[i,:1],x[i,:1])and np.array_equal(x[i,2:],z[i,2:])
        rows.append(dict(group=g,condition=c,rep=t,test=int(a['test']),name=name,state=show(state),kind=show(cat(state)),
              bank_M1_Hz=x[i,0],raw_delta=x[i,1],old_delta=z[i,1],**{'x'+str(j+1):v for j,v in enumerate(u)},
              **{'prob'+str(b):a['prob_bar'+str(b)]for b in BARS},old_vote=int(sub['top1_bar']),
              old_top1=int(a['top1_bar']),old_states=show([a['state_bar'+str(b)]for b in BARS]),ood=int(a['is_ood']=='True')))
    write(dest/'legacy_extract.csv',rows)
    return rows
def prepare():
    old=read(D/'legacy_extract.csv');hits=read(R/'modal_hits.csv')
    keys=[tuple(int(r[k])for k in ['group','condition','rep'])for r in old]
    assert len(set(keys))==69 and len(hits)==69
    g,c,r=np.array(keys).T
    assert all(tuple(int(q[k])for k in ('group','condition','rep'))==v for q,v in zip(hits,keys))
    assert all(x['source_label']==q['name']for x,q in zip(hits,old))
    y=np.array([parse(q['kind'])for q in old])
    assert (c==1).sum()==10 and np.array_equal(c==1,(y==0).all(1))
    field=sorted({(a,b)for a,b,k in keys if b>1})
    batches=[np.flatnonzero((g==a)&(c==b))for a,b in field]
    assert len(batches)==24 and sum(len(t)for t in batches)==59
    return old,hits,g,c,r,y,field,batches
def masked_predictions(k):
    u=np.load(D/('aligned_'+str(k)+'.npz'),allow_pickle=False)
    z={t:u[t]for t in u.files};u.close();return z
def mode(t):
    v=np.bincount(np.asarray(t).astype(int),minlength=3)
    return int(v.argmax()),(v==v.max()).sum()>1
def direct(dest):
    old,hits,g,c,r,y,field,batches=prepare()
    P=np.array([[float(q['prob'+str(b)])for b in BARS]for q in old])
    H=np.array([BARS.index(int(q['old_top1']))for q in old])
    assert np.array_equal(np.argmax(P,axis=1),H)
    Y=np.array([y[t[0]]for t in batches]);Z=(Y>0)
    v=np.array([BARS.index(int(old[i[0]]['old_vote']))for i in batches])
    p=np.stack([P[t].mean(0)for t in batches])
    rep=np.array([mode(H[t])[0]for t in batches])
    assert np.array_equal(v,rep)
    group=np.array([a for a,b in field]);prior=np.array([np.argmax(Z[group!=a].sum(0))for a in group])
    rules={'legacy_vote':v,'legacy_mean':p.argmax(1),'train_prior':prior}
    for i,b in enumerate(BARS):rules['always_'+str(b)]=np.full_like(v,i)
    top=Z[np.arange(len(Z)),v];single=Z.sum(1)==1
    tie=[mode(H[t])[1]for t in batches]
    by=[]
    for i,((a,b),t) in enumerate(zip(field,batches)):
        by.append(dict(group=a,condition=b,truth=show([j for j,use in zip(BARS,Z[i])if use]),k=int(Z[i].sum()),
             votes=show([BARS[x]for x in H[t]]),tied=int(tie[i]),**{k:BARS[u[i]]for k,u in rules.items()},
             **{'hit_'+k:int(Z[i,u[i]])for k,u in rules.items()},**{'mean'+str(b):x for b,x in zip(BARS,p[i])}))
    write(dest/'observed_scores.csv',by)
    baselines=[]
    for j,I in [('all',group>0),('single',single),('double',Z.sum(1)==2),('triple',Z.sum(1)==3)]+[('z'+str(a),group==a)for a in range(1,5)]:
        baselines.append(dict(subset=j,cases=int(I.sum()),uniform_expected=Z[I].sum()/3,
                **{k:int(Z[np.where(I)[0],u[I]].sum())for k,u in rules.items()}))
    write(dest/'observed_baselines.csv',baselines)
    # Conditional enumeration, preserving each group's empirical top-label frequencies.
    ways=Counter({0:1});ind=[]
    for a in range(1,5):
        I=group==a;truth=Z[I];votes=v[I]
        variants=set(itertools.permutations(votes.tolist()))
        q=Counter(int(truth[np.arange(len(votes)),np.asarray(w)].sum())for w in variants)
        ind.append(dict(group=a,n_distinct=len(variants),actual=int(top[I].sum()),counts={str(h):n for h,n in q.items()}))
        nxt=Counter()
        for i,u in ways.items():
            for j,w in q.items():nxt[i+j]+=u*w
        ways=nxt
    detail=dict(legacy=baselines,by_group=ind,permutation={str(k):ways[k]for k in sorted(ways)},arrangements=sum(ways.values()),
          at_least_observed=sum(w for k,w in ways.items()if k>=int(top.sum())),ties=sum(tie),changed_from_16=int((v!=1).sum()),
          hit_when_changed=int(top[v!=1].sum()),health_old_votes=int(sum(any(parse(q['old_states']))for q in old if q['condition']=='1')),
          health_over_half=int((P[c==1].max(1)>.5).sum()),count_ood=sum(int(q['ood'])for q in old))
    report(dest/'observed.json',detail)
    return detail
def encode(y):
    # First three coordinates for replacement, next three for B, last three for S.
    return np.column_stack((y!=0,y==1,y==2)).astype(float)
def predict(x,y,w,q):
    w=w/w.sum()
    centre=w@x
    scale=np.maximum(np.sqrt(w@((x-centre)**2)),1e-9)
    a=(x-centre)/scale;v=(q-centre)/scale
    mean=w@y
    coef=np.linalg.solve(a.T@(w[:,None]*a)+.1*np.eye(x.shape[1]),a.T@(w[:,None]*(y-mean)))
    return v@coef+mean
def real_static():
    old,hits,g,c,r,y,field,batches=prepare()
    f=np.array([float(h['peak_Hz'])for h in hits])
    v=normal(np.array([[float(h['phi'+str(j+1)])for j in range(5)]for h in hits]))
    x=np.zeros((len(g),6));pos=np.zeros(len(g))
    for i in range(1,5):
        I=g==i;u=I&(c==1)
        x[I,0]=f[I]/np.median(f[u])-1
        x[I,1:]=v[I]-normal(v[u].mean(0))
        pos[I]=(c[I]-2)/(int(c[I].max())-2)
    sim=masked_predictions(343)
    a=sim['X_M1'];p=normal(a[:,2:7]);fe=np.column_stack((a[:,1],p-p[:1]))
    return (g,c,y,field,batches,x,pos,fe,encode(cat(sim['y_exp3'])))
def fit_all(dest):
    g,c,y,field,batches,x,pos,fe,fey=real_static()
    yy=encode(y);rows=[];raw=[];folds=[]
    for regime in ('hit','condition','group'):
        details=defaultdict(list)
        for (a,b),batch in zip(field,batches):
            out=defaultdict(list)
            for j in batch:
                train=(c>1)
                if regime=='hit':
                    train[j]=False
                    assert train[batch].sum()==len(batch)-1
                elif regime=='condition':
                    train[batch]=False
                    assert not train[batch].any()
                else:
                    train[g==a]=False
                    assert not train[g==a].any()
                weights=np.array([1/sum(train&(g==g[t])&(c==c[t])) for t in np.flatnonzero(train)])
                n=round(weights.sum());weights=weights/n
                assert abs(weights.sum()-1)<1e-12
                u=x[train];v=yy[train];target=x[j]
                fw=np.full(len(fe),1/len(fe))
                diff=((u-target)/np.maximum(np.sqrt(weights@((u-weights@u)**2)),1e-9))**2
                closest=np.argmin(diff.sum(1))
                dist=abs(pos[train]-pos[j]);near=dist<=dist.min()+1e-10
                P={'prior':weights@v,'order':(weights[near]@v[near])/weights[near].sum(),
                    '1NN':v[closest],'data':predict(u,v,weights,target),
                    'FE343':predict(fe,fey,fw,target),
                    'coupled':predict(np.vstack((u,fe)),np.vstack((v,fey)),np.r_[weights,fw],target)}
                folds.append(dict(split=regime,hit=int(j+1),group=a,condition=b,training_hits=int(train.sum()),training_cases=n,
                    nearest=int(np.where(train)[0][closest]+1),same_case=int((g[train][closest],c[train][closest])==(a,b)),
                    indices=show(np.where(train)[0]+1)))
                for name,val in P.items():
                    out[name].append(val)
                    raw.append(dict(split=regime,model=name,hit=int(j+1),group=a,condition=b,
                        **{t+str(k):v for t,z in zip(('active','B','S'),val.reshape(3,3))for k,v in zip(BARS,z)}))
            # Scoring starts after all outputs have been written in memory.
            for name,val in out.items():
                s=np.mean(val,axis=0).reshape(3,3)
                actual=y[batch[0]]
                assert np.all(y[batch]==actual)
                first=int(np.argmax(np.round(s[0],12)))
                guess=np.where(s[0]>.5+1e-12,1+(s[2]>s[1]+1e-12).astype(int),0)
                present=actual>0;d=guess>0
                row=dict(split=regime,method=name,group=a,condition=b,n_hits=len(batch),kind=show(actual),prediction=show(guess),
                    n_true=int(present.sum()),first=BARS[first],any_hit=int(present[first]),exact=int(np.array_equal(present,d)),
                    typed=int(np.array_equal(actual,guess)),n_wrong=int((d!=present).sum()),false_positive=int((d&~present).sum()),
                    false_negative=int((present&~d).sum()),inactive=int(not np.any(d)))
                rows.append(row);details[name].append(row)
    summary=[]
    for split,method in sorted({(q['split'],q['method'])for q in rows}):
        p=[q for q in rows if q['split']==split and q['method']==method];assert len(p)==24
        for subset,t in [('all',p),('single',[q for q in p if q['n_true']==1]),('multiple',[q for q in p if q['n_true']>1])]+[('z'+str(i),[q for q in p if q['group']==i]) for i in range(1,5)]:
            summary.append(dict(split=split,method=method,subset=subset,conditions=len(t),**{k:sum(q[k]for q in t)for k in ('any_hit','exact','typed','n_wrong','false_positive','false_negative','inactive')}))
    write(dest/'folds.csv',folds);write(dest/'hit_scores.csv',raw);write(dest/'group_decisions.csv',rows);write(dest/'group_scores.csv',summary)
    return [t for t in summary if t['subset']=='all']
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks require Python assertions')
    dest=create('labtransfer')
    if '--raw' in sys.argv:source(dest)
    print(direct(dest));print(fit_all(dest));compare(dest)

