"""Small RF ablation. No parameter search. This refits classification only, not severity.
All model inputs are reconstructed using numerical extracts in lab_transfer/.
Reference uses Python 3.10.21 and sklearn 1.7.2. Independent sensitivity uses 1.0.2.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from label_transfer import *
def transform(x,group,c,healthy,leave=False):
    # x includes observed f and unit shape only. No replacement labels.
    H=healthy[0];b=normal(healthy[2:7])
    modes=['legacy','uncorrected','frequency','rotation']
    result={k:[]for k in modes}
    for j,(u,g)in enumerate(zip(x,group)):
        I=(group==g)&(c==1)
        if leave:I[j]=False
        v=x[I]
        assert len(v)>=1
        fg=np.median(v[:,0]);a=normal(v[:,1:].mean(0));f=u[0];s=u[1:]
        df=f/fg-1;off=fg/H-1
        # Shortest orthogonal rotation carrying group-healthy a to FE-healthy b.
        K=np.outer(b,a)-np.outer(a,b)
        Q=np.eye(5)+K+K@K/(1+a@b)
        assert np.max(abs(Q@a-b))<1e-12 and np.max(abs(Q.T@Q-np.eye(5)))<1e-12
        assert np.max(abs(s@s-1))<1e-12
        for name,r in result.items():
            if name=='rotation':h=Q@s;ref=b
            else:h=s;ref=a
            raw=f if name in ('legacy','uncorrected') else H*(1+df)
            rel=df-off if name=='legacy'else df
            r.append(np.r_[raw,rel,h,h-ref,(h@ref)**2])
    return {n:np.array(t)for n,t in result.items()}
def identity(X,v):
    return [float(np.median(abs(X[:,0]/v[0]-1-X[:,1]))),float(np.median(np.linalg.norm(X[:,2:7]-v[2:7]-X[:,7:12],axis=1))),
            float(np.median(abs(X[:,-1]-(normal(X[:,2:7])@normal(v[2:7]))**2)))]
def old_matrices():
    old,hits,g,c,r,y,field,batches=prepare()
    x=np.array([[float(q['bank_M1_Hz'])]+[float(q['x'+str(i+1)])for i in range(5)]for q in old])
    sim=masked_predictions(2000);temp=masked_predictions(343)
    ids=sim['representative_row_0based'];X=sim['X_M1'];T=temp['X_M1']
    q=read(D/'cases_2000.csv')
    orig=np.array([[int(row['old_'+str(i)])for i in BARS]for row in q])
    f=sim['y_exp3'];t=temp['y_exp3']
    k=np.count_nonzero(t,axis=1);wt=len(t)/4/np.bincount(k)[k]
    assert np.allclose(np.bincount(k,weights=wt),len(t)/4)
    trains={'legacy_id':(X,orig,None),'joined':(X,f,None),'unique':(X[ids],f[ids],None),
        'triple':(T,t,None),'by_count':(T,t,wt)}
    maps=transform(x,g,c,X[0]);loo=transform(x,g,c,X[0],True)
    assert all(np.array_equal(loo[n][c>1],v[c>1])for n,v in maps.items())
    assert all(abs(maps['legacy'][i,1]-float(q['old_delta']))<1e-12 and abs(maps['uncorrected'][i,1]-float(q['raw_delta']))<1e-12 for i,q in enumerate(old))
    return trains,maps,loo
def train(X,Y,wt,test):
    from sklearn.ensemble import RandomForestClassifier
    ans=np.zeros((5,len(test),3,7))
    for i in range(5):
        for b in range(3):
            m=RandomForestClassifier(n_estimators=50,max_depth=8,random_state=42+i,n_jobs=1)
            m.fit(X,Y[:,b],sample_weight=wt)
            assert np.array_equal(m.classes_,np.arange(7))
            ans[i,:,b]=m.predict_proba(test)
    assert np.allclose(ans.sum(3),1)
    prob=ans[:,:,:,1:].sum(3).mean(0)
    votes=np.eye(7)[np.argmax(ans,axis=3)].sum(0).argmax(2)
    return prob,votes,ans
def distance(X,test):
    # Reproduce the archived, unstandardized diagnostic, with self-neighbor included.
    from sklearn.neighbors import NearestNeighbors
    n=NearestNeighbors(n_neighbors=5,algorithm='auto',n_jobs=1).fit(X)
    d=n.kneighbors(X)[0].mean(1)
    t=n.kneighbors(test)[0].mean(1)
    return t,np.percentile(d,95)
def run(dest,raw=False):
    import sklearn,scipy,platform
    trains,maps,loo=old_matrices()
    old,hits,g,c,r,y,field,batches=prepare()
    if raw:
        for key,path in [('legacy','X_exp_M1only_corrected.npy'),('uncorrected','X_exp_M1only.npy')]:
            x=np.load(ALIGN/path,allow_pickle=False)
            assert np.max(abs(maps[key]-x))<1e-12
    ref=trains['legacy_id'][0][0]
    check={}
    for n,t in {'train':trains['legacy_id'][0],**maps}.items():
        a,b,d=identity(t,ref)
        check[n]={'f_median':a,'phi_median':b,'MAC_median':d}
    out=[];cases=[];meta={};cube=[]
    hs=np.flatnonzero(c==1)
    full=np.concatenate(list(maps.values())+[v[hs]for v in loo.values()])
    archive=np.array([[float(q['prob'+str(k)])for k in BARS]for q in old])
    prev=np.array([parse(z['old_states'])for z in old])
    tie_hits=[]
    for bank,(X,Y,w) in trains.items():
        print(bank,flush=True)
        dist,tol=distance(X,full)
        prob,votes,probs=train(X,Y,w,full)
        cube.append(probs)
        for k,name in enumerate(maps):
            I=slice(69*k,69*k+69);J=slice(69*4+10*k,69*4+10*k+10)
            p=prob[I];v=votes[I];hot=prob[J];hv=votes[J]
            if bank=='legacy_id' and name=='legacy':
                top=np.array([BARS.index(int(q['old_top1']))for q in old])
                meta.update(max_probability_difference=np.max(abs(p-archive)),same_top=int((p.argmax(1)==top).sum()),
                    same_argmax_vote_state=int((v==prev).all(1).sum()),legacy_matches_1e_10=int((abs(p-archive).max(1)<1e-10).sum()))
            records=[]
            for batch,(a,b)in zip(batches,field):
                true=y[batch[0]]>0
                one,tie=mode(np.argmax(p[batch],1))
                mean=p[batch].mean(0);rank=mean.argmax()
                pred=mean>.5
                record=dict(library=bank,features=name,group=a,condition=b,n_true=int(true.sum()),
                    actual=show(true),guess=show(pred),hit_vote=int(true[one]),hit_mean=int(true[rank]),top_vote=BARS[one],top_mean=BARS[rank],
                    tied=int(tie),exact=int(np.array_equal(true,pred)),n_wrong=int((true!=pred).sum()),n_called=int(pred.sum()),
                    prob10=mean[0],prob16=mean[1],prob28=mean[2])
                records.append(record);cases.append(record)
            count=lambda k:sum(r[k]for r in records)
            z=dict(library=bank,features=name,train_rows=len(Y),ood_threshold=tol,
                 outside=int((dist[I]>tol).sum()),vote=count('hit_vote'),mean=count('hit_mean'),
                 single_vote=sum(r['hit_vote']for r in records if r['n_true']==1),ties=count('tied'),
                 exact=count('exact'),n_wrong=count('n_wrong'),total_positive=count('n_called'),
                 healthy_argmax_any=int(np.any(v[hs]>0,axis=1).sum()),healthy_05_any=int((p[hs].max(1)>.5).sum()),
                 healthy_loo_argmax_any=int(np.any(hv>0,axis=1).sum()),healthy_loo_05_any=int((hot.max(1)>.5).sum()),
                 improved_loo=int(((p[hs].max(1)>.5)&(hot.max(1)<=.5)).sum()))
            out.append(z)
    write(dest/'forest.csv',out);write(dest/'forest_conditions.csv',cases)
    np.savez_compressed(dest/'forest_scores.npz',probabilities=np.stack(cube),features=full,
        libraries=np.array(list(trains)),mappings=np.array(list(maps)),health_index=hs)
    note=dict(python=platform.python_version(),sklearn=sklearn.__version__,scipy=scipy.__version__,numpy=np.__version__,
        identity=check,reproduction=meta,axes='library,seed,feature strategy followed by healthy LOO,bar,class',
        sample_index='First 4x69 entries follow feature order. Last 4x10 are healthy leave-one-hit-out in same order.')
    report(dest/'forest_check.json',note)
    print(note)
    for u in out:print(*(u[k]for k in ['library','features','vote','mean','exact','n_wrong','healthy_loo_05_any','outside']))
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Checks require Python assertions')
    dest=create('labforest');run(dest,'--raw'in sys.argv)
    compare(dest,D/'sklearn_1.0.2' if '--older' in sys.argv else D)

