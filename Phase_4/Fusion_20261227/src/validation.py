"""Sensitivity analyses. No changes to locked choices or to previous phase data."""
from common import *
from modal import library,state,feature
from scipy.stats import spearmanr
def modal_check():
    lib=library();f0=lib[0,0,0][0]
    f={k:v[0]/f0 for k,v in lib.items()};lo=min(f.values());hi=max(f.values())
    x=read(R/'modal_hits.csv')
    raw=np.load(W/'raw.npy',mmap_mode='r')
    for row,signal in zip(x,raw):
        # Compare the same procedure after omitting each channel; trigger fixed.
        for j in range(5):
            row[f'drop{j+1}']=feature(np.delete(signal[:5],j,axis=0),float(row['t_resp']))[0]
    folds=[];agg=[]
    for meth in ['peak_Hz','short_Hz','late_Hz','archived_Hz',*[f'drop{j+1}'for j in range(5)]]:
        errors=[];mae=[];alphas=[];drift=[];ex=[];mech=[];sens=[];dvals=[]
        for g in range(1,5):
            def arr(c):return np.array([float(r[meth])for r in x if int(r['group'])==g and int(r['condition'])==c])
            base=arr(1);alpha=base[0]/f0;alphas.append(alpha)
            for i,test in enumerate(base[1:],2):
                errors.append([abs(test-f0),abs(test-base[0])])
                folds.append(dict(proc=meth,group=g,hit=i,first=base[0],pred_uncal=f0,meas=test,scale_f=alpha,apparent_K_over_M=alpha**2,abs_before=abs(test-f0),abs_fixed=abs(test-base[0])))
            for j,key in enumerate(state[g][1:],2):
                target=np.median(arr(j));h=np.median(base);ratio=target/h
                dvals.append(target-h)
                gap=max(lo-ratio,ratio-hi,0)*h
                ex.append(gap)
                if min(key)>=0:
                    pred=base[0]*f[tuple(key)]
                    mae.append([abs(target-f0*f[tuple(key)]),abs(target-base[0]),abs(target-pred)])
                    drift.append([target-h,(f[tuple(key)]-1)*h])
                near=min(f,key=lambda k:abs(f[k]-ratio))
                mech.append(np.array_equal(np.sign(near),np.abs(np.sign(key))))
                sens.append(all(not lo<=t/b<=hi for t in arr(j) for b in base))
        agg.append(dict(proc=meth,outside=sum(v>1e-8 for v in ex),more_than_025=sum(v>.25 for v in ex),outside_all_pairings=sum(sens),blind_loc=sum(mech),healthy_MAE_no=np.mean(errors,0)[0],healthy_MAE_1=np.mean(errors,0)[1],damage_MAE_fixed=np.mean(mae,0)[0],damage_MAE_nochange=np.mean(mae,0)[1],damage_MAE_scale=np.mean(mae,0)[2],rho=spearmanr(*np.array(drift).T).statistic))
    save('healthy_holdout.csv',folds);save('modal_sensitivity.csv',agg)
    for a in agg:print(a['proc'],*(round(float(a[k]),4)for k in list(a)[1:]))
    # data-only and hybrid comparison: only train on other groups for a matching replacement
    # state. Conditional on the group healthy reference. Evaluate at condition level.
    vals=[]
    for g in range(1,5):
        for j,key in enumerate(state[g][1:],2):
            if min(key)<0:continue
            a=lambda g,j:np.median([float(r['peak_Hz']) for r in x if int(r['group'])==g and int(r['condition'])==j])
            vals.append((g,j,key,a(g,j),a(g,1)))
    rows=[]
    for g,j,key,test,h in vals:
        neighbours=[v/w for gg,jj,kk,v,w in vals if gg!=g and kk==key]
        if not neighbours: continue
        pred=np.mean(neighbours)*h
        rows.append(dict(group=g,condition=j,key='|'.join(map(str,key)),n_other_groups=len(neighbours),test=test,healthy=h,FE=f[tuple(key)]*h,other_mean=pred,AE_null=abs(test-h),AE_FE=abs(test-f[tuple(key)]*h),AE_data=abs(test-pred)))
    save('cross_group.csv',rows)
    print('matched',len(rows),[np.mean([v[s]for v in rows])for s in ['AE_null','AE_FE','AE_data']])
def grouped():
    rows=read(R/'utility_by_bar.csv')
    fn=['hit','good','wrong','err_um','worse'];X={}
    for name in set(v['rule']for v in rows):
        d=np.zeros((336,len(fn)));n=np.zeros(336)
        for v in rows:
            if v['rule']!=name:continue
            k=int(v['member'])-1;d[k]+=[float(v[s])for s in fn];n[k]+=1
        assert (n==3).all()
        X[name]=d/n[:,None]
    gen=np.random.default_rng(2026122709)
    res=[];idx=gen.integers(0,336,size=(5000,336))
    for a,b in [('recover','static'),('verify','static'),('recover','verify'),('field','recover'),('verify','field'),('verify','detect'),('recover','info'),('verify','info'),('verify','power')]:
        delta=X[a]-X[b]
        for k,key in enumerate(fn):
            # descriptive member resampling bands. Fixed layout, not a population of new roofs.
            y=delta[:,k][idx].mean(1)
            res.append(dict(first=a,second=b,metric=key,mean=delta[:,k].mean(),p025=np.quantile(y,.025),p975=np.quantile(y,.975),greater=(delta[:,k]>1e-12).sum(),less=(delta[:,k]<-1e-12).sum()))
    save('member_sensitivity.csv',res)
    for r in res:
        if r['first']=='recover' and r['second']=='verify':print(r)
    # Recount all primary design decisions from individual records.
    tab=read(R/'utility_summary.csv')
    counts=[]
    with np.load(R/'utility_decisions.npz') as z:
        a=z['cases'];assert a.shape==(9*30240,18)
        for t in np.unique(a[:,1]).astype(int):
            rule=z['rules'][t]
            for group,ix in [('M',[1]),('B',[2]),('BM',[3]),('B+BM',[2,3])]:
                w=a[(a[:,1]==t)&np.isin(a[:,3],ix)]
                ht=(w[:,6]==1)&(w[:,8:11]==w[:,2:3]).any(1)
                ok=(w[:,7]==w[:,2])&(w[:,3]==w[:,11])
                bad=(w[:,11]>0)&~ok
                assert np.array_equal(ht,w[:,14]) and np.array_equal(ok,w[:,15])
                row=next(r for r in tab if r['rule']==rule and r['mask']=='all' and float(r['bg'])==0 and r['group']==group)
                for k,obs in [('hit',ht),('good',ok),('wrong',bad),('err_um',w[:,17])]:
                    assert abs(float(row[k])-np.mean(obs))<1e-10
                counts.append(dict(rule=rule,group=group,N=len(w),hit3=ht.sum(),good=ok.sum(),bad=bad.sum(),abstain=(w[:,11]==0).sum(),improved=(w[:,16]>w[:,17]+1e-7).sum(),worse=(w[:,16]<w[:,17]-1e-7).sum(),tail95=np.percentile(w[:,17],95),tail99=np.percentile(w[:,17],99)))
    save('counts.csv',counts)
if __name__=='__main__':modal_check();grouped()
