"""Archive-only independent audit. Recompute derived quantities from saved arrays, never re-run inference."""
from statistics07 import *
def check():
    sc=js(D/'scored.json');st=js(D/'ref_pass.json');lock=js(D/'locked.json')
    assert js(R/'release.json')['release']<=lock['locked']<=st['completed']<=sc['completed']
    assert all(sha(D/(k+'.csv'))==s for k,s in sc['files'].items())
    assert all(sha(D/k)==s for k,s in lock['files'].items())
    assert len(df('attempts'))==60 and df('attempts').accepted.sum()==60
    a=df('roster');spl=pd.read_csv(S/'04/scale_split.csv')
    seen=set()
    for arm in ['M','S']:
        triples=set(zip(spl[arm+'_family'],spl[arm+'_m'],spl[arm+'_n']))
        assert all((int((row.family,row.m,row.n) in triples)==getattr(row,arm+'_grid')) for row in a.itertuples())
        seen.update((m,n) for f,m,n in triples)
    assert all(int((r.m,r.n) in seen)==r.train_any and r.m*r.n*8==r.bars for r in a.itertuples())
    assert a.groupby(['family','scale','train_any']).size().eq(2).all()
    for c in a.itertuples():
        z=read(D/'geometry'/c.seat_id/'pairs1.csv')
        assert len(z)==c.pairs and all(q['decision']=='distinct' and q['hard_source']=='False' for q in z)
    print('distinct',a.pairs.sum())
    allrows=pd.concat([df('scores'),df('seen_X'),df('wind_aux')],ignore_index=True)
    assert len(allrows)==176904 and allrows.valid.eq(1).all()
    g=allrows.query("mode=='fixed' and role=='main' and group=='inner'")
    means=g.groupby(['arm','seed'])[['E','u','N','R']].mean()
    summary=df('summary').query("scope=='all' and group=='inner'").set_index('arm')
    assert (means.groupby(level=0).mean()-summary[['E','u','N','R']]).abs().max().max()<1e-12
    si=df('paired').query("scope=='all' and group=='inner' and q=='E'").set_index('effect')
    temp=means.groupby(level=0).E.mean()
    assert abs((temp.B01+temp.B10-temp.B00-temp.B11)-si.loc['interaction','difference'])<1e-12
    ids=df('prediction_files').set_index(['tag','id']).sha.to_dict()
    data=[]
    for t,h in allrows.groupby('tag'):
        obs=load(D/'references'/(t+'.npz'));inp=load(D/'inputs'/(t+'.npz'))
        row=df('inputs').set_index('tag').loc[t]
        keys=row['keys'].split();maxerr=0.
        for (a,s,step),z in h.groupby(['arm','seed','step']):
            fid=f'{a}_{s}_{step}';p=D/'predictions'/t/(fid+'.npz');assert sha(p)==ids[t,fid]
            pred=load(p);z=z.drop_duplicates('key').set_index('key').loc[keys]
            e=[]
            for q,fl in zip(Q,floors):
                diff=((pred[q]-obs[q])**2).sum(1)**.5
                den=np.maximum((obs[q]**2).sum(1)**.5,fl)
                e.append(diff/den);maxerr=max(maxerr,np.max(abs(e[-1]-z[q])))
            maxerr=max(maxerr,np.max(abs(sum(e)/3-z.E)))
            if a=='B11' and step==20000:
                U=[]
                for ar in (obs,pred):
                    f=np.zeros_like(inp['F']);f[:,inp['free']]=ar['u'];U.append(f[:,2::3])
                ii=abs(U[0]);jj=ii.max(1)
                tie=ii>=jj[:,None]-np.maximum(1e-12,1e-8*jj)[:,None]
                uid=load(D/'ids'/(t+'.npz'))['node_ids'].astype(int)
                peak=np.argmin(np.where(tie,uid[None,:],10**12),axis=1)
                same=(U[1]-U[0])[np.arange(len(peak)),peak]
                assert np.max(abs(same-z.same_signed))<1e-11
        assert maxerr<1e-10
        data.append(dict(tag=t,n=len(keys),maxerr=maxerr))
    out('score_replay_audit',data)
    print('max score error',max(i['maxerr'] for i in data))
    c=df('local_contacts');d=df('projection').query("space=='all_development' and derived==0 and role=='main'")
    c=c.merge(d[['tag','key','dual']],on=['tag','key'],validate='one_to_one')
    assert len(c)==240 and c.n_contacts.sum()==7 and c.same_parent.sum()==0
    s=allrows.query("mode=='fixed' and group=='local'").merge(c[['tag','key','n_contacts','dual']],on=['tag','key'])
    results=[]
    for (arm,k),v in s.groupby(['arm','kind']):
        for l,f in [('all',v),('unseen',v[v.n_contacts==0]),('dual_clean',v[(v.n_contacts==0)&(v.dual==1)])]:
            results.append(dict(arm=arm,kind=k,subset=l,graphs=f.tag.nunique(),loads=len(f)//3,per_load=f.E.mean(),
                          per_graph=f.groupby('tag').E.mean().mean()))
    out('position_sensitivity',results)
    # A load-space novelty label alone is not a new source. Require location clearance for local actions.
    z=df('projection').query("space=='all_development'").merge(c[['tag','key','n_contacts']],on=['tag','key'],how='left')
    z['clean']=(z.new_independent.eq(1)&z.n_contacts.fillna(0).eq(0)).astype(int)
    counts=z.groupby(['role','group','kind','derived']).agg(n=('key','size'),dual=('dual','sum'),new_clean=('clean','sum'),
                 n_eff=('n_eff','mean'),eta=('eta','mean'),raw=('eta_raw','mean'),dup=('duplicate','sum')).reset_index()
    counts.loc[counts.group.eq('template'),['dual','new_clean','dup']]=np.nan
    out('independence',counts)
    q=allrows.query("arm=='B11' and mode=='fixed' and role=='main' and group=='inner'")
    out('worst_inner',q.nlargest(1,'E'))
    assert len(q)==720
    out('physical_extremes',pd.concat([q.nlargest(1,k).assign(criterion=k) for k in ('E','dist_m','critical_MAE','equil')]))
    issues={q:int(allrows[q+'_near'].sum()) for q in Q}
    dump(D/'audit_pass.json',dict(checked=len(allrows),vectors=int(df('prediction_files').n.sum()),fe=len(df('reference_checks')),
        unknown_R2=int(allrows[['u_R2','N_R2','R_R2']].isna().sum().sum()),near=issues,geo_pairs=int(df('roster').pairs.sum()),new_failures=0))
if __name__=='__main__':check()
