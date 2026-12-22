"""Post-hoc, no rethresholding. Uses no labels except the rod index for scoring."""
def tail_average(h,y,valid):
    # Preserve fractional mass at the 5% boundary. h is (2, n_health, methods).
    whole,rest=divmod(h.shape[1],20)
    den=whole+rest/20.
    z=np.sort(h,axis=1)[:,-whole-int(rest>0):,:]
    assert np.isfinite(z).all()
    out=np.zeros_like(y,dtype=float)
    for i in range(y.shape[0]):
        for k in range(y.shape[-1]):
            a=y[i,:,:,k]
            hs=z[i,-whole:,k]
            beats=np.searchsorted(hs,a,'right')*.5+np.searchsorted(hs,a,'left')*.5
            if rest:
                edge=z[i,0,k]
                beats+=(rest/20.)*((a>edge)+.5*(a==edge))
            out[i,:,:,k]=beats/den
    return out*valid
def risk_check(sp):
    graphs=[]
    existing=read(V/'census/exposure.csv').set_index('g')
    for fold,q in sp[sp.role=='dev'].groupby('fold'):
        assert len(q)==10
        healthy={g:np.load(V/f'risk/{g}.npy',allow_pickle=False) for g in q.index}
        allh=np.concatenate(list(healthy.values()),axis=1)
        for g in q.index:
            with np.load(A/f'registry/{g}.npz',allow_pickle=False) as f:
                role=f['member_role'];members=f['member_ids'].astype(str)
            a=np.load(V/f'census/{g}.npy',allow_pickle=False)
            ok=(a[...,1]>0)&(a[...,2:5]==np.arange(len(members))[None,None,:,None,None]).any(axis=-1)
            others=np.concatenate([v for k,v in healthy.items() if k!=g],axis=1)
            values={'pooled10':tail_average(allh,a[...,0],ok),'peers9':tail_average(others,a[...,0],ok),
                    'own1':tail_average(healthy[g],a[...,0],ok),'listed':ok}
            for name,keep in [('all',np.ones(len(role),bool)),('other',~np.isin(members,list(ids(existing.loc[g,'excluded_ids']))))]:
                masks=[(role==r)&keep for r in sorted(set(role))]
                avg={k:sum(v[:,:,m,:].mean(axis=(1,2)) for m in masks)/3 for k,v in values.items()}
                for i,noise in enumerate(['main','fixed']):
                    for j,method in enumerate(labels):
                        graphs.append(dict(g=g,method=method,noise=noise,exposure=name,fold=fold,n=2*int(keep.sum()),
                            **{k:v[i,j] for k,v in avg.items()}))
    df=pd.DataFrame(graphs)
    save('ranking_by_graph',df)
    keys=['g','exposure','noise','method']
    orig=read(V/'risk/graphs.csv').set_index(keys).sort_index()
    tested=df.set_index(keys).sort_index()
    assert orig.index.equals(tested.index) and len(orig)==1080
    equal(orig[['listed','cross']],tested[['listed','pooled10']],'ranking_by_graph')
    sums=[];diffs=[]
    for (lev,ns),q in df.groupby(['exposure','noise']):
        more=q[q.method.str.startswith('R3_')].groupby(['g','n'])[['listed','pooled10','peers9','own1']].mean().reset_index()
        more['method']='R3_mean'
        z=pd.concat([q,more])
        for method,f in z.groupby('method'):
            sums.append(dict(exposure=lev,noise=ns,method=method,n=f.n.sum(),graphs=len(f),
                        **{k:f[k].mean() for k in ['listed','pooled10','peers9','own1']}))
        for col in ['pooled10','peers9','own1']:
            mat=z.pivot(index='g',columns='method',values=col)
            for a,b in [('M3','A0'),('M3','P10'),('Role3','M3'),('R3_mean','M3'),('R3_mean','P10'),('R3_mean','Role3')]:
                d=100*(mat[a]-mat[b])
                diffs.append(dict(exposure=lev,noise=ns,a=a,b=b,reference=col,delta_pp=d.mean(),gain=(d>1e-12).sum(),
                                  loss=(d< -1e-12).sum(),tie=(abs(d)<=1e-12).sum()))
    save('ranking_summary',sums)
    save('ranking_pairs',diffs)
    q=read(V/'risk/summary.csv').merge(pd.DataFrame(sums),on=['exposure','noise','method','n','graphs'],validate='one_to_one')
    assert len(q)==36
    equal(q.partial_joint,q.pooled10,'ranking summary')
    orig=read(V/'risk/paired.csv')
    d=pd.DataFrame(diffs)
    paired=orig.merge(d[d.reference=='pooled10'],on=['exposure','noise','a','b'],validate='one_to_one')
    assert len(paired)==24
    for k in ['delta_pp','gain','loss']:equal(paired[k+'_x'],paired[k+'_y'],k)
    note('ranking_graphs_summaries_pairs',[len(df),len(q),len(paired)])
