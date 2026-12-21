"""Paired, stratified whole-structure statistics. Use the bundled python with pandas."""
from common07 import *
import pandas as pd
D=R/'test'
def df(s):return pd.read_csv(D/(s+'.csv'),encoding='utf-8-sig')
def out(name,data):
    if not isinstance(data,pd.DataFrame):data=pd.DataFrame(data)
    write(D/(name+'.csv'),data.to_csv(index=False,lineterminator='\n').encode('utf-8-sig'))
def sets(a):
    yield 'all',a
    for s,f in a.groupby('scale'):yield s,f
    for s,f in a.groupby('family'):yield s,f
    for j,g in [('small',a[a.scale.isin(['S1','S2','S3'])]),('large',a[a.scale.isin(['S4','S5'])]),('all',a)]:
        if j!='all':yield j,g
        for e,f in g.groupby('train_any'):yield j+('_design' if e else '_unseen'),f
        for h in ['S_grid','M_grid','S_size','M_size','S_scale','M_scale']:
            for e,f in g.groupby(h):yield j+'_'+h+str(e),f
def groups(v):
    for k,a in v.groupby('group'):
        yield k,a
        if k in ('X','outer','inner','local'):
            for j,f in a.groupby('kind'):
                yield k+'_'+j,f
                if k=='outer':
                    for s,g in f.groupby('side'):yield k+'_'+j+'_'+s,g
def resample(f):
    idx=f[['family','scale','tag']].drop_duplicates().sort_values('tag').reset_index(drop=True)
    gen=np.random.default_rng(3104);vec=[]
    for name,t in idx.groupby(['family','scale']):
        if len(t)<2:return None
        vec.append(gen.choice(t.index.to_numpy(),size=(2000,len(t)),replace=True))
    return np.hstack(vec)
def aggregate(a,scope,group):
    m=['E','u','N','R','u_RMSE','N_RMSE','R_RMSE','equil','constitutive','reaction','peak_abs_mm','point_abs_mm',
       'peak_hit','strict_hit','dist_m','critical_MAE','critical_mean_signed','tension_kN','compression_kN']
    by=a.groupby(['arm','seed','tag'],sort=True)[m].mean()
    qcols=list('uNR')+['E']
    tails=by[qcols].groupby(level=['arm','seed']).quantile(.95).groupby(level=0).mean()
    med=by[qcols].groupby(level=['arm','seed']).median().groupby(level=0).mean()
    fh=[q+'_'+suffix for q in ['all','u','N','R'] for suffix in ('hit2','hit99','joint')]+['critical_n','critical_flip']
    avg=by.groupby(level=0).mean().join(tails.add_suffix('_P95')).join(med.add_suffix('_median')).join(a.groupby('arm')[fh].sum())
    avg['arm']=avg.index;avg['scope']=scope;avg['group']=group
    avg['parents']=a.tag.nunique();avg['n_per_seed']=len(a)//27;avg['total']=len(a)//9
    return avg.reset_index(drop=True)
def contrast(v,scope,group):
    by=v.groupby(['arm','seed','tag'])[['E','u','N','R']].mean()
    vals={a:by.loc[a].to_numpy().reshape(3,-1,4) for a in arms}
    b0,b1,b2,b3=[vals[a] for a in arms[:4]]
    contrasts={'load':((b0+b2)/2,(b1+b3)/2),'architecture':((b0+b1)/2,(b2+b3)/2),
         'interaction':(b2-b3,b0-b1)}
    for m,n in [('B00','B11'),('B10','B11'),('B01','B11'),('B00','B01'),('B00','B10'),('B11','M'),
                ('B11','recovered'),('B11','hard'),('recovered','hard'),('hard','energy'),('hard','balance')]:
        contrasts[m+'-'+n]=(vals[m],vals[n])
    ids=resample(v)
    for k,(a,b) in contrasts.items():
        diff=a-b
        if ids is not None:
            q=np.quantile(diff.mean(0)[ids].mean(1),[.025,.975],axis=0)
        for j,c in enumerate(['E','u','N','R']):
            ds=diff[:,:,j].mean(1)
            rec=dict(scope=scope,group=group,q=c,effect=k,parents=b.shape[1],difference=ds.mean(),seed11=ds[0],seed29=ds[1],seed47=ds[2],
                   reference=a[:,:,j].mean(),alternative=b[:,:,j].mean(),n_per_seed=len(v)//27)
            if ids is not None:rec.update(lo=q[0,j],hi=q[1,j])
            if k!='interaction':rec.update(median_gain=np.median(ds/a[:,:,j].mean(1)))
            yield rec
def main():
    sc=js(D/'scored.json')
    assert all(sha(D/(k+'.csv'))==s for k,s in sc['files'].items())
    main=df('scores');known=df('seen_X');aux=df('wind_aux')
    for a,n in [(main,3000),(known,36),(aux,240)]:
        assert len(a)==n*54 and a.valid.min()==1 and not a.duplicated(['arm','seed','mode','tag','key']).any()
        assert a.groupby(['arm','seed','mode']).size().eq(n).all()
        assert (a.groupby(['tag','key']).size()==54).all()
        assert np.isfinite(a[['E','u','N','R']].values).all()
    cols=['E','u','N','R','equil','constitutive','reaction','u_RMSE','N_RMSE','R_RMSE','critical_MAE','peak_hit']
    out('by_seed',pd.concat([a.groupby(['role','arm','mode','group','seed'])[cols].mean().reset_index() for a in [main,known,aux]]))
    grid=df('roster').rename(columns={'seat_id':'tag'})
    a=main[main['mode']=='fixed'].merge(grid[['tag','train_any','S_grid','M_grid','S_size','M_size','S_scale','M_scale']],on='tag',validate='many_to_one')
    a['peak_abs_mm']=a.peak_gap.abs()*1000
    a['point_abs_mm']=a.same_signed.abs()*1000
    for k in ['tension','compression']:a[k+'_kN']=(a['pred_'+k]-a['FE_'+k]).abs()/1000
    assert a.groupby(['tag','arm','seed']).size().eq(50).all()
    data=[];pairs=[];parents=[]
    for g,v in groups(a):
        f=v.groupby(['arm','seed','family','scale','tag','grid_class','bars'])[cols].mean().reset_index()
        f['group']=g;parents.append(f)
        for scope,sel in sets(v):
            if scope not in ('all','small','large') and g not in ['inner','template','X','local']:continue
            data.append(aggregate(sel,scope,g))
            if scope not in ('all','small','large','small_design','small_unseen','large_design','large_unseen','all_design','all_unseen') and g!='inner':continue
            pairs.extend(contrast(sel,scope,g))
        print(g,flush=True)
    out('summary',pd.concat(data));out('paired',pairs);out('per_structure',pd.concat(parents))
    b=known[known['mode']=='fixed'];small=a[a.scale.isin(['S1','S2','S3'])]
    cross=[]
    for label,t in [('seen_X',b),('new_X',small[small.group=='X']),('new_template',small[small.group=='template']),
                    ('large_X',a[(a.group=='X')&a.scale.isin(['S4','S5'])])]:
        for kind,j in [('all',t)]+list(t.groupby('kind')):
            for ar,h in j.groupby('arm'):
                u=h.groupby(['family','scale','tag','seed'])[cols].mean().groupby(level=[0,1]).mean()
                cross.append(dict(label=label,arm=ar,kind=kind,family='all',scale='all',parents=h.tag.nunique(),n_per_seed=len(h)//3,**u.mean()))
                for (fam,sc),r in u.iterrows():
                    z=h[(h.family==fam)&(h.scale==sc)]
                    cross.append(dict(label=label,arm=ar,kind=kind,family=fam,scale=sc,parents=z.tag.nunique(),n_per_seed=len(z)//3,**r))
    out('generalization',cross)
    w=df('wind_diagnostics')
    out('wind_summary',w[w['mode']=='fixed'].groupby(['arm','group','diagnostic'])[['E','u','N','R','u_abs','N_abs','R_abs','u_near','N_near','R_near']].agg(['mean','max']).pipe(flat))
    e=df('envelopes');e['rate']=e.control_hits/e.eligible
    rows=[]
    for (ar,sign),z in e[e['mode']=='fixed'].groupby(['arm','sign']):
        rows.append(dict(arm=ar,sign=sign,group_n=len(z),mean_rate=z.rate.mean(),eligible=z.eligible.sum(),hits=z.control_hits.sum(),ties=z.ties.sum(),mean_MAE=z.MAE.mean()))
    out('envelope_summary',rows)
    z=a[a.group=='inner']
    out('peaks',z.groupby(['arm','scale','family'])[['peak_abs_mm','point_abs_mm','peak_hit','strict_hit','dist_m','critical_MAE','critical_flip','critical_n']].mean().reset_index())
    events=[]
    for arm in ['hard','energy','balance','recovered','B11','M']:
        u=z[z.arm==arm].set_index(['tag','seed','key']).sort_index()
        for base in ['hard','B11']:
            h=z[z.arm==base].set_index(['tag','seed','key']).sort_index()
            ok=u.equil<h.equil;improved=u.E<h.E
            events.append(dict(arm=arm,base=base,n=len(u),eq_better=ok.sum(),E_better=improved.sum(),both=(ok&improved).sum(),
              conflict=(ok&(u.E>h.E)).sum(),MEAN_R2_N=u.N_R2.mean(),NEAR=int(u.u_near.sum()+u.N_near.sum()+u.R_near.sum())))
    out('conflicts',events)
    print('succeeded')
def flat(y):
    y.columns=['_'.join(z) for z in y.columns];return y.reset_index()
if __name__=='__main__':main()
