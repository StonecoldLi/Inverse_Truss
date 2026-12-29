"""Reporting only. Pandas and NumPy. Structure-level paired statistics."""
from pathlib import Path
import json,argparse
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];RES=ROOT/'results'
def df(key):return pd.read_csv(RES/(key+'.csv'),float_precision='round_trip')
def paired(v,seed=3104):
    v=v.sort_index()
    assert v.index.is_unique and np.isfinite(v.to_numpy()).all()
    labels=np.array(['_'.join(q.split('_')[1:3]) if q.startswith('dev_') else 'triangle' for q in v.index])
    rng=np.random.default_rng(seed)
    blocks=[np.flatnonzero(labels==k) for k in sorted(set(labels))]
    draw=np.column_stack([rng.choice(b,(2000,len(b))) for b in blocks])
    z=v.to_numpy()[draw]
    lo,hi=np.quantile(z.mean(axis=1),[.025,.975]);l,h=np.quantile(np.median(z,axis=1),[.025,.975])
    return dict(models=len(v),mean=v.mean(),lo=lo,hi=hi,median=v.median(),median_lo=l,median_hi=h,positive=int((v>0).sum()),negative=int((v<0).sum()))
def write(p,data):
    if not isinstance(data,pd.DataFrame):data=pd.DataFrame(data)
    data.to_csv(p,index=False,encoding='utf-8-sig')
def scopes(V):
    return {'regular':V<30,'coef':V.between(30,33),'interp':V.isin([34,35,38,39]),
        'outer':V.isin([36,37,40,41]),'patch':V.isin([42,43]),'point':V.isin([44,45]),
        'orig4':V.between(42,45),'side':V.between(46,49),'wind':V.between(50,53),
        'oblique':V.isin([54,55]),'dipole':V.isin([56,57]),'lower':V.isin([58,59]),
        'cluster':V.isin([60,61]),'field':V.isin([62,63]),'mix':V.isin([64,65]),
        'complex':V.between(54,65),'local16':V.between(42,45)|V.between(54,65),
        'original66':V.between(0,65),'background':V.between(66,77),'net12':V.between(86,97)}
def normdata():
    a=df('load/scores')
    b=df('enrich/scores');b=b[b.arm!='original'].copy()
    b['arm']='extra_'+b.arm+'_'+b.step.astype(str)
    z=df('bounded_test/scores');z=z[z.group.str.startswith('orig')].copy()
    z['arm']='band_'+z.arm+'_'+z.step.astype(str)
    z['tag']=z.model;z['cohort']=z.group.str.split('_').str[1];z['seed']=0
    h=df('robust/full');h['arm']='probe_'+h['filter']+'_'+h.step.astype(str);h['seed']=0
    s=pd.concat([a,b,z,h],ignore_index=True)
    assert not s.duplicated(['tag','arm','seed','slot']).any()
    return s
def loads(out):
    x=normdata()
    agg=[];pairs=[];parents=[]
    for grp,flag in scopes(x.slot).items():
        xs=x[flag]
        for segment in ['all','ID','large']:
            a=xs if segment=='all' else xs[xs.cohort==segment]
            vals={}
            for arm,y in a.groupby('arm'):
                if grp=='original66' and y.slot.nunique()<66:continue
                v=vals[arm]=y.groupby('tag')[['E','u','N','R','B_kN','joint']].mean()
                par=v.E
                row=dict(group=grp,scope=segment,arm=arm,n=len(y),n_cases=y.slot.nunique(),seeds=y.seed.nunique(),
                    units=len(par),ok=y.joint.sum(),rate=y.joint.mean(),E=par.mean(),parent95=par.quantile(.95),Emax=y.E.max(),
                    u=y.u.mean(),N=y.N.mean(),R=y.R.mean(),umax=y.u.max(),Nmax=y.N.max(),Rmax=y.R.max(),
                    worst_tag=y.loc[y.E.idxmax(),'tag'],worst_key=y.loc[y.E.idxmax(),'key'],
                    peak_B=y.B_kN.max(),mean_B=y.B_kN.mean(),cert=y.cert.sum(min_count=1))
                agg.append(row)
                if segment=='all':parents.extend(v.reset_index().assign(group=grp,arm=arm).to_dict('records'))
            if grp not in ('regular','complex','local16','orig4','interp','point','patch','original66'):continue
            for l,r in [('Aug','F24'),('AGNN','A1'),('CG24','F24'),('Aug','extra_block32_1'),('extra_block32_1','extra_GNN32_1'),
                ('extra_block32_1','extra_eig_1'),('F24','extra_eig_1'),('band_original_1','band_weights_1'),('band_standard_1','band_weights_1'),
                ('band_unconstrained_1','band_weights_1'),('probe_cheb_1','probe_fit_1'),('band_standard_2','band_weights_2'),
                ('Aug','band_weights_1'),('GNN','band_weights_1'),('CG96','band_weights_4')]:
                if l not in vals or r not in vals:continue
                for measure in ('E','B_kN'):
                    dz=vals[l][measure]-vals[r][measure]
                    if dz.isna().any():continue
                    pairs.append(dict(group=grp,scope=segment,first=l,second=r,measure=measure,**paired(dz)))
    for name,data in [('load',agg),('load_pairs',pairs),('load_models',parents)]:write(out/(name+'.csv'),data)
    a=df('load/envelope')
    h=df('bounded_test/envelope');h['tag']=h.model;h['arm']='band_'+h.arm+'_'+h.step.astype(str)
    z=df('robust/envelope');z['arm']='probe_'+z['filter']+'_'+z.step.astype(str)
    rec=[]
    for (arm,s),f in pd.concat([a,h,z],ignore_index=True).groupby(['arm','sign']):
        i=f.max_L.idxmax();t=f.loc[i]
        rec.append(dict(arm=arm,sign=s,n=f['count'].sum(),hits=f.hits.sum(),none=f.no_same.sum(),rate=f.hits.sum()/f['count'].sum(),
                  rate_macro=f.hit.mean(),L=f.mean_L.mean(),pos=f.mean_Lpos.mean(),bias=f.mae_bias.mean(),env=f.mae_env.mean(),
                  maxloss=t.max_L,tag=t.tag,member=t.worst_id,fe=t.worst_fe_key,pick=t.worst_pred_key,maxpos=f.max_Lpos.max()))
    write(out/'control.csv',rec)
    z=df('bounded_test/scores');z=z.query("arm=='weights'")
    tr=z.groupby(['group','step']).agg(n=('joint','size'),models=('model','nunique'),ok=('joint','sum'),E=('E','mean'),Emax=('E','max'),
            maxEnergy=('Eenergy','max'),maxu=('u','max'),maxN=('N','max'),maxR=('R','max'),cert=('cert','sum')).reset_index()
    write(out/'transfer.csv',tr)
    q=df('robust/probes');q=q[q.cohort=='large']
    write(out/'seeds.csv',q.groupby(['probe','model','step']).agg(n=('joint','size'),ok=('joint','sum'),E=('E','mean'),worst=('E','max')).reset_index())
    write(out/'probe_exceptions.csv',q[q.joint==0])


def damage(out):
    x=df('known/states');s=df('refined/checks')
    u=df('difference/paired');v=df('difference/equiv');v['method']=v.method+'_'+v.variant
    b=df('bounded_test/states');b['method']='bound'+b.step.astype(str)
    results=[]
    def row(tag,t,**info):
        good=t[[q+'_active' for q in 'uNR']].min(axis=1)>0
        p=t[good];v=p[[c+'_rel' for c in 'uNR']]
        ok=(v.max(axis=1)<=.02).sum()
        r=dict(sample=tag,**info,n=len(t),active=len(p),ok=ok,yield2=ok/max(1,len(p)),
               sta_err_max=t.sta_maxerr_um.max(),sta_err_med=t.sta_maxerr_um.median(),
               sta_over_sigma=(t.sta_maxerr_um>1.25*np.sqrt(2.)).sum(),total_ok=t.total_joint.sum(min_count=1) if 'total_joint' in t else np.nan)
        for q in 'uNR':
            a=t[t[q+'_active']==1]
            w=a[q+'_rel']
            r.update({q+'_n':len(a),q+'_med':w.median(),q+'_95':w.quantile(.95),q+'_max':w.max(),
                      q+'_med_common':p[q+'_rel'].median(),q+'_pos':(a[q+'_cos']>0).sum(),q+'_maxabs':t[q+'_abs'].max(),
                      q+'_fail':(w>1e-7).sum()})
        results.append(r)
    for tag,f in [('all',x),('surrogate',u),('equivalent',v),('learned',b)]:
        for method,z in f.groupby('method'):
            row(tag,z,method=method)
            for level,y in z.groupby('level'):
                row(tag,y,method=method,level=level)
                for pat,p in y.groupby('pattern'):row(tag,p,method=method,level=level,pattern=pat)
            for group,y in z.groupby('key'):row(tag,y,method=method,key=group)
    mask=(b.slot.isin([1,5,9])&b.level.isin([.001,.1])&(b.family!='TR'))
    for method,t in b[mask].groupby('method'):row('matched',t,method=method)
    write(out/'changes.csv',results)
    comp=[]
    for q in 'uNR':
        s0=s[s[q+'_active']==1]
        for method in ['update','rebuilt','diff']:
            v=s0[q+'_'+method+'_rel']
            b0=s[q+'_b_orig']
            comp.append(dict(method=method,component=q,rows=len(s),active=len(s0),failed=int((v>1.e-7).sum()),peak_rel=v.max(),
                peak_abs=s[q+'_'+method+'_abs'].max(),median_rel=v.median(),bound_max=b0.max(),violated=(s[q+'_update_abs']>b0).sum(),
                rel_bound_below=(s0[q+'_b_orig']<=(s0[q+'_norm']-s0[q+'_b_orig'])*1e-7).sum()))
    write(out/'precision.csv',comp)
    write(out/'exception_R.csv',s[(s.R_active==1)&(s.R_update_rel>1.e-7)])
    rec=[]
    J=df('known/jacobian')
    for h,z in J.groupby('h'):
        for q,floor in [('u',1.e-12),('N',1.e-6),('R',1.e-6)]:
            for label in ('inf','fd'):
                y=z[z[q+'_ref']>floor]
                v=y[q+'_'+label+'_abs']/y[q+'_ref']
                rec.append(dict(h=h,q=q,arm=label,rows=len(z),active=len(y),median=v.median(),q95=v.quantile(.95),
                     peak=v.max(),maxabs=z[q+'_'+label+'_abs'].max()))
    write(out/'tangent.csv',rec)
    du=[]
    for (arm,k),p in u.groupby(['method','level']):
        d=p[p.total_joint==1]
        a=d[(d.u_active*d.N_active*d.R_active)==1]
        bad=(a[['u_rel','N_rel','R_rel']].max(axis=1)>.02)
        du.append(dict(method=arm,level=k,n=len(p),total_ok=len(d),also_active=len(a),increment_fail=bad.sum(),
                      opposite=(a.u_cos<0).sum()))
    write(out/'total_vs_delta.csv',du)
def timing(out):
    raws=[df('time_'+k+'/raw') for k in ['field','moving','state']]
    data=pd.concat(raws)
    keys=['g','tag','family','scenario','stage','batch','rank','output','method']
    raw=data.groupby(keys,as_index=False).agg(reps=('cycle','nunique'),ms=('ms','median'),p25=('ms',lambda x:x.quantile(.25)),
                          p75=('ms',lambda x:x.quantile(.75)),min_ms=('ms','min'),max_ms=('ms','max'))
    assert raw.reps.min()>=7
    write(out/'time_per_model.csv',raw)
    ag=raw.groupby(keys[3:]).agg(n=('g','size'),p50=('ms','median'),avg=('ms','mean'),min=('ms','min'),max=('ms','max')).reset_index()
    write(out/'times.csv',ag)
    comp=[];allcomp=[]
    for tag,z in raw.groupby('tag'):
        d={(r.scenario,r.stage,r.batch,r['rank'],r.output,r.method):r.ms for _,r in z.iterrows()}
        def compare(scene,batch,r,outname,x,y,prex=0.,prey=0.,group='query'):
            tx=d[scene,group,batch,r,outname,x];ty=d[scene,group,batch,r,outname,y]
            initial=prey-prex
            breakeven=max(1,int(np.floor(initial/(tx-ty)))+1) if tx>ty else None
            allcomp.append(dict(tag=tag,scenario=scene,batch=batch,rank=r,output=outname,stage=group,baseline=x,target=y,
                base_ms=tx,new_ms=ty,pre_base=prex,pre_target=prey,diff_ms=tx-ty,factor=tx/ty,break_even_batches=breakeven,
                first_ratio=(tx+prex)/(ty+prey),saving_32=(tx*32+prex)-(ty*32+prey)))
        for r in [1,2,4]:
            for m in [1,32]:
                prep=lambda key:d['state','setup',1,0,'all',key]
                for y,p in [('FE_selected','selected'),('fullU_then_select','fullU'),('fullU_gather','fullU')]:
                    compare('state',m,r,'obs','refactor',y,prep('scatter'),prep(p))
                choices=['fullU_then_select','fullU_select_first','fullU_gather']
                d['state','query',m,r,'obs','fullU_fastest']=min(d['state','query',m,r,'obs',x] for x in choices)
                for x in choices+['fullU_fastest']:
                    compare('state',m,r,'obs',x,'FE_selected',prep('fullU'),prep('selected'))
                for y,p in [('FE_recover','fullU'),('FE_fulltable','fullUNR')]:
                    compare('state',m,r,'UNR','refactor',y,prep('scatter'),prep(p))
                compare('state',m,r,'UNR','FE_recover','FE_fulltable',prep('fullU'),prep('fullUNR'))
        if tag.startswith('dev_'):
            for m in [1,64]:
                for name in ['point','dense']:compare('moving',m,0,'vertical8',name+'_FE',name+'_adjoint',0,d['moving','setup',1,0,'all','adjoint'])
            for sc,m,b in [('regular',30,'FE_8'),('local',16,'FE')]:
                for st in ('cold','warm'):
                    for k in d:
                        if k[:2]==(sc,st) and k[-1]!=b:compare(sc,m,0,'UNR',b,k[-1],group=st)
    fields=['scenario','batch','rank','output','stage','baseline','target']
    temp=pd.DataFrame(allcomp)
    for sample,z in [('all',temp),('grids',temp[temp.tag.str.startswith('dev_')]),('triangle',temp[~temp.tag.str.startswith('dev_')])]:
        for colset,v in z.groupby(fields):
            values=v.set_index('tag')
            p=paired(values.diff_ms)
            q=paired(values.factor)
            comp.append(dict(scope=sample,**dict(zip(fields,colset)),**p,base_ms=v.base_ms.median(),new_ms=v.new_ms.median(),
              factor=q['median'],factor_lo=q['median_lo'],factor_hi=q['median_hi'],min_ratio=v.factor.min(),max_ratio=v.factor.max(),
              end_ratio=v.first_ratio.median(),threshold=v.break_even_batches.dropna().median() if v.break_even_batches.notna().any() else None,
              slow=v.break_even_batches.isna().sum(),first_save=int((v.first_ratio>1).sum())))
    write(out/'time_pairs.csv',comp)
    write(out/'time_pairs_models.csv',temp)
    t=df('time_field/quality')
    write(out/'time_precision.csv',t.groupby(['scenario','stage','method'],as_index=False).agg(E=('E','mean'),ok=('joint','sum'),n=('batch','sum'),maxrel=('max_rel','max')))
if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('--out',type=Path,required=True);cli.add_argument('--mode',default='all',choices=['all','loads','timing','damage'])
    args=cli.parse_args();out=args.out;out.mkdir(exist_ok=True,parents=True)
    for m,fn in [('loads',loads),('damage',damage),('timing',timing)]:
        if args.mode in ['all',m]:
            fn(out);print(m,'done',flush=True)

