"""Secondary tables. No additional model selection. Pandas, numpy."""
from aggregate import *
def save(out,key,rows):
    write(out/(key+'.csv'),rows)
def median(v):return np.median(np.asarray(v,dtype=float))
def split(a):
    for entity in ['all','grids','triangle']:
        s=a if entity=='all' else a[(a.tag.str.startswith('dev_'))==(entity=='grids')]
        if len(s):yield entity,s
def uncertainty(out):
    q=df('robust/probes')
    v=q[(q.cohort=='large')&(q.probe<=3121)].copy()
    v['source']=np.where(v.model==0,'block','network')
    matched=[]
    for step,g in v.groupby('step'):
        for measure in ['E','joint']:
            z=g.groupby(['tag','source'])[measure].mean().unstack('source')
            matched.append(dict(step=step,measure=measure,block=z.block.mean(),network=z.network.mean(),**paired(z.block-z.network)))
    save(out,'four_seeds',matched)
    t=df('reliability/interval')
    w=t.groupby(['step','sign'],as_index=False).agg(present=('present','sum'),absent=('absent','sum'),strict=('strict','sum'),outside=('absent_verified','sum'),
                   open=('review','sum'),open_present=('undecided_present','sum'),losers=('losers','sum'),
                   unflagged=('unflagged','sum'),pairs=('possible_pairs','sum'),peak=('bmax','max'))
    save(out,'labels',w)
    t=df('reliability/post')
    r=[]
    for s,m in t.groupby('step'):
        for grp,flag in scopes(m.slot).items():
            z=m[flag]
            if len(z)==0:continue
            rec=dict(step=s,group=grp,n=len(z),**{k:z[k].sum() for k in ('actual','res','energy','either')})
            for q in 'uNR':
                av=z[q+'_abs'];cap=z[q+'_cap']
                rec.update({q+'_peak':cap.max(),q+'_median':cap.median(),q+'_cross':(av>cap).sum(),q+'_util':(av/cap).max()})
            r.append(rec)
    save(out,'bounds',r)
    t=df('reliability/increment')
    save(out,'background',t.groupby(['step','scenario']).agg(E=('E','mean'),worst=('maxE','max'),ok=('ok','sum')).reset_index())
    t=df('reliability/linearity')
    m=t.groupby('step',as_index=False).agg({**{k:'max' for k in ['u_lin','N_lin','R_lin','u_dif','N_dif','R_dif','reciprocal','equil','comp']},'workmin':'min','via_E':'mean','via_ok':'sum'})
    save(out,'consistency',m)
    k=df('bounded_test/states')
    rows=[]
    for step,m in k.groupby('step'):
        rec=dict(step=step,count=len(m),energy_failure=(m.EKerr>m.EKcap).sum(),max_util=(m.EKerr/m.EKcap).max())
        all_active=m[[c+'_active' for c in 'uNR']].min(axis=1)>0
        each=m[[c+'_relcap' for c in 'uNR']].max(axis=1)
        actual=m[[c+'_rel' for c in 'uNR']].max(axis=1)
        rec.update(common=int(all_active.sum()),prove2=int((all_active&(each<=.02)).sum()),
           false2=int((all_active&(each<=.02)&(actual>.02)).sum()),prove7=int((all_active&(each<=1e-7)).sum()))
        for c,tol in zip('uNR',[1e-12,1e-6,1e-6]):
            good=m[c+'_active']==1
            rec.update({c+'_fail':(m[c+'_abs']>m[c+'_cap']).sum(),c+'_joint2':(good&(m[c+'_relcap']<=.02)).sum(),
                        c+'_joint7':(good&(m[c+'_relcap']<=1e-7)).sum(),c+'_abs':(m[c+'_cap']<=tol).sum(),
                        c+'_worst':m.loc[good,c+'_rel'].max(),c+'_actual7':(good&(m[c+'_rel']<=1e-7)).sum()})
        rows.append(rec)
    save(out,'delta_guarantee',rows)
def sensitivity(out):
    t=df('gradient/sensitivity');rec=[]
    for (name,fam),z in t.groupby(['arm',t.tag.str.startswith('dev_')]):
        for c,tol in zip('uNR',[1e-12,1e-6,1e-6]):
            p=z[z[c+'_ref']>tol];v=p[c+'_rel']
            w=p.loc[v.idxmax()]
            rec.append(dict(arm=name,sample='grids' if fam else 'triangle',component=c,n=len(z),active=len(p),med=v.median(),q95=v.quantile(.95),
                 worst=v.max(),worst_g=w.g,member=w.member,key=w['key'],mag=w[c+'_ref'],absdiff=w[c+'_abs'],absmax=z[c+'_abs'].max(),exceed=(v>1e-7).sum()))
    save(out,'derivative',rec)
def scenario_times(out):
    rows=[];raws=[]
    for mode in ['time_catalog','time_dual','time_e2e']:
        x=df(mode+'/raw')
        assert x.groupby(['g','scenario','output','stage','method']).cycle.nunique().min()>=7
        z=x.groupby(['tag','g','scenario','output','stage','method']).ms.median().unstack('method').reset_index()
        raws.append(z.assign(experiment=mode))
        for (scenario,obs),h in z.groupby(['scenario','output']):
            for group,y in split(h):
                y=y.set_index('tag')
                def emit(stage,base,target):
                    t=y[y.stage==stage]
                    factor=t[base]/t[target]
                    a=paired(factor);diff=t[base]-t[target];b=paired(diff)
                    info={}
                    if mode=='time_catalog' and stage=='query':
                        k=y[y.stage=='setup']
                        extra=k[target]-k[base]
                        valid=diff>0
                        pay=np.maximum(1,np.ceil(extra[valid]/diff[valid]))
                        info=dict(pay=pay.median() if len(pay) else None,no_pay=(~valid).sum(),
                                  first_fast=int(((t[base]+k[base])>(t[target]+k[target])).sum()),first_factor=((t[base]+k[base])/(t[target]+k[target])).median())
                    rows.append(dict(experiment=mode,scenario=scenario,output=obs,sample=group,stage=stage,base=base,target=target,n=len(t),
                           time0=t[base].median(),time1=t[target].median(),speed=a['median'],lo=a['median_lo'],hi=a['median_hi'],
                           diff=b['median'],mean=b['mean'],meanlo=b['lo'],meanhi=b['hi'],shorter=b['positive'],longer=b['negative'],**info))
                if mode=='time_catalog':
                    for st in ('setup','query'):emit(st,'full','compact')
                if mode=='time_dual':
                    for a,b in [('block32','reciprocal'),('block32','both'),('both','reciprocal')]:emit('setup',a,b)
                if mode=='time_e2e':
                    for tg in ['Band2','GNN11','guard4']:emit('end_to_end','FE',tg)
    save(out,'extension',rows)
    save(out,'extension_individual',pd.concat(raws))
    x=df('time_e2e/quality')
    save(out,'e2e_accuracy',x.groupby(['scenario','method']).agg(n=('batch','sum'),hits=('hits','sum'),E=('E','mean'),
        FE_fallback=('actually',lambda v:(v=='fe').sum()),T_present=('T_present','sum'),T_loss=('T_maxloss_N','max'),T_miss=('T_miss','sum'),
        C_present=('C_present','sum'),C_loss=('C_maxloss_N','max'),C_miss=('C_miss','sum')).reset_index())
    r=[]
    x=df('time_catalog/checks')
    for k,z in split(x):
        r.append(dict(sample=k,n=len(z),m=z.n.sum(),full_med=median(z.bytes_full)/1048576,full_max=z.bytes_full.max()/1048576,sub_med=median(z.bytes_sub)/1048576,
                      sub_max=z.bytes_sub.max()/1048576,fraction=z.ratio.median(),abs_peak=z.diff_m.max()))
    save(out,'catalog_check',r)
    x=df('time_dual/checks');r=[]
    for (obs,method),y in x.groupby(['output','method']):
        for k,z in split(y):
            r.append(dict(sample=k,obs=obs,method=method,n=len(z),bars=z.members.sum(),ok=z.ok.sum(),rel=z.global_rel.max(),dmax=z.abspeak.max(),active_rel=z.max_active_rel.max(),
                      rho_diff=z.rho_maxdiff.max(),compliance=z.V_maxdiff.max(),factor_error=z.factor_error.max(),mem_mib=median(z.bytes)/1048576))
    save(out,'dual_check',r)
    x=df('time_state/quality');q=[]
    for k,z in split(x):
        a=z.groupby('tag').first()
        for col in ['selected_bytes','full_U_bytes','full_UNR_bytes']:
            q.append(dict(sample=k,label=col,count=len(a),min=a[col].min()/1024,med=median(a[col])/1024,max=a[col].max()/1024,
                 ratio=median(a[col]/a.full_U_bytes),relmax=z.max_rel.max(),u_peak=z.max_abs_u.max(),N_peak=z.max_abs_N.max(),R_peak=z.max_abs_R.max()))
    save(out,'state_check',q)
if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--out',type=Path,required=True);cli.add_argument('--mode',choices=['all','accuracy','timing'],default='all')
    args=cli.parse_args();args.out.mkdir(exist_ok=True,parents=True)
    if args.mode!='timing':uncertainty(args.out);sensitivity(args.out)
    if args.mode!='accuracy':scenario_times(args.out)

