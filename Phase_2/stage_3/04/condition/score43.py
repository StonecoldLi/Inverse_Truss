"""S: fixed B11. Native totals and physically aligned deltas for every variant."""
from data43 import *
from score03 import valid_scores,channels

def evaluate(x,Y,W):
    # Keep response, IDs, key names, graph identity, density and variant flags out of inference.
    z={k:x[k] for k in GEOM};F=x['F'];g=b.graph(z)
    p=b.prediction(z,g,F,W,explicit=True)
    alt=b.prediction(z,g,F,W)
    valid=np.logical_and.reduce([np.isfinite(a).all(1) for a in p])
    if valid.any():
        for u,v in zip(p,alt):check(u[valid],v[valid],'factored forward',limit=1.e-10)
    ids={k:x[k] for k in IDS}
    truth=[Y[q] for q in b.Q]
    assert all(a.shape==v.shape and np.isfinite(a).all() for a,v in zip(truth,p))
    critical=np.argsort(-abs(Y['N']),axis=1,kind='stable')[:,:int(np.ceil(.05*Y['N'].shape[1]))]
    scores,signed=valid_scores(z,ids,F,truth,p,critical,valid)
    def row(i):
        if not valid[i]:return dict(valid=0,reason='nonfinite_prediction',**{q+'_'+k:0 for q in b.Q for k in ('hit2','hit99','joint')})
        return dict(valid=1,**{k:('' if k.endswith('_R2') and not np.isfinite(v[i]) else v[i]) for k,v in scores.items()})
    return [row(i) for i in range(len(F))],dict(zip(b.Q,p)),dict(critical_row0=critical,signed_N=signed)
def mapped(z,x,q,i,ids):
    if q=='N':return z[q][i]
    dof=x['free' if q=='u' else 'fixed']
    v=np.zeros(len(ids));j=np.searchsorted(ids,dof)
    assert np.array_equal(ids[j],dof)
    v[j]=z[q][i]
    return v
def changes(x0,x,y0,y,p0,p,i0,i):
    # Unions preserve the newly constrained node in both channels.
    # Its u becomes zero, its previous R was zero. Never align by compressed column.
    assert all(np.array_equal(x0[k],x[k]) for k in ('member_ids','node_ids','connectivity'))
    out={};targets=[];pred=[]
    for q,f in zip(b.Q,b.o.FLOOR):
        ids=np.union1d(x0['free' if q=='u' else 'fixed'],x['free' if q=='u' else 'fixed']) if q!='N' else None
        yref=mapped(y0,x0,q,i0,ids);pref=mapped(p0,x0,q,i0,ids)
        dy=mapped(y,x,q,i,ids)-yref;dp=mapped(p,x,q,i,ids)-pref
        targets.append(dy[None]);pred.append(dp[None])
        out.update({q+'_FE_change_norm':norm(dy),q+'_FE_change_rel':norm(dy)/max(norm(yref),f),
                    q+'_pred_change_norm':norm(dp),q+'_pred_change_rel':norm(dp)/max(norm(pref),f),
                    q+'_delta_size':len(dy)})
    for k,v in channels(targets,pred).items():
        out['delta_'+k]='' if k.endswith('_R2') and not np.isfinite(v[0]) else v[0]
    return out
def main():
    gate()
    oldscores=index(read(R/'s_replay.csv'),'tag','seed','key')
    models=weights()
    registered=index(read(HERE/'variants.csv'),'tag','condition')
    known=index(read(HERE/'loads.csv'),'tag','condition','key')
    pairs=[];originals=[];verify=[];failed=[]
    for t in TAGS:
        r=roster[t];x0=original(t);y0=b.dev.targets(t,LOADS)
        info={k:r[k] for k in ('tag','parent','family','scale','cohort')}
        z0={};file0={}
        for seed,W in models.items():
            metrics,p0,extra=evaluate(x0,y0,W)
            z0[seed]=(metrics,p0)
            for q in b.Q:file0[q+'_'+str(seed)]=p0[q]
            for i,k in enumerate(LOADS):
                a=metrics[i];ref=oldscores[t,str(seed),k]
                assert ref['valid']=='1' and a['valid']==1 and ref['step']=='20000'
                err=max(abs(a[v]-float(ref[v])) for v in ('E','u','N','R','equil','reaction','constitutive'))
                assert err<=1e-10
                originals.append(dict(**info,seed=seed,key=k,**a,max_replay_abs=err))
        pack(HERE/'predictions'/(t+'_original.npz'),**file0)
        for c in TRIALS:
            rec=registered[t,c];file=HERE/rec['path'];assert sha(file)==rec['sha256']
            z=load(file)
            x={k:z[k] for k in GEOM+IDS+('F',)};y={q:z[q] for q in b.Q}
            assert np.array_equal(x['F'][:2],x0['F'])
            archive=dict(keys=z['keys'],phase=z['phase'])
            if c=='section':
                A=b.features(x,x['F'][:2]);B=b.features(x0,x0['F'])
                f={q:rel(a,v) for q,a,v in zip(b.Q,A,B)}
                assert min(f.values())>1e-10
                verify.append(dict(tag=t,area_sha=hasharr(x['area_m2']),EA_over_L_sha=rec['stiffness_sha'],**f))
            for seed,W in models.items():
                orig,p0=z0[seed]
                ms,p,extra=evaluate(x,y,W)
                for name,v in {**p,**extra}.items():archive[name+'_'+str(seed)]=v
                for i,(k,phase) in enumerate(zip(z['keys'],z['phase'])):
                    j=LOADS.index(k);ref=orig[j];metric=ms[i]
                    ld=known[t,c,k]
                    assert hasharr(x['F'][i])==ld['fixed_force_sha' if phase=='fixed' else 'rebuild_sha']
                    row=dict(**info,condition=c,phase=phase,key=k,seed=seed,arm='B11',distribution='S',state='H',step=20000,
                        row0=i,ref_row0=j,force_sha=hasharr(x['F'][i]),force_change_rel=rel(x['F'][i],x0['F'][j]),
                        original_valid=ref['valid'],common=int(ref['valid'] and metric['valid']),new_failure=int(ref['valid'] and not metric['valid']),
                        **metric)
                    if row['common']:
                        for name in ('E','u','N','R','equil','reaction','constitutive','critical_MAE'):
                            row['original_'+name]=ref[name]
                            row['gain_'+name]=ref[name]-metric[name]
                        row['deterioration']=metric['E']/ref['E']-1 if ref['E']>1e-12 else ''
                        row.update(changes(x0,x,y0,y,p0,p,j,i))
                        if phase=='rebuilt':
                            row['same_variant_fixed_E']=ms[j]['E'] if ms[j]['valid'] else ''
                            row['rebuild_vs_fixed_pp']=100*(metric['E']-ms[j]['E']) if ms[j]['valid'] else ''
                        if c=='support':
                            d=int(r['added_dof0']);u0=np.searchsorted(x0['free'],d);rc=np.searchsorted(x['fixed'],d)
                            assert x0['free'][u0]==x['fixed'][rc]==d
                            row.update(support_node=r['node_id'],prior_FE_uz=y0['u'][j,u0],prior_pred_uz=p0['u'][j,u0],
                                support_Fz=x['F'][i,d],support_FE_Rz=y['R'][i,rc],support_pred_Rz=p['R'][i,rc])
                    else:failed.append(dict(tag=t,condition=c,phase=phase,key=k,seed=seed,reason=metric.get('reason','baseline')))
                    pairs.append(row)
            pack(HERE/'predictions'/(t+'_'+c+'.npz'),**archive)
        print('scored',t,flush=True)
    assert len(index(originals,'tag','seed','key'))==54
    assert len(index(pairs,'tag','condition','phase','seed','key'))==3*len(read(HERE/'balance.csv'))
    table(HERE/'original_scores.csv',originals)
    table(HERE/'section_visibility.csv',verify)
    table(R/'condition_pairs.csv',pairs)
    dump(HERE/'coverage.json',dict(planned_fixed=162,applied=len(pairs),common=sum(a['common'] for a in pairs),
        original=len(originals),added_failures=sum(a['new_failure'] for a in pairs),failures=failed,training_steps=0))
    if failed:raise ValueError('check missing coverage before interpreting outcomes')
    print('variant keys',len(pairs),'all paired')
if __name__=='__main__':main()
