"""Development-only evaluation after the four runs. No fitting or reselection."""
from model03 import *
modes=['fixed','best','template_best']
def snapshots(fixed=False):
    out=[]
    for a,s in product(A,seeds):
        stem=f'runs/{a}_{s}'
        r=read(stem+'.json')
        assert sha(stem+'.npz')==r['weights_sha']
        with np.load(R/(stem+'.npz')) as data:
            W=[data['w'+str(i)] for i in range(5 if a[1]=='0' else 9)]
        for m in (['fixed'] if fixed else modes):
            j=r[m]//100-1
            out.append((dict(arm=a,seed=s,mode=m,step=r[m]),[w[j].copy() for w in W]))
    return out

def channels(Y,P):
    e=[]
    cols={}
    for q,y,p,floor in zip(Q,Y,P,o.FLOOR):
        d=norm(y,axis=1);diff=norm(p-y,axis=1)
        v=diff/np.maximum(d,floor)
        cen=norm(y-y.mean(1)[:,None],axis=1)
        valid=(cen>0)&(np.ptp(y,axis=1)>0)
        r2=np.full(len(y),np.nan)
        r2[valid]=1-(diff[valid]/cen[valid])**2
        near=d<=floor;hit=(~near)&(v<=.02);ok=r2>=.99
        cols.update({q:v,q+'_norm':d,q+'_abs':diff,q+'_RMSE':diff/np.sqrt(y.shape[1]),q+'_R2':r2,
                     q+'_near':near.astype(int),q+'_hit2':hit.astype(int),q+'_hit99':ok.astype(int),q+'_joint':(hit&ok).astype(int)})
        e.append(v)
    cols['E']=np.mean(e,0)
    return cols
def fields(x,ids,F,Y,P,critical):
    k=x['E_Pa']*x['area_m2']/x['length_m']
    (_,N,T),res=o.recover(x,k,F,P[0])
    a=dict(equil=norm(res,axis=1)/np.maximum(norm(F[:,x['free']],axis=1),1e-12),
           constitutive=norm(P[1]-N,axis=1)/np.maximum(norm(N,axis=1),1e-6),
           reaction=norm(P[2]-T,axis=1)/np.maximum(norm(T,axis=1),1.))
    idx=np.arange(len(F))
    for prefix,p in [('FE_',Y),('pred_',P)]:
        U=np.zeros_like(F);U[:,x['free']]=p[0]
        z=U[:,2::3];n=p[1]
        for key,values,ind,idname in [('z',z,np.argmax(abs(z),1),'node_ids'),('tension',n,n.argmax(1),'member_ids'),
                                      ('compression',n,n.argmin(1),'member_ids')]:
            a[prefix+key]=values[idx,ind]
            a[prefix+key+'_id']=ids[idname][ind]
    signed=np.take_along_axis(P[1]-Y[1],critical,axis=1)
    a.update(critical_mean_signed=signed.mean(1),critical_MAE=abs(signed).mean(1),critical_max_abs=abs(signed).max(1))
    return a,signed
def envelope(t,info,Y,P,archive):
    for sign,key in [(1,'tension'),(-1,'compression')]:
        y=sign*Y[:30];p=sign*P[:30]
        truth=y.max(0);best=p.max(0);active=truth>0
        ties=y>=truth-np.maximum(1e-6,1e-8*abs(truth))
        ctrl=p.argmax(0)
        hit=ties[ctrl,np.arange(len(ctrl))]&(best>0)&active
        suf=key+'_'+info['mode']+'_'+info['arm']+'_'+str(info['seed'])
        archive[suf]=np.column_stack((sign*truth,sign*best,y.argmax(0)+1,ctrl+1,active,hit,ties.sum(0)))
        yield dict(**meta(t),**info,sign=key,eligible=active.sum(),control_hits=hit.sum(),ties=(active&(ties.sum(0)>1)).sum(),
                   MAE=abs(best[active]-truth[active]).mean() if active.any() else '',bars=len(active))

def valid_scores(x,ids,F,Y,P,crit,valid):
    if not valid.any():
        return {},np.full(crit.shape,np.nan)
    mask=slice(None) if valid.all() else valid
    targets=[v[mask] for v in Y]
    output=[v[mask] for v in P]
    a=channels(targets,output)
    for j,q in enumerate(Q):
        r=metric(q,targets[j][0],output[j][0])
        assert abs(a[q][0]-r['e'])<1e-11 and a[q+'_joint'][0]==r['joint']
    extra,signed=fields(x,ids,F[mask],targets,output,crit[mask]);a.update(extra)
    if valid.all():return a,signed
    aligned=np.full(crit.shape,np.nan)
    aligned[valid]=signed
    for k,v in a.items():
        z=np.empty(len(valid),dtype=object)
        z[:]=None
        z[valid]=list(v)
        a[k]=z
    return a,aligned

def case_rows(t,info,spec,a,valid):
    for j,k in enumerate(evalkeys):
        row=dict(**meta(t),**info,key=k,group=spec[k]['group'],kind=spec[k]['kind'],side=spec[k]['side'],valid=int(valid[j]))
        if not valid[j]:
            row['reason']='nonfinite'
            for q in Q:
                for suffix in ['_hit2','_hit99','_joint']:row[q+suffix]=0
        else:
            for q,v in a.items():
                row[q]='' if q.endswith('_R2') and not np.isfinite(v[j]) else v[j]
        yield row

def score():
    assert len(rows('runs.csv'))==12
    W=snapshots()
    spec={r['key']:r for r in rows(S/'02/load_plan.csv') if r['part']=='dev'}
    bound={(r['tag'],r['key']):float(r['b12']) for r in rows('far_bounds.csv') if r['actual']=='1'}
    combo=[];limits=[];envelopes=[];fail=[];diagnostic_fail=[]
    for t in dv:
        x=dev.inputs(t);ids=dev.ids(t);y=dev.targets(t)
        assert list(dev.keys(t))==evalkeys
        F=x['F'];Y=[y[q] for q in Q]
        sh,n,_=legacy_half(t);allF=np.vstack([F,sh]);G=graph(x)
        L=features(x,allF)
        crit=np.argsort(-abs(Y[1]),axis=1,kind='stable')[:,:int(np.ceil(.05*Y[1].shape[1]))]
        archive=dict(keys=evalkeys,member_ids=ids['member_ids'],critical_row0=crit)
        scores=[]
        for info,w in W:
            output=prediction(x,G,allF,w,features0=L)
            P=[p[:-1] for p in output]
            valid=np.logical_and.reduce([np.isfinite(p).all(1) for p in P])
            for j in np.flatnonzero(~valid):
                fail.append(dict(**meta(t),**info,key=evalkeys[j],reason='nonfinite'))
            # Retain one row per planned key. Only valid rows reach metric or field computations.
            a,signed=valid_scores(x,ids,F,Y,P,crit,valid)
            archive['critical_'+info['mode']+'_'+info['arm']+'_'+str(info['seed'])]=signed
            if valid[:30].all():
                envelopes.extend(envelope(t,info,Y[1],P[1],archive))
            scores.extend(case_rows(t,info,spec,a,valid))
            for key in ['S_half','S350','S650','L_patch_1','L_patch_2']:
                if key!='S_half' and not valid[evalkeys.index(key)]:continue
                if key=='S_half' and not np.isfinite(output[1][-1]).all():
                    diagnostic_fail.append(dict(**meta(t),**info,key=key,reason='nonfinite_N'))
                    continue
                val=norm(output[1][-1]-n)/norm(n) if key=='S_half' else a['N'][evalkeys.index(key)]
                lb=bound[t,key]
                limits.append(dict(**meta(t),**info,key=key,bound=lb,actual=val,margin=val-lb))
                assert val>=lb-1e-9,(t,key,info,lb,val)
            # C' compares sum-to-direct separately from both errors against FE.
            for j in range(4):
                i=30+j
                if not valid[[0,i,50+j]].all():continue
                v=[p[0]+.52*p[50+j] for p in P]
                row=dict(**meta(t),**info,key=evalkeys[i],direct_FE=a['E'][i])
                for name,ref in [('self',P),('sum_FE',Y)]:
                    tmp=[norm(z-b[i])/max(norm(b[i]),d) for z,b,d in zip(v,ref,o.FLOOR)]
                    row.update({name+'_'+q:e for q,e in zip(Q,tmp)});row[name+'_E']=np.mean(tmp)
                combo.append(row)
        table('scores/'+t+'.csv',scores)
        pack('fields/'+t+'.npz',**archive)
        print(t,len(scores),flush=True)
    if diagnostic_fail:table('bound_failures.csv',diagnostic_fail)
    if fail:table('failures.csv',fail)
    for name,items in [('envelopes.csv',envelopes),('bound_check.csv',limits),('coefficient.csv',combo)]:
        if items:table(name,items)
    dump('coverage.json',dict(plots=len(dv),eval=len(dv)*50*len(W),aux=len(dv)*4*len(W),failures=fail,checkpoints=modes))
    if fail:
        from effects03 import gather
        gather()  # emit coverage and common-key statistics before stopping
    if diagnostic_fail:
        raise ValueError('incomplete S_half diagnostic, see bound_failures.csv')
if __name__=='__main__':score()

