"""After freezing: does satisfying the field-level targets preserve individual control cases?
No fitting, tuning or sample creation. Use --publish to write derived evidence.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from core import *
from measures import numeric
def run():
    parents=sorted(devbook(),key=lambda r:r['tag'])
    arms=('FE','B11','GNN','V4','V64','Learned')
    stats=[]; checks=[]; mech=[]; extremes=[]
    trade=read(EVAL/'priority.csv')
    priority={(r['tag'],r['arm'],int(r['seed'])):r for r in trade}
    frozen={}
    for d in BASE,NET,BAS:
        for r in read(d/'envelope.csv'):
            if r['arm'] in arms:frozen[r['tag'],r['arm'],int(r['seed']),r['sign']]=r
    for parent in parents:
        t=parent['tag']; x,ids,keys,ref=devget(parent);y=[v[:30] for v in ref]
        mid=ids['member_ids'].astype(int)
        assert keys[:30]==[f'C{i:02}' for i in range(1,31)]
        for a in arms:
            for s in SEEDS if a in ('B11','GNN','Learned') else (0,):
                if a=='FE':z=y
                else:
                    path=DEV/'predictions'/t/f'B11_{s}_20000.npz' if a=='B11' else (NET if a=='GNN' else BAS)/'responses'/t/f'{a}_{s}.npz'
                    z=[v[:30] for v in vals(load(path))]
                field=numeric(y,z);J=field['joint'];assert len(J)==30
                stage=dict(**meta(t),arm=a,seed=s,n=30,joint=int(J.sum()),complete=int(J.all()),E=field['E'].mean())
                for sign,k in [('C',-1),('T',1)]:
                    q=frozen[t,a,s,sign]
                    truth=k*y[1];pred=k*z[1]
                    # Work in newtons until the final unit conversion.
                    fe=truth.max(axis=0);valid=fe>0;pick=pred.argmax(axis=0)
                    at=np.take_along_axis(truth,pick[None,:],axis=0)[0];hat=pred.max(axis=0)
                    misses=valid&((hat<=0)|(at<fe-np.maximum(1e-6,np.abs(fe)*1e-8)))
                    loss=(fe-at)*.001;idx=np.flatnonzero(valid);j=idx[loss[valid].argmax()]
                    count=int(valid.sum());nmiss=int(misses.sum())
                    assert count==int(q['count']) and count-nmiss==int(q['hits'])
                    assert mid[j]==int(q['worst_id']) and abs(loss[j]-float(q['max_L']))<1e-9
                    assert keys[int(pick[j])]==q['worst_pred_key']
                    s0=sign+'_'
                    stage.update({s0+k:v for k,v in {
                       'count':count,'misses':nmiss,'max_L_kN':loss[j],'max_Lpos_kN':np.max((fe[valid]-np.maximum(0,at[valid]))*.001),
                       'id':mid[j],'fe_case':keys[truth[:,j].argmax()],'pick_case':keys[pick[j]],'fe_kN':fe[j]/1000.,
                       'at_kN':at[j]/1000.,'hat_kN':hat[j]/1000.,'gap_kN':(hat[j]-fe[j])/1000.}.items()})
                stage['all_members_matched']=int(stage['C_misses']==stage['T_misses']==0)
                if a!='FE':
                    p=priority[t,a,s]
                    for k in ('fraction','critical_recall','C_max_captured','T_max_captured'):stage[k]=float(p[k])
                stats.append(stage)
    assert len(stats)==360
    for a in arms:
        group=[x for x in stats if x['arm']==a]
        q=[x for x in group if x['complete']]
        row=dict(arm=a,models=len(group),parents=len(parents),joint_cases=sum(x['joint'] for x in group),
                 total_cases=30*len(group),all30=len(q),all30_distinct_parents=len({x['tag'] for x in q}),
                 all30_both_signs_perfect=sum(x['all_members_matched'] for x in q))
        for s in ['C','T']:
            col=lambda k:s+'_'+k
            # These are pooled rod counts, specifically for the fully qualifying structure-seed runs.
            row[col('all30_with_miss')]=sum(x[col('misses')]>0 for x in q)
            row[col('all30_misses')]=sum(x[col('misses')] for x in q)
            row[col('all30_total')]=sum(x[col('count')] for x in q)
            if q:
                worst=max(q,key=lambda x:x[col('max_L_kN')])
                for k in ('tag','seed','id','fe_case','pick_case','fe_kN','at_kN','hat_kN','max_L_kN','gap_kN'):
                    row[col('all30_'+k)]=worst[k if k in ('tag','seed') else col(k)]
        checks.append(row)
    # Paired resampling at the parent level. Maxima keep the worst of all seeds for each parent.
    for scope in ['ID','large','all']:
        ts=[t['tag'] for t in parents if scope=='all' or meta(t['tag'])['cohort']==scope]
        bs=bootstrap(ts);byarm={}
        for a in arms[1:]:
            for k in ['T_max_L_kN','C_max_L_kN','T_max_Lpos_kN','C_max_Lpos_kN','fraction','critical_recall','C_max_captured','T_max_captured','complete','joint']:
                fn=np.max if k.endswith('_kN') else np.mean
                byarm[a,k]=np.array([fn([r[k] for r in stats if r['tag']==t and r['arm']==a]) for t in ts],float)
        for ref,can in [('B11','GNN'),('B11','Learned'),('B11','V4'),('B11','V64'),('V64','Learned'),('V4','Learned'),('GNN','Learned')]:
            for a,k in byarm:
                if a!=ref:continue
                maxop=k.endswith('_kN');fn=np.max if maxop else np.mean
                A=byarm[ref,k];B=byarm[can,k];scale=30 if k=='joint' else 1
                dif=(fn(A[bs],axis=1)-fn(B[bs],axis=1))/scale
                lo,hi=np.quantile(dif,[.025,.975])
                extremes.append(dict(scope=scope,n=len(ts),reference=ref,candidate=can,variable=k,
                   reducer='max' if maxop else 'mean',ref=fn(A)/scale,can=fn(B)/scale,diff=(fn(A)-fn(B))/scale,lo=lo,hi=hi))
    # The new MAPDL spot check involves 3 of 30 combinations, with no claim that MAPDL reselected the other 27.
    tag='dev_F1_S5_02'
    job=[r for r in read(SOFT/'ansys_total.csv') if r['job']=='c3']
    assert len(job)==3 and [r['key'] for r in job]==['C02','C03','C24']
    for a,member,s in [('GNN',854,47),('V64',2586,0)]:
        v,=[r for r in stats if r['tag']==tag and r['arm']==a and r['seed']==s]
        assert int(v['C_id'])==member
        if a=='V64':assert v['complete']
        bycase={}
        for n,jr in enumerate(job,1):
            assert jr['tag']==tag
            f=np.loadtxt(SOFT/'mapdl/c3'/f'bar{n:02}.txt')
            z,=f[f[:,0]==member,1:]
            bycase[jr['key']]=-z/1e3
        best,pick=v['C_fe_case'],v['C_pick_case']
        t,p=bycase[best],bycase[pick]
        assert max(abs(t-v['C_fe_kN']))<1e-4 and max(abs(p-v['C_at_kN']))<1e-4
        mech.append(dict(job='c3',tag=tag,arm=a,seed=s,member=member,best_FE=best,predicted=pick,
            FE_best_kN=v['C_fe_kN'],FE_at_kN=v['C_at_kN'],FE_loss_kN=v['C_max_L_kN'],
            recovered_best_kN=t[0],recovered_at_kN=p[0],recovered_loss_kN=t[0]-p[0],
            native_best_kN=t[1],native_at_kN=p[1],native_loss_kN=t[1]-p[1],
            prediction_kN=v['C_hat_kN'],prediction_minus_true_best_kN=v['C_gap_kN']))
    return {'qualifying_runs':stats,'qualifying_summary':checks,'tail_paired':extremes,'mapdl_controls':mech}
def check(publish=False):
    for name,rows in run().items():
        path=(SOFT if name=='mapdl_controls' else EVAL)/(name+'.csv')
        if publish:table(path,rows)
        else:
            saved=read(path);assert len(rows)==len(saved)
            for a,b in zip(rows,saved):
                for k,v in a.items():
                    if str(v)!=b[k]:assert np.isclose(float(v),float(b[k]),atol=1e-10,rtol=1e-9),(name,k,v,b[k])
        print(name,len(rows))
if __name__=='__main__':check('--publish' in sys.argv)
