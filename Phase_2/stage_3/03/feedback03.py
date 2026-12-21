"""Retrospective 03 review. No optimizer, FE solve, test data or model changes."""
from unittest.mock import patch
from model03 import *
from probe03 import pilot_indices
from engine03 import assemble,loss
from score03 import valid_scores,case_rows
import pairs03,effects03,score03

def evidence():
    jobs=rows('runs.csv')
    assert len(jobs)==12 and len({(r['arm'],r['seed']) for r in jobs})==12
    groups=[('all',jobs),('fit',[r for r in jobs if r['source']=='fit']),
            ('replay',[r for r in jobs if r['arm']=='B00'])]
    groups += [('seed_'+str(s),[r for r in jobs if int(r['seed'])==s]) for s in seeds]
    out=[]
    for group,records in groups:
        out.append(dict(group=group,jobs=len(records),sum_job_wall_s=sum(float(r['wall_s']) for r in records),
                        parallel_pool_wall_s='',pool_status='not_recorded',
                        serial_estimate_s=read('budget.json')['projected_serial_s'] if group=='all' else ''))
    assert len({r['peak_host_MiB'] for r in rows('cost_probe.csv')[4:]})==1
    assert len(rows('resource_review.csv'))==24
    table('timing_ledger.csv',out)

    rank={r['seat_id']:r for r in rows(S/'00/split_plan.csv') if r['kind']=='parent' and r['role']=='train'}
    tags=tr[:25]
    reserved=next(t for t in tags if rank[t]['old_C']=='0' and rank[t]['family']=='F1' and rank[t]['scale']=='S1')
    real={r['tag'] for r in rows('single_fit.csv')}
    assert real=={tags[0]} and reserved=='train_F1_S1_06'
    assert reserved in (S/'00/budget.md').read_text(encoding='utf-8-sig')
    assert set(tags)==set(read(OLD.parent/'02/learning/train/n25.json'))
    z=assemble(tags)
    out=[]
    for t in (reserved,tags[0]):
        f,test=pilot_indices(tags,t)
        idx=tags.index(t);b=keys.index('C06')
        assert (f==idx*50+b).all() and (test//50==idx).all()
        x=train.inputs(t);F=x['F'];Y=train.targets(t);G=graph(x)
        assert digest(F[b])==rows('healthy_slots.csv')[int(f[0])]['force_sha']
        # No optimization: check absolute cache offsets against the standalone graph.
        for local in [False,True]:
            w=init(11,G,local)
            p=prediction(x,G,F[test%50],w,explicit=True)
            direct=np.column_stack([norm(v-Y[q][test%50],axis=1)/np.maximum(norm(Y[q][test%50],axis=1),d)
                                    for q,v,d in zip(Q,p,o.FLOOR)])
            assert abs(loss(w,z,test,False)-direct).max()<1e-10
        if t in real:
            for j,q in enumerate(Q):
                target=Y[q][b]+(F[b,x['fixed']] if j==2 else 0)
                # Independent pivoted solve, checked against the original C06 projection.
                from scipy.linalg import lstsq
                basis=G['UNT'[j]]
                beta,_,r,_=lstsq(basis,target,cond=1e-12,lapack_driver='gelsy')
                v=norm(target-basis@beta)/norm(Y[q][b])
                ref=next(row for row in rows('pilot_projection.csv') if row['q']==q)
                assert r==int(ref['rank12']) and abs(v-float(ref['e12']))<1e-12
        out.append(dict(tag=t,rank=rank[t]['rank'],bars=rank[t]['bars'],old_C=rank[t]['old_C'],reserved=int(t==reserved),
                        actual_fit=int(t in real),key='C06',state='H',slot=b,cache_row=int(f[0]),cache_check='pass'))
    table('sample_trace.csv',out)

def test_cases():
    checks=[]
    def record(name,condition):
        assert condition,name
        checks.append(dict(test=name,result='pass'))
    # Inject nonfinite sample rows into a temporary prediction batch, never into score files.
    tag=sel[0];x=dev.inputs(tag);y=dev.targets(tag);ids=dev.ids(tag)
    F=x['F'];Y=[y[q] for q in Q]
    P=[v.copy() for v in Y];P[0][34,0]=np.nan;P[1][44,0]=np.inf
    valid=np.logical_and.reduce([np.isfinite(p).all(1) for p in P])
    critical=np.argmax(abs(Y[1]),axis=1)[:,None]
    a,signed=valid_scores(x,ids,F,Y,P,critical,valid)
    spec={r['key']:r for r in rows(S/'02/load_plan.csv') if r['part']=='dev'}
    data=list(case_rows(tag,dict(arm='B11',seed=11,step=20000,mode='fixed'),spec,a,valid))
    record('nonfinite_preserve_plan',len(data)==54 and sum(r['valid'] for r in data)==52 and
           all(data[j]['N_hit2']==0 and 'E' not in data[j] and np.isnan(signed[j]).all() for j in [34,44])
           and all(r['E']==0 for r in data if r['valid']))
    a,signed=valid_scores(x,ids,F,Y,P,critical,np.zeros(len(F),bool))
    record('empty_valid_batch',not a and np.isnan(signed).all())
    # An invalid auxiliary S_half must not abort the main score plan mid-batch.
    recorded={}
    def intercept(path,value):recorded[path]=value
    dummy=[np.full((len(F)+1,v.shape[1]),np.nan) for v in Y]
    info=dict(arm='B11',seed=11,step=20000,mode='fixed')
    with patch.multiple(score03,dv=[tag],snapshots=lambda:[(info,[])],
            prediction=lambda *args,**kwargs:dummy,table=intercept,dump=intercept,pack=lambda *a,**k:None), \
            patch.object(effects03,'gather',return_value=None) as audit:
        try:score03.score()
        except ValueError as e:assert 'S_half diagnostic' in str(e)
        else:raise AssertionError('missing diagnostic was ignored')
    record('diagnostic_separate',len(recorded['bound_failures.csv'])==1 and
           recorded['bound_failures.csv'][0]['key']=='S_half' and len(recorded['failures.csv'])==54 and
           len(recorded['scores/'+tag+'.csv'])==54 and 'envelopes.csv' not in recorded and audit.called)
    # Two arms each fail once, on different keys. Add an absent row on another graph.
    def injected(t):
        for r in rows('scores/'+t+'.csv'):
            if r['mode']=='fixed' and r['seed']=='11':
                if t==tag and (r['arm'],r['key']) in [('B00','S350'),('B11','S650')]:
                    r.update(valid='0',reason='injected')
                if t==sel[1] and r['arm']=='B01' and r['key']=='C06':continue
            yield r
    captured={}
    def collect(path,values):captured[Path(path).name]=values
    with patch.object(pairs03,'table',collect),patch.object(pairs03,'dump',collect):
        try:effects03.gather(injected)
        except ValueError as exc:record('pause_on_incomplete',str(exc).startswith('incomplete comparison'))
        else:raise AssertionError('failed keys were not blocked')
    d=captured['pair_status.json'];f=captured['failures.csv']
    record('missing_distinct_from_declared',len(f)==3 and d['missing']==1 and d['explicit_failures']==2 and d['fixed_evaluation_intersection']==4497)
    sub=[r for r in captured['paired_coverage.csv'] if r['scope']=='ID' and r['seed']==11 and r['mode']=='fixed' and r['group']=='inner']
    record('same_count_different_keys',[r['valid'] for r in sub]==[71,72,72,71] and [r['new_vs_B00'] for r in sub]==[0,0,0,1])
    truth=[float(r['E']) for t in sel for r in rows('scores/'+t+'.csv') if r['mode']=='fixed' and r['arm']=='B11'
           and r['seed']=='11' and r['key'] in inner and not(t==tag and r['key'] in ('S350','S650'))]
    record('common_only',all(r['common']==70 for r in sub) and len(truth)==70 and abs(sub[-1]['observed_common_E']-np.mean(truth))<1e-12)
    records=[dict(arm=a,D=1,primary=.2,axial_P95=.3,new_fail=0) for a in ('B10','B11')]
    times={'B10':2,'B11':1}
    record('same_device_time',pairs03.winners(records,times)==['B11'])
    jobs=rows('runs.csv')
    comparable=pairs03.comparable_times(jobs,read('budget.json')['device'])
    record('exclude_replay',set(comparable)=={'B01','B10','B11'})
    for v in jobs:
        if v['arm']=='B11' and v['seed']=='47':v['device']='other'
    record('mixed_device_tied',pairs03.winners(records,pairs03.comparable_times(jobs,'CPU FP64'))==['B10','B11'])
    record('missing_time_tied',pairs03.winners(records,{'B10':.5})==['B10','B11'])
    record('equal_time_tied',pairs03.winners(records,{'B10':1,'B11':1})==['B10','B11'])
    records[1]['new_fail']=1
    record('new_failure_veto',pairs03.winners(records,times)==['B10'])
    records[1]['new_fail']=0
    records[0]['axial_P95']=.2
    record('axial_P95_before_time',pairs03.winners(records,times)==['B10'])
    records[1]['primary']=.1
    record('primary_before_axial',pairs03.winners(records,times)==['B11'])
    table('review_tests.csv',checks)
    print('checks passed',len(checks))

def corroborate():
    # Independent re-aggregation directly from keyed scores, without importing the summary logic.
    matrices=[];evidence=[]
    for t in sel:
        values=defaultdict(dict)
        for v in rows('scores/'+t+'.csv'):
            if v['mode']!='fixed' or v['key'] not in inner:continue
            assert v['valid']=='1' and int(v['step'])==20000
            key=v['arm'],int(v['seed'])
            assert v['key'] not in values[key]
            values[key][v['key']]=sum(float(v[q]) for q in Q)/3
        assert len(values)==12 and all(set(x)==set(inner) for x in values.values())
        matrices.append([[np.mean(list(values[a,s].values())) for s in seeds] for a in A])
    values=np.mean(matrices,axis=0)
    for j,r in enumerate(rows('D.csv')):
        assert r['arm']==A[j] and abs(float(r['primary'])-values[j].mean())<1e-12
        assert abs(np.median(1-values[j]/values[0])-float(r['median_gain']))<1e-12
    a,b,c,d=values.mean(axis=1)
    contrasts={'load':(a+c-b-d)/2,'architecture':(a+b-c-d)/2,'interaction':b+c-a-d,'B00-B11':a-d}
    for r in rows('paired_effects.csv'):
        if (r['scope'],r['group'],r['seed'],r['q'])==('ID','inner','mean','E') and r['contrast'] in contrasts:
            assert abs(float(r['delta'])-contrasts[r['contrast']])<1e-12
            evidence.append(dict(contrast=r['contrast'],logged=r['delta'],recomputed=contrasts[r['contrast']]))
    assert len(evidence)==4
    far=[r for r in rows('far_bounds.csv') if int(r['actual'])]
    id_snow=[r for r in far if r['tag'] in sel and r['key'] in inner[:2]]
    assert len(id_snow)==36 and sum(int(r['above2']) for r in id_snow)==10 and sum(int(r['empty']) for r in id_snow)==14
    assert sum(int(r['trigger']) for r in far)==93 and len({r['tag'] for r in far if int(r['trigger'])})==28
    table('effect_review.csv',evidence)

if __name__=='__main__':
    evidence()
    test_cases()
    corroborate()

