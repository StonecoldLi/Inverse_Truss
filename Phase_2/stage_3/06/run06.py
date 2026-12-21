"""Ordered read-only inference. Each group must pass before the next one opens."""
from operators06 import *
from time import perf_counter
from collections import defaultdict
stages=('inner','dev_template','train_template')
def requested(stage,r):
    return r['group'].endswith('_inner') if stage=='inner' else r['group']==stage

def execute(r,W,inputs,old_scores,old_parents,phys):
    group=r['group'];t=r['tag']
    keys=inner if group.endswith('_inner') else templates
    stem=Path('fields')/group/t
    meta={k:r[k] for k in ('group','tag','parent','family','scale')}
    x,ids,Y=get_batch(t,keys);F=x['F']; c=x['fixed']
    assert len(keys)==int(r['count'])
    for key,f in zip(keys,F):
        a=inputs[t,key]
        assert a['parent']==r['parent'] and a['state']=='H' and a['sha256']==b.digest(f),(t,key)
    G=b.graph(x);ops=mechanics(x);L=b.features(x,F)
    assert all(l.shape==(len(keys),v.shape[1],16) for l,v in zip(L,Y))
    fitrows=[];systems=[];records=[];envsum=[]
    for i,key in enumerate(keys):
        info,system=projection(G,L,F[i,c],Y,i,ops)
        fitrows.append(dict(**meta,key=key,valid=1,**info))
        systems.append(system)
    scores={}
    if t in b.dv:
        scores=keyed((a for a in read(A/'scores'/(t+'.csv')) if a['arm']=='B11' and a['mode']=='fixed' and a['key'] in keys),'seed','key')
        assert len(scores)==3*len(keys)
    for seed,w in W.items():
        P,coef,gate_checks=direct(x,G,F,w,L)
        H,stats=recover(x,F,Y,P,ops)
        checks=dict(**stats,**gate_checks)
        for method,output in [('direct',P),('recovered',H)]:
            label=dict(**meta,seed=seed,method=method)
            peaks,env,critical=collect(x,ids,keys,Y,output,label)
            assert all(a['valid'] for a in peaks)
            table(stem/f'{seed}_{method}_critical.csv.gz',critical)
            projection_diff=max(abs(a['signed_error_N']-a['projected_error_N']) for a in critical)
            if method=='recovered':
                assert projection_diff<1e-5,(t,projection_diff)
                checks['axial_cross_abs_N']=np.array([max(abs(a['signed_error_N']-a['projected_error_N']) for a in critical if a['key']==key) for key in keys])
            if env:
                table(stem/f'{seed}_{method}_env.csv.gz',env)
                for sign in ('tension','compression'):
                    rows=[a for a in env if a['sign']==sign and a['eligible']]
                    assert rows and all(a['valid'] for a in rows)
                    envsum.append(dict(**label,sign=sign,bars=len(env)//2,eligible=len(rows),
                        MAE_N=np.mean([a['abs_error_N'] for a in rows]),control_hits=sum(a['control_hit'] for a in rows),
                        control_rate=np.mean([a['control_hit'] for a in rows]),tied=sum(a['ties']>1 for a in rows)))
            for k in peaks[0]:
                if k not in label and k not in ('key','valid'):
                    checks[method+'_'+k]=np.array([a[k] for a in peaks])
        prev=None
        if keys==templates:
            prev=old_parents[t,str(seed)]
            assert prev['step']=='20000' and prev['valid']=='30' and r['parent']==prev['parent']
            parent_diff=max(abs(float(prev[q])-stats['direct_'+q].mean()) for q in 'uNRE')
            assert parent_diff<1e-10,(t,seed,parent_diff)
        for i,key in enumerate(keys):
            rec=dict(**meta,key=key,seed=seed,step=20000,valid_direct=1,valid_recovered=1,common=1,new_fail=0,
                     **{k:v[i] for k,v in checks.items()})
            compare_space(P,H,coef,i,F[i,c],systems[i],fitrows[i],rec)
            rec.update(dev_score_diff='',growth_parent_diff=parent_diff if prev is not None else '',physics_diff='')
            if scores:
                old=scores[str(seed),key];other=old_scores[t,str(seed),key]
                assert old['step']==other['step']=='20000' and old['valid']==other['valid']=='1'
                rec['dev_score_diff']=max(abs(float(z[q])-rec['direct_'+q]) for z in (old,other) for q in ('E','u','N','R','equil','constitutive','reaction'))
                assert rec['dev_score_diff']<1e-10,(t,key,seed,rec['dev_score_diff'])
                for q in Q:
                    assert int(old[q+'_hit2'])==rec['direct_'+q+'_hit2']
                ck=phys.get((t,str(seed),key))
                if ck:
                    rec['physics_diff']=abs(float(ck['balance'])-rec['direct_equil'])
                    assert rec['physics_diff']<1e-10
            records.append(rec)
    for i,a in enumerate(fitrows):
        cases=[v for v in records if v['key']==a['key']]
        assert len(cases)==3
        for q in (*Q,'J'):
            a[q+'_actual_sq_mean']=np.mean([z[q+'_actual_sq'] for z in cases])
            a[q+'_gap12']=a[q+'_actual_sq_mean']-a[q+'_sq12']
            a[q+'_min_gap_all']=min(z[q+'_gap'+str(p)] for z in cases for p in (10,12,14))
        a['direct_actual_MS']=np.mean([z['direct_MS'] for z in cases])
        a['direct_actual_E']=np.mean([z['direct_E'] for z in cases])
        a['recovered_actual_E']=np.mean([z['recovered_E'] for z in cases])
        a['max_reconstruct_check']=max(z['space_max'] for z in cases)
        a['max_FE_check']=max(z[k] for z in cases for k in ('FE_N','FE_R','FE_free','FE_endpoint_free','FE_endpoint_N','FE_endpoint_R'))
    return fitrows,records,envsum

def run(stage):
    assert stage in stages
    plan=js('plan.json')
    assert sha(ROOT/'train_sample.csv')==plan['sample_sha'] and sha(ROOT/'roster.csv')==plan['roster_sha']
    assert all(sha(ROOT/k)==v for k,v in plan['input_sha'].items())
    assert len(read('pilot.csv'))==6
    for prior in stages[:stages.index(stage)]:
        path=ROOT/'batches'/prior
        gate=js(path/'checked.json')
        assert gate['passed'] and all(sha(path/name)==v for name,v in gate['files'].items())
    roster=[r for r in read('roster.csv') if requested(stage,r)]
    W,proof=heads();table('baseline.csv',proof)
    inputs=keyed(read(ST/'02/loads.csv'),'tag','key')
    old=keyed(read(D/'s_replay.csv'),'tag','seed','key') if stage!='train_template' else {}
    parents=keyed(read(D/'growth/parents.csv'),'tag','seed') if stage!='inner' else {}
    phys=keyed((a for a in read(A/'physics_audit.csv') if a['arm']=='B11' and a['mode']=='fixed'),'tag','seed','key')
    total=[];checks=[];env=[]
    for r in roster:
        a,v,e=execute(r,W,inputs,old,parents,phys)
        total.extend(a);checks.extend(v);env.extend(e)
        print(stage,r['tag'],len(total),'over2',*[sum(t[q+'_over2'] for t in a) for q in (*Q,'J')],flush=True)
    n={'inner':120,'dev_template':540,'train_template':270}[stage]
    assert len(keyed(total,'tag','key'))==n and len(keyed(checks,'tag','key','seed'))==3*n
    assert len(env)==(0 if stage=='inner' else 12*len(roster))
    path=Path('batches')/stage
    files={'representation.csv':total,'recovery_checks.csv':checks}
    if env:files['envelopes.csv']=env
    for name,rows in files.items():table(path/name,rows)
    dump(path/'checked.json',dict(passed=True,count=n,pairs=3*n,files={k:sha(ROOT/path/k) for k in files},
            max_space=max(a['space_max'] for a in checks),max_FE=max(a['max_FE_check'] for a in total),
            min_gap_all=min(a[q+'_min_gap_all'] for a in total for q in (*Q,'J'))))
    print('Verified',stage,n,3*n)
if __name__=='__main__':run(sys.argv[1])
