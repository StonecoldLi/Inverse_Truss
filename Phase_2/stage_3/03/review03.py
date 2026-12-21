"""Reconcile raw fields, batch joins, complete success intersections, D and bin accounting."""
from engine03 import *
from score03 import snapshots
def reconcile():
    plan=read('budget.json');assert plan['steps']==20000
    assert plan['model']==sha('model03.py') and plan['engine']==sha('engine03.py')
    assert sha('cost_probe.csv')==plan['cost_sha']
    roster=rows('healthy_slots.csv');assert len(roster)==6500
    grouped=defaultdict(list)
    for r in rows('batch_pairs.csv'):grouped[int(r['seed'])].append(r)
    checks=[]
    for seed in seeds:
        J=load(f'orders/{seed}.npz')
        assert np.array_equal(J['Hplus_index'],50*J['parent']+J['slot'])
        a,b=order(130,seed,20000,tr)
        assert np.array_equal(J['H_index'],a) and np.array_equal(J['Hplus_index'],b)
        pairs=Counter(zip(a.ravel().tolist(),b.ravel().tolist()))
        assert len(pairs)==len(grouped[seed])
        for r in grouped[seed]:
            u,v=int(r['H_index']),int(r['Hplus_index'])
            assert pairs.pop((u,v))==int(r['count'])
            assert roster[u]['key']==r['H'] and roster[v]['key']==r['Hplus']
            assert roster[u]['parent']==roster[v]['parent'] and roster[u]['stiffness_sha']==roster[v]['stiffness_sha']
            assert (u!=v)==(int(r['slot'])>=38)
        assert not pairs
        checks.append(dict(seed=seed,steps=len(a),common=(a==b).sum(),replaced=(a!=b).sum(),
            H_unique=len(np.unique(a)),Hplus_unique=len(np.unique(b)),parents=len(np.unique(b//50))))
    table('batch_totals.csv',checks)
    # Training templates vs corresponding ID templates. Never use these to choose a step.
    models=snapshots(True);gaps=[];deviations=[]
    for t in tr:
        Z=load('stats/'+t+'.npz')
        xx=train.inputs(t);Y=train.targets(t)
        F=xx['F']
        for j,f in enumerate(F):
            rec=roster[tr.index(t)*50+j]
            assert rec['tag']==t and rec['key']==keys[j] and rec['force_sha']==digest(f)
            assert rec['stiffness_sha']==digest(xx['E_Pa']*xx['area_m2']/xx['length_m'])
        if t in tr[:3]:
            G=graph(xx);L=features(xx,F)
        for info,W in models:
            err=loss(W,Z,np.arange(50),False)
            gaps.append(dict(**meta(t),**info,template=err[8:38].mean(),common=err[:38].mean(),
                             extra_seen=err[38:].mean() if info['arm'][2]=='1' else ''))
            if t in tr[:3]:
                pred=prediction(xx,G,F,W,features0=L)
                e=np.column_stack([norm(v-Y[q],axis=1)/np.maximum(norm(Y[q],axis=1),d) for q,d,v in zip(Q,o.FLOOR,pred)])
                assert np.max(abs(e-err))<1e-10
                deviations.append(dict(**meta(t),**info,maxdiff=np.max(abs(e-err))))
    table('train_fixed.csv',gaps);table('raw_checks.csv',deviations)
    # Re-read actual score rows and take the four-way intersection by identity.
    raw=defaultdict(dict);bad=[]
    for t in dv:
        data=rows('scores/'+t+'.csv')
        assert len(data)==1944
        for r in data:
            if r['mode']!='fixed':continue
            assert r['step']=='20000'
            key=t,r['key'],int(r['seed'])
            if int(r['valid'])!=1:bad.append((key,r['arm']));continue
            assert r['arm'] not in raw[key]
            raw[key][r['arm']]=float(r['E'])
    assert not bad and len(raw)==30*54*3 and all(set(v)==set(A) for v in raw.values())
    g=defaultdict(list)
    for (t,k,s),m in raw.items():
        if t in sel and k in inner:
            a,b,c,d=[m[k] for k in A]
            g[s].append([a,b,c,d,(a-b+c-d)/2,(a-c+b-d)/2,c+b-a-d])
    for s in seeds:assert len(g[s])==72
    avg=np.array([np.mean(g[s],axis=0) for s in seeds])
    out=rows('D.csv')
    assert np.allclose(avg[:,:4].mean(0),[float(r['primary']) for r in out],rtol=0,atol=1e-12)
    eff=[r for r in rows('paired_effects.csv') if r['scope']=='ID' and r['group']=='inner' and r['q']=='E' and r['seed']=='mean']
    for j,c in enumerate(['load','architecture','interaction']):
        val=next(float(r['delta']) for r in eff if r['contrast']==c)
        assert abs(val-avg[:,j+4].mean())<1e-12
    for j,a in enumerate(A):
        r=out[j];gain=1-avg[:,j]/avg[:,0]
        assert r['arm']==a and abs(np.median(gain)-float(r['median_gain']))<1e-12
        assert int(r['D'])==int(np.median(gain)>=.05 and sum(gain>0)>=2 and max(float(r[k+'_degradation']) for k in ['template','template_N','parent_P95'])<=.05)
    # Geometric sensitivity of point diagnostics, with explicit empty bins.
    bins=rows('distance_bins.csv');by=defaultdict(list);allbins=defaultdict(list)
    for r in bins:
        key=tuple(r[k] for k in ['tag','seed','arm','key','q'])
        by[key].append(r)
        allbins[r['tag'],r['seed'],r['arm'],r['q'],r['bin']].append(r)
    assert len(by)==216*3*3*3
    worst=0
    for vals in by.values():
        assert len(vals)==3 and len(set(r['bin'] for r in vals))==3
        v=sum(float(r['contribution']) for r in vals if int(r['valid']))
        worst=max(worst,abs(v-float(vals[0]['total'])))
    assert worst<1e-10
    summ=[]
    for (t,s,a,q,b),vals in allbins.items():
        assert len(vals)==24
        active=[r for r in vals if int(r['valid'])]
        summ.append(dict(**meta(t),seed=s,arm=a,q=q,bin=b,planned=24,nonempty=len(active),components=sum(int(r['count']) for r in active),
            RMSE=np.mean([float(r['RMSE']) for r in active]) if active else '',
            square_contribution=np.mean([float(r['contribution']) for r in active]) if active else ''))
    table('distance_coverage.csv',summ)
    assert len(rows('bound_check.csv'))==5400 and min(float(r['margin']) for r in rows('bound_check.csv'))>=-1e-9
    assert len(rows('selection_checks.csv'))==72
    dump('validation.json',dict(raw_score_max=max(r['maxdiff'] for r in deviations),bin_additivity_max=worst,
         paired_ID_graph_load_seed=216,formal_updates=20000,success_arms=12,failed=bad,view_sha=sha(S/'02/evidence.sha256')))
    print(read('validation.json'))
if __name__=='__main__':reconcile()

