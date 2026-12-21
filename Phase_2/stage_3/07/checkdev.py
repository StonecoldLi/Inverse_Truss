from common07 import *
import setup02 as o
def replay():
    D=R/'dev'
    score=js(D/'scored.json')
    for k,v in score['files'].items():assert sha(D/(k+'.csv'))==v
    prior={};seen=[];count=Counter()
    for path,cols in [('06/physics_pairs.csv',['recovered','hard']),('06/energy_062/evaluation/physics_pairs.csv',['potential']),('06/balance_062/evaluation/physics_pairs.csv',['balance'])]:
        for r in read(S/path):
            if r['tag'] not in o.dev:continue
            for a in cols:
                prior[r['tag'],r['seed'],r['key'],'energy' if a=='potential' else a]={q:r[a+'_'+q] for q in ['E','u','N','R']}
    for t in o.dev:
        rows=read(D/'chunks'/t/'scores.csv')+read(D/'chunks'/t/'wind_aux.csv')
        by={(r['arm'],r['mode'],r['seed'],r['key']):r for r in rows}
        assert len(by)==len(rows)==54*54
        for num in ['03','04']:
            for r in read(S/num/'scores'/(t+'.csv')):
                if r['mode'] not in modes:continue
                v=by[r['arm'],r['mode'],r['seed'],r['key']]
                assert v['step']==r['step']
                err=max(abs(float(v[q])-float(r[q])) for q in ['E','u','N','R'])
                assert err<1e-9,(v,err)
                seen.append(dict(tag=t,key=r['key'],arm=r['arm'],mode=r['mode'],seed=r['seed'],max_diff=err))
                if r['mode']=='fixed' and r['arm'] in ('B11','M') and v['scale'] in ('S4','S5') and v['group']=='inner':
                    count[r['arm']]+=1-int(v['strict_hit'])
        for k,v in by.items():
            a,mode,s,key=k
            if mode!='fixed' or (t,s,key,a) not in prior:continue
            err=max(abs(float(v[q])-float(value)) for q,value in prior[t,s,key,a].items())
            assert err<1e-9,(k,err)
            seen.append(dict(tag=t,key=key,arm=a,mode=mode,seed=s,max_diff=err))
    print(len(seen),max(r['max_diff'] for r in seen),count)
    assert len(seen)==1620*3*5*2+1980*4
    assert count==dict(B11=133,M=109)
    table(D/'replay.csv',seen)
    v=read(D/'wind_diagnostics.csv')
    assert len(v)==30*10*54
    dev=max(float(r[q]) for r in v if r['diagnostic']=='self' for q in Q)
    assert dev<1e-10
    # Mock third ledger joins exactly to the development Y rows and contributes no new observations.
    data={(r['tag'],r['key'],r['mode'],r['seed'],r['arm']):r for r in read(D/'scores.csv') if r['group']=='Y'}
    mock=[data[tuple(v[k] for k in ('tag','key','mode','seed','arm'))] for v in read(D/'mock_seen_Y.csv')]
    assert len(mock)==54*36
    table(D/'mock_Y_scores.csv',mock)
    dump(D/'replay.json',dict(replayed=len(seen),max_diff=max(r['max_diff'] for r in seen),Cprime_max=dev,
         peak_mismatch=count,dev_only=True))
if __name__=='__main__':replay()
