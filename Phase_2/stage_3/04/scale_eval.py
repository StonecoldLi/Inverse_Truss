"""04.2. Score only M; read the original S/B11 scores. No fitting or held-out keys."""
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'03'))
from model03 import (R, S, seeds, sel, dv, dev, Q, o, evalkeys, np, product, meta,
                     graph, features, prediction, rows, sha, read, table, pack, dump)
from score03 import valid_scores, case_rows, envelope
from effects03 import groups, resample

MODES = ('fixed', 'best')
ARMS = ('S', 'M')
SPEC = {r['key']:r for r in rows(S/'02/load_plan.csv') if r['part']=='dev'}
assert __debug__ and len(dv)==len(set(dv))==30 and len(sel)==18
assert len(evalkeys)==54 and set(evalkeys)==set(SPEC)


def checkpoints():
    gate = read(HERE/'gate04.json')
    assert gate['passed'] and gate['steps_trained']==0
    assert all(sha(HERE/k)==h for k,h in gate['files'].items())
    snapshots, records, history = [], {}, {}
    for arm,seed in product(ARMS,seeds):
        label = 'B11' if arm=='S' else 'M'
        stem = (R if arm=='S' else HERE)/'runs'/f'{label}_{seed}'
        rec = read(stem.with_suffix('.json'))
        assert rec['seed']==seed and rec['arm']==label
        assert rec['steps']==rec['measured_steps']==rec['fixed']==20000
        assert rec['weights_sha']==sha(stem.with_suffix('.npz'))
        curve = rows(stem.with_suffix('.csv'))
        assert [int(r['step']) for r in curve]==list(range(100,20001,100))
        for r in curve:
            assert r['arm']==label and int(r['seed'])==seed and int(r['valid'])==612
            assert abs((float(r['template'])+float(r['primary']))/2-float(r['selection']))<1e-12
            history[arm,seed,int(r['step'])] = r
        assert rec['best']==int(min(curve,key=lambda r:float(r['selection']))['step'])
        for mode in MODES:
            assert abs(float(history[arm,seed,rec[mode]]['selection'])-rec[mode+'_selection'])<1e-12
        records[arm,seed] = rec
        if arm=='S':
            continue
        assert all(rec[q]==records['S',seed][q] for q in ('init_global','init_local'))
        with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
            assert int(z['step'])==20000
            weights = [z[f'w{i}'] for i in range(9)]
        assert all(w.dtype==np.float64 and len(w)==200 for w in weights)
        for mode in MODES:
            j = rec[mode]//100-1
            assert int(curve[j]['step'])==rec[mode]
            snapshots.append((dict(arm='M',seed=seed,mode=mode,step=rec[mode]),
                              [w[j].copy() for w in weights]))
    return snapshots,records,history


def score_m(snapshots):
    env = []
    for t in dv:
        assert list(dev.keys(t))==evalkeys
        x,ids,y = dev.inputs(t),dev.ids(t),dev.targets(t)
        F,Y = x['F'],[y[q] for q in Q]
        assert all(np.isfinite(a).all() and len(a)==54 for a in [F,*Y])
        G,L = graph(x),features(x,F)
        crit = np.argsort(-abs(Y[1]),axis=1,kind='stable')[:,:int(np.ceil(.05*Y[1].shape[1]))]
        archive = dict(keys=evalkeys,member_ids=ids['member_ids'],critical_row0=crit)
        data = []
        for info,w in snapshots:
            P = prediction(x,G,F,w,features0=L)
            valid = np.logical_and.reduce([np.isfinite(p).all(1) for p in P])
            a,signed = valid_scores(x,ids,F,Y,P,crit,valid)
            archive['critical_'+info['mode']+'_M_'+str(info['seed'])] = signed
            if valid[:30].all():
                env.extend(envelope(t,info,Y[1],P[1],archive))
            data.extend(case_rows(t,info,SPEC,a,valid))
        table(HERE/'scores'/(t+'.csv'),data)
        pack(HERE/'fields'/(t+'.npz'),**archive)
    if env:
        table(HERE/'envelopes.csv',env)
    print('M scored',len(dv)*len(snapshots)*50,'aux',len(dv)*len(snapshots)*4,flush=True)


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group()
    action.add_argument('--score-only',action='store_true')
    action.add_argument('--reuse-scores',action='store_true')
    args = p.parse_args()
    w,records,history = checkpoints()
    if not args.reuse_scores:
        score_m(w)
    if not args.score_only:
        from scale_stats import summarize
        summarize(records,history)


if __name__=='__main__':
    main()
