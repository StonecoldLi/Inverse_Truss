"""Read-only replay of all 200 validation scores for both arms and M validation data provenance."""
from base04 import *
sys.path.insert(0,str(S/'03'))
import engine03 as e
def verify():
    assert js(R/'gate04.json')['passed'] and len(e.sel)==18
    assert all(list(e.select.keys(t))==e.templates+e.inner and old.records[t]['role']=='select18' for t in e.sel)
    raw=defaultdict(list)
    for t in e.sel:
        x=e.select.inputs(t);Y=e.select.targets(t);Z=e.stats(x,x['F'],Y)
        saved=e.load('stats/'+t+'.npz')
        assert set(Z)==set(saved) and all(np.array_equal(v,saved[k]) for k,v in Z.items())
        for k,v in Z.items():raw[k].append(v)
    V={k:np.concatenate(vec) for k,vec in raw.items()}
    out=[]
    for arm,source in [('S',S/'03'),('M',R)]:
        for seed in e.seeds:
            stem=source/'runs'/f"{'B11' if arm=='S' else 'M'}_{seed}"
            hist=read(stem.with_suffix('.csv'));info=js(stem.with_suffix('.json'))
            assert sha(stem.with_suffix('.npz'))==info['weights_sha'] and len(hist)==200 and info['steps']==info['fixed']==20000
            with np.load(stem.with_suffix('.npz'),allow_pickle=False) as z:
                assert int(z['step'])==20000
                W=[z['w'+str(i)] for i in range(9)]
            assert sum(w[0].size for w in W)==12352 and all(w.dtype==np.float64 and len(w)==200 and np.isfinite(w).all() for w in W)
            for j,row in enumerate(hist):
                step=(j+1)*100
                assert int(row['step'])==step and row['valid']=='612'
                scores=e.validate([w[j] for w in W],V)
                err=max(abs(float(row[k])-v) for k,v in scores.items())
                assert err<=1e-12
                out.append(dict(arm=arm,seed=seed,step=step,index0=j,best=int(info['best']==step),fixed=int(step==20000),**scores,max_abs_diff=err))
            print(arm,seed,max(a['max_abs_diff'] for a in out),flush=True)
    assert len(out)==1200
    table('selection_replay.csv',out)
if __name__=='__main__':verify()
