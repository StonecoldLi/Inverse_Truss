"""Replay the residual fit from initialization using admissible training rows only.
No new selection or fitted file. Also audit rotation and early stopping from saved selection curves."""
from driver import *
from training import digest,training_data,packed,training_source
from residual import initial,forward,step
from core import obs
from collections import Counter
import numpy as np
def main():
    start=obj('training/pre.json')
    assert start['sources']==training_source()
    validate(start['sources']);validate(start['readout'])
    batches={};truth={};train=[g for g in split if int(g)<25]
    for g in train:
        x,v,p=training_data(g)
        truth[g]=p['i']
        batches[g]=[packed(x,*obs(v,k)) for k in range(80)]
    assert len(batches)==25
    out=[];folds=[];count=0
    for seed in cfg['seeds']:
        root=Path('training')/str(seed)
        rec=obj(root/'done.json');st=obj(root/'start.json')
        assert rec['seed']==st['seed']==seed and st['train_g']==train and st['steps']==cfg['model']
        for key,fn in [('start','start.json'),('weights','weights.json'),('trace','trace.csv'),('selection','selection.csv')]:
            assert sha(root/fn)==rec[key]
        w=initial(seed);assert digest(w)==st['initial']==start['initial'][str(seed)]
        rng=np.random.default_rng(seed)
        h=st['steps'];u=np.zeros_like(w);v=np.zeros_like(w)
        saved={z['step']:z for z in obj(root/'weights.json')}
        seen=Counter();matches=0
        for i,row in enumerate(read(root/'trace.csv'),1):
            if i%25==1:order=rng.permutation(train)
            g=order[(i-1)%25]
            draws=np.r_[rng.choice(np.flatnonzero(truth[g]>=0),2,replace=False),rng.choice(np.flatnonzero(truth[g]<0),2,replace=False)]
            assert i==int(row['step']) and g==row['g'] and list(draws)==list(map(int,row['indices'].split('|')))
            loss,grad=zip(*(forward(w,batches[g][j],truth[g][j],True) for j in draws))
            norm=step(w,np.mean(grad,axis=0),u,v,i,h['lr'],h['ridge'],h['grad_cap'])
            assert np.mean(loss)==float(row['loss']) and norm==float(row['grad_norm'])
            if not i%h['period']:
                s=saved[i]
                assert np.array_equal(w,s['weight']) and digest(w)==s['sha']
                matches+=1
            seen[g]+=1
        assert matches==len(saved)==i//h['period'] and i==rec['steps'] and i*4==rec['draws']
        assert min(seen.values())==max(seen.values())==i//25
        count+=matches
        out.append(dict(seed=seed,steps=i,draws=i*4,checkpoints=matches,steps_per_graph=i//25,final_sha=digest(w)))
        sel=list(read(root/'selection.csv'))
        for f in range(3):
            rows=[r for r in sel if int(r['eval_fold'])==f]
            selected={g for g in split if int(g)>=25 and int(split[g]['fold'])==(f+2)%3}
            assert len(selected)==10 and selected==set(st['valid'][str(f)])
            wait=0;best=np.inf
            for k,r in enumerate(rows,1):
                s=int(r['step']);assert k*h['period']==s and s<=i and wait<h['patience']
                assert selected==set(r['select_g'].split('|')) and len(r['select_g'].split('|'))==10
                val=float(r['loss'])
                if val<best:
                    best=val;wait=0;chosen=s
                else:wait+=1
                assert (wait,best,chosen,int(wait==0))==(int(r['wait']),float(r['best']),int(r['selected_step']),int(r['improved']))
            assert wait==h['patience'] or s==h['steps']
            r=rec['models'][str(f)]
            assert r['step']==chosen and r['loss']==best and r['sha']==saved[chosen]['sha'] and r['weight']==saved[chosen]['weight']
            folds.append(dict(seed=seed,eval_fold=f,steps=chosen,loss=best,periods=len(rows),wait=wait,selection='|'.join(sorted(selected)),sha=r['sha']))
        print(seed,i,matches,flush=True)
    assert count==58 and len(folds)==9
    table('training/replay_steps.csv',out);table('training/replay_folds.csv',folds)
    result=dict(checkpoints=count,folds=len(folds),selection_rows=sum(r['periods'] for r in folds),steps=sum(r['steps'] for r in out),
           draws=sum(r['draws'] for r in out),pins=code('tests.py training/replay_steps.csv training/replay_folds.csv training/pre.json'))
    dump('training/replay.json',result)
    return result
