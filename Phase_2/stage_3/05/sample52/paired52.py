"""Recheck diagnostic predictions after relabelling, and compare by whole G parent."""
import argparse
import os
from pathlib import Path
import sys

for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]/'04/condition'), str(HERE.parents[3]),
                str(HERE.parents[3]/'stage_3/3D_SpatialStructures/phase2')]
import numpy as np
from numpy.linalg import norm
import diagnostic52 as diag
from checks52 import renumber, rel, FLOORS


def audit(meta,models):
    name = meta['case']
    with np.load(HERE/'arrays'/(name+'.npz'),allow_pickle=False) as data:
        x = {k:data[k] for k in (*diag.GEOM,'node_ids','member_ids','mask','density_kg_m3','end_ids','direction')}
        assert tuple(data['keys'][:5])==diag.KEYS
        x['F'] = data['F'][:5]
        truth = data['N'][:5]
    y,a,b = renumber(x)
    _,P = diag.predict({k:meta[k] for k in diag.TAGS},{k:y[k] for k in diag.GEOM},y['F'],models)
    with np.load(diag.OUT/'predictions'/(name+'.npz'),allow_pickle=False) as prev:
        assert tuple(prev['keys'])==diag.KEYS
        assert np.array_equal(x['member_ids'],prev['member_ids']) and np.array_equal(x['node_ids'],prev['node_ids'])
        ids = np.arange(len(x['member_ids'])) < 8*int(meta['m'])*int(meta['n'])
        for seed,raw in P.items():
            errs = []
            for q,z in zip(diag.CHANNELS,raw):
                if q=='N':
                    mapped = z[:,b]
                else:
                    key = 'free' if q=='u' else 'fixed'
                    expanded = np.zeros_like(y['F'])
                    expanded[:,y[key]] = z
                    mapped = expanded.reshape(len(z),-1,3)[:,a].reshape(z.shape[0],-1)[:,x[key]]
                errs.append([rel(u,v,FLOORS[q]) for u,v in zip(mapped,prev[f'{q}_{seed}'])])
            assert np.max(errs)<=1e-10,(name,seed,np.max(errs))
            n = prev[f'N_{seed}']
            for h,key in enumerate(diag.KEYS):
                diff = n[h]-truth[h]
                yield dict(case=name,parent=meta['parent'],side=meta['side'],seed=seed,key=key,
                           relabel_u=errs[0][h],relabel_N=errs[1][h],relabel_R=errs[2][h],
                           original_count=ids.sum(),added_count=(~ids).sum(),
                           original_N=rel(n[h,ids],truth[h,ids],1e-6),
                           added_N=rel(n[h,~ids],truth[h,~ids],1e-6) if (~ids).any() else '',
                           added_truth_norm=norm(truth[h,~ids]) if (~ids).any() else '',
                           added_error_sq_share=norm(diff[~ids])**2/norm(diff)**2 if (~ids).any() else '')


def main(record):
    cases = [r for r in diag.read(HERE/'families.csv') if r['family']=='G1']
    seeds = dict(diag.checkpoints())
    audit_rows = [r for meta in cases for r in audit(meta,seeds)]
    scores = diag.read(diag.OUT/'scores.csv')
    def index(r): return (r['parent'],int(r['seed']),r['key'],r['side'])
    by_key = {index(r):r for r in scores}
    assert len(by_key)==len(audit_rows)==360 and set(by_key)==set(map(index,audit_rows))
    for r in audit_rows:
        s = by_key[index(r)]
        assert s['valid']==s['common']=='1' and s['case']==r['case']
        if s['side']=='control':
            assert np.isclose(float(s['N']),r['original_N'],rtol=1e-12,atol=1e-12)
        s.update(r)
    # [parent, seed, side, metric], balanced 4-class average. Keep the arms paired.
    tags = [m for m in cases if m['side']=='primary']
    fields = ['E','u','N','R','original_N']
    sides = ['control','primary']
    def mean(m,s,side,q):
        a = [by_key[m['parent'],s,k,side] for k in diag.KEYS]
        return np.average([float(r[q]) for r in a],weights=[2,1,1,2,2])
    values = np.array([[[[mean(m,s,side,q) for q in fields] for side in sides]
                        for s in diag.SEEDS] for m in tags])
    per_parent,stats = [],[]
    strata = {}
    for i,m in enumerate(tags):
        strata.setdefault((m['form'],m['band']),[]).append(i)
        for j,s in enumerate(diag.SEEDS):
            r = {k:m[k] for k in ('base','parent','band','form','pattern')}
            for k,q in enumerate(fields):
                c,p = values[i,j,:,k]
                r.update({'G0_'+q:c,'G1_'+q:p,'G0_minus_G1_'+q:c-p})
            r.update(seed=s,added_N=mean(m,s,'primary','added_N'),
                     added_error_sq_share=mean(m,s,'primary','added_error_sq_share'))
            per_parent.append(r)
    assert len(strata)==6 and all(len(v)==2 for v in strata.values())
    rng = np.random.default_rng(5203)
    pick = np.concatenate([rng.choice(strata[k],(2000,2)) for k in sorted(strata)],axis=1)
    for j,seed in enumerate((*diag.SEEDS,'mean')):
        v = values[:,j] if seed!='mean' else values.mean(1)
        for k,q in enumerate(fields):
            c,p = v[:,:,k].T
            delta = c-p
            lo,hi = np.quantile(delta[pick].mean(1),[.025,.975])
            stats.append(dict(seed=seed,channel=q,parents=len(tags),G0=c.mean(),G1=p.mean(),
                              G0_minus_G1=delta.mean(),gain=delta.mean()/c.mean() if c.mean()>1e-12 else '',
                              low=lo,high=hi,higher_error_on_G1=(delta<0).sum()))
    diag.table('relabel.csv',audit_rows,record)
    diag.table('parents.csv',per_parent,record)
    diag.table('paired.csv',stats,record)
    print('Max prediction relabelling difference',max(r['relabel_'+q] for r in audit_rows for q in 'uNR'))
    for r in stats[-len(fields):]:
        print(r)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--record',action='store_true')
    main(parser.parse_args().record)
