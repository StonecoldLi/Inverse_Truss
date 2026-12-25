"""Version 1.1 regressions. Only synthetic inputs and a read-only audit of frozen outputs."""
import csv
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
for k in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','BLIS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
V=Path(__file__).resolve().parent
W=V.parent
E=W/'evaluation'
sys.path[:0]=[str(V/'evaluation'),str(V)]
from pilot import check, check_pools
from check_input import check_prediction,verify_all
import numpy as np
from scorer import Model, rank, calibrate, release
from scipy.special import logsumexp


def legacy(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def rejected(fn,*args):
    try:
        fn(*args)
    except ValueError:
        return
    raise ValueError('unexpected acceptance '+fn.__name__)


def models():
    # Keep three roles. First rod has tiny norm and is the unique leader.
    for scale in (1.e-200,1.e-160,1.e-155):
        model=Model(np.diag([scale,1.,1.]),[.5]*3,[0,1,2])
        check(model.s[0]==scale,'scaled row norm')
        for b,d in [(10.,.25),(-10.,.10),(0.,.10)]:
            projection=[b,-100.,-100.]
            for m in 'ABC':
                p=model.from_projection(projection,m)
                check(p['leader']==1 and abs(p['point']-d)<=1e-15,'tiny point')
                q=model.score([b/scale,-100.,-100.],m,return_moments=False)
                check(q['leader']==1 and q['d_mean'] is None and q['d_second'] is None
                      and abs(q['point']-d)<=1e-15 and abs(q['score']-p['score'])<1e-13,'tiny end-to-end')
    # A tiny but representable interior projection, using extended scale in reference.
    scale=1.e-155
    b=.20*scale*scale
    c=(b/scale)/scale
    for m in 'ABC':
        p=model.from_projection([b,-100.,-100.],m)
        check(p['leader']==1 and abs(p['point']-c/(1.+.5*c))<1e-15,'subnormal interior point')
    blank=Model(np.diag([0.,1.,1.]),[.5]*3,[0,1,2])
    rejected(blank.from_projection,[1.,0.,0.])
    p=blank.from_projection([0.,-100.,-100.],'C')
    check(p['leader']==1 and p['point'] is None and release(p,-10.)['write'] is None,'exact zero')


def guards():
    old=legacy(E/'check_input.py','legacy_guard')
    z=-math.inf
    fixtures=[([1.,z,z,z],[1],[[1],[2,3,4]]),
              ([z,-1.,z,3.,z],[4,2],[[4],[2],[1,3,5]]),
              ([2.,2.,z,z],[1,2],[[1,2],[3,4]]),
              ([1.,0.,-1.,z,z],[1,2,3],[[1],[2],[3],[4,5]]),
              ([0.,-.8e-12,-1.6e-12,-2.4e-12,z],[],[[1,2,3,4],[5]]),
              ([-801.,-802.,-803.,-804.,z,z],[1,2,3],[[1],[2],[3],[4],[5,6]])]
    with np.errstate(invalid='raise',divide='raise',over='raise'):
        for i,(x,expected,groups) in enumerate(fixtures):
            a=np.array(x)
            score,pre,first,g=rank(a)
            check(pre==expected and g==groups,'zero group')
            row=dict(pre=pre,leader=first,groups=g[:4],score=score,log_norm=float(logsumexp(a)),point=None)
            if not i:
                rejected(old.check_prediction,row,a)
            check_prediction(row,a)
            for bad in [dict(row,score=score+1.),dict(row,groups=[]),dict(row,pre=[999]),
                        dict(row,leader=999),dict(row,log_norm=row['log_norm']+1.)]:
                rejected(check_prediction,bad,a)
        for x in ([],[z]*4,[np.nan,1.],[np.inf,1.],[[1.]]):
            rejected(check_prediction,{},np.array(x))
            rejected(rank,x)
    p=json.loads((V/'evaluation/receipt.json').read_bytes())
    check_pools(p['start'],p['finish'])
    pools=p['finish']['pools']
    for bad in ({},{'pools':[]},{'pools':[dict(x,num_threads=2) for x in pools]},
                {'pools':[dict(x,filepath='unknown') for x in pools]}):
        rejected(check_pools,p['start'],bad)


def frozen():
    # Evaluator only. The 1.1 replay must have already matched the pinned 1.0 packets.
    match=json.loads((V/'evaluation/match.json').read_bytes())
    check(match['prediction_bytes_equal'] and match['checked_vectors']==1860,'replay')
    records=[json.loads(x) for x in (E/'submission.jsonl').read_bytes().splitlines()]
    scores={x['token']:x for x in records}
    check(len(records)==len(scores)==620,'unique records')
    verify_all(scores,E/'logweights.npz')
    def rows(name):
        with (E/name).open(encoding='utf-8-sig',newline='') as f:
            return list(csv.DictReader(f))
    roster=rows('truth.csv')
    labels={r['token']:r for r in roster}
    check(len(roster)==len(labels)==620 and set(scores)==set(labels),'frozen roster')
    allowed=set()
    cuts={}
    for x in rows('thresholds.csv'):
        scope,layout,m=(x[k] for k in ('scope','layout','method'))
        members=[t for t,r in labels.items() if r['layout']==layout and
                 ((scope=='dev30' and layout!='xyz_all') or (scope=='C1' and int(r['g'])<=34))]
        cal=[scores[t]['pred'][m]['score'] for t in members if labels[t]['kind']=='cal']
        c=calibrate(cal)
        check(all(float(x[k])==v for k,v in c.items()),'calibration drift')
        cuts[scope,layout,m]=c['tau']
        allowed.update((scope,t,m) for t in members if labels[t]['kind']!='cal')
    check(len(cuts)==15 and len(allowed)==1650,'expected decisions')
    for line in (E/'official.jsonl').read_bytes().splitlines():
        r=json.loads(line)
        scope,t,m=r['scope'],r['token'],r['method']
        allowed.remove((scope,t,m))
        a=scores[t]['pred'][m]
        cut=cuts[scope,labels[t]['layout'],m]
        check(cut==r['cut'] and a['score']==r['score'] and
              all(r[k]==v for k,v in release(a,cut).items()),'decision drift')
    check(not allowed,'lost decision')
    print('PASS frozen 1860 vectors, 15 pilot cuts, 1650 releases unchanged')


if __name__=='__main__':
    suite=legacy(W/'test_interface.py','archived_synthetic')
    check(suite.Model is Model and len(suite.run())==69,'legacy suite')
    with np.errstate(divide='raise',invalid='raise',over='raise'):
        models()
    guards()
    print('PASS 69 original checks, tiny models, exact zeros, counterfeit groups and pool drift')
    frozen()
