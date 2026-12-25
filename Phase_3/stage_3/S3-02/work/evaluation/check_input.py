"""Scoring-side guard. Reconstruct raw rank from the full frozen weight vector,
never trust a truncated external list. Applies only to the healthy/single-rod pilot.
"""
import math
import numpy as np

def check_prediction(row,logw):
    if logw.ndim!=1 or not len(logw) or not np.isfinite(logw).all():
        raise ValueError('pilot weights')
    ids=np.argsort(-logw,kind='mergesort')
    w=logw[ids]
    raw=w[0]+math.log(math.fsum(math.exp(a-w[0]) for a in w[:3]))
    norm=w[0]+math.log(math.fsum(math.exp(a-w[0]) for a in w))
    if not math.isclose(raw,row['score'],rel_tol=0.,abs_tol=2e-10) or not math.isclose(norm,row['log_norm'],rel_tol=0.,abs_tol=2e-10):
        raise ValueError('inconsistent raw score')
    groups=[]
    for j,i in enumerate(ids):
        if j and len(groups)==4 and w[j-1]-w[j]>1e-12: break
        if not j or w[j-1]-w[j]>1e-12: groups.append([])
        groups[-1].append(int(i)+1)
    pre=[]
    for grp in groups:
        if len(pre)+len(grp)>3: break
        pre.extend(grp)
    leader=pre[0] if pre and len(groups[0])==1 else None
    if (row['pre']!=pre or row['groups']!=groups or row['leader']!=leader
            or any(type(i) is not int for i in row['pre'])):
        raise ValueError('untrusted shortlist')
    if row['point'] is not None and (leader is None or not .1<=row['point']<=.25):
        raise ValueError('untrusted point')

def verify_all(scores,path):
    with np.load(path,allow_pickle=False) as a:
        data={m:a[m] for m in 'ABC'}
    i=0
    for r in scores.values():
        if i!=r['offset']: raise ValueError('offset')
        j=i+r['M']
        for m in 'ABC':
            check_prediction(r['pred'][m],data[m][i:j])
        i=j
    if any(len(v)!=i for v in data.values()): raise ValueError('incomplete')
