"""Audit extrema independently with archived vectors, Python scalar comparisons and archived counters."""
import sys,csv,hashlib,json
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent
D=R.parents[1]/'stage_3/07/dev'
def rows(f):
    with f.open(encoding='utf-8-sig',newline='') as stream:yield from csv.DictReader(stream)
def check():
    e={(r['tag'],r['arm'],r['seed'],r['sign']):r for r in rows(R/'envelope.csv')}
    n=0
    for r in rows(D/'envelopes.csv'):
        if r['mode']!='fixed':continue
        t=r['tag'];a=r['arm'];s=r['seed'];c='T' if r['sign']=='tension' else 'C'
        q=e[t,a,s,c]; assert int(q['count'])==int(r['eligible']) and int(q['hits'])==int(r['control_hits'])
        assert abs(float(r['MAE'])/1000-float(q['mae_env']))<1e-9
        n+=1
    maxima=0;err=[]
    for r in rows(R/'pooled.csv'):
        t=r['worst_tag'];a=r['arm'];s=r['seed'];c=r['sign'];sign=1 if c=='T' else -1
        ref=D/'references'/(t+'.npz')
        with np.load(D/'ids'/(t+'.npz')) as z:mid=list(map(int,z['member_ids']))
        with np.load(ref) as z:FE=z['N'][:30].T
        with np.load(D/'predictions'/t/(a+'_'+s+'_20000.npz') if a!='FE' else ref) as z:P=z['N'][:30].T
        best=-1.
        for m,truth,model in zip(mid,FE,P):
            i=max(range(30),key=lambda j:sign*truth[j])
            if sign*truth[i]<=0:continue
            j=max(range(30),key=lambda j:sign*model[j])
            regret=sign*(truth[i]-truth[j])/1000
            if regret>best:
                best=regret;record=(m,f'C{i+1:02}',f'C{j+1:02}');bias=sign*(model[j]-truth[j])/1e3
        assert record==(int(r['worst_id']),r['worst_fe_key'],r['worst_pred_key']),r
        err.extend([abs(best-float(r['max_L'])),abs(bias-float(r['worst_bias']))]);maxima+=1
    assert max(err)<1e-10 and n==1620 and maxima==56
    rec=list(rows(R/'work.csv'));neg={a:sum(int(r['negative']) for r in rec if r['arm']==a) for a in ['FE','B11','M','hard','energy','balance']}
    assert neg==dict(FE=0,B11=48,M=23,hard=24,energy=23,balance=54)
    original={};k=0;diff=0
    for r in rows(D/'scores.csv'):
        if r['mode']=='fixed':original[r['tag'],r['arm'],r['seed'],r['key']]=tuple(float(r[j]) for j in ['E','equil','dist_m','peak_hit','all_joint'])
    for r in rows(R/'scores.csv'):
        if r['arm']=='FE' or r['key'] in ['W+X','W-X','W+Y','W-Y']:continue
        a=original.pop((r['tag'],r['arm'],r['seed'],r['key']))
        diff=max(diff,max(abs(u-float(r[v])) for u,v in zip(a,['E','resU','dist_m','peak_hit','joint'])));k+=1
    assert k==40500 and not original and diff<1e-9,diff
    return dict(old_envelopes=n,peak_records=maxima,extreme_max_abs_kN=max(err),work_negative=neg,score_records=k,max_score_deviation=diff)
if __name__=='__main__':print(json.dumps(check(),indent=2))
