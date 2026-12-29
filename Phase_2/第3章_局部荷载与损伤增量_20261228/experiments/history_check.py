"""Recompute the earlier development-only derivative-supervision contrast from stored rows."""
from pathlib import Path
import csv,math,statistics as st,collections,argparse
P=Path(__file__).resolve().parents[1]
def read(name):
    with (P/'inputs/history'/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:yield from csv.DictReader(f)
def run(out):
    truth={r['arm']:r for r in read('transfer_summary') if r['scope']==r['key']=='all'}
    by=collections.defaultdict(lambda:collections.defaultdict(list))
    keys=set();weak=set();records=[];history=set()
    for r in read('transfer_cases'):
        if r['arm'] not in ('GNN','Delta','Adjoint'):continue
        assert r['tag'].startswith('dev_') and int(r['seed']) in [11,29,47]
        k=tuple(r[p] for p in ('tag','changed_member','drop','key'))
        if r['band']=='history':
            assert r['pair']=='0';history.add(k);continue
        assert r['band'] in ('near','far') and 1<=int(r['pair'])<=6
        by[r['arm']][r['tag'],r['seed']].append(r)
        keys.add(k)
        if float(r['z_norm_m'])<=1.e-12:weak.add(k)
    assert len(history)==6 and not history.intersection(keys)
    assert len(keys)==648 and len(weak)==5,(len(keys),len(weak))
    for method,z in by.items():
        assert len(z)==27 and all(len(r)==72 for r in z.values())
        assert len({t for t,s in z})==9
        def pooled(rs):
            a,b=[math.fsum(float(r[k])**2 for r in rs) for k in ('z_err_m','z_norm_m')]
            return math.sqrt(a/b)
        def mean(k):
            return st.mean(st.mean(float(r[k]) for r in rows) for rows in z.values())
        fields=dict(z_pooled_norm=st.mean(pooled(rs) for rs in z.values()),B_N=mean('B_N'),
                    isolate_B_N=mean('isolate_B_N'),z_rel=mean('z_rel'))
        for k,x in fields.items():
            assert math.isclose(x,float(truth[method][k]),rel_tol=1.e-12,abs_tol=1.e-15),(method,k,x,truth[method][k])
        records.append(dict(arm=method,parents=9,seeds=3,inputs=len(keys),separate_history=len(history),weak=len(weak),**fields))
    assert len(records)==3
    out.mkdir(parents=True,exist_ok=True)
    with (out/'history.csv').open('w',encoding='utf-8-sig',newline='') as f:
        wr=csv.DictWriter(f,list(records[0]));wr.writeheader();wr.writerows(records)
    print('Historical data aggregation checked',len(records),len(keys),len(weak))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('--out',required=True,type=Path);run(a.parse_args().out)

