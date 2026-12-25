"""Descriptive execution checks from already frozen paired data only."""
from pilot import E,D,check,keep,encode,sha,rel,csvbytes,now,CREATE
import csv,io,json,math,numpy as np
from itertools import combinations
from collections import Counter
def main():
    access=[]
    def read(name):
        raw=(E/name).read_bytes()
        access.append(dict(at=now(),role='evaluation diagnostics',path=rel(E/name),sha256=sha(raw),fields='all',access='read'))
        return raw
    def table(name):
        return list(csv.DictReader(read(name).decode('utf-8-sig').splitlines()))
    pred=[json.loads(line) for line in read('submission.jsonl').splitlines()]
    times=table('runtime.csv')
    off=table('offline.csv')
    diag=table('timing_accuracy.csv')
    forms=table('scored.csv')
    check(len(pred)==len(times)==620 and len(off)==len(diag)==70,'shape')
    with np.load(io.BytesIO(read('logweights.npz')),allow_pickle=False) as f:
        w=f['C']-f['B']
    check(len(w)==1109600 and max(abs(w))<=math.log(1.2)+1e-8,'prior ratio bound')
    out=dict(M=len(w),max_logweight_C_minus_B_abs=float(max(abs(w))),
             max_alarm_score_C_minus_B_abs=max(abs(r['pred']['C']['score']-r['pred']['B']['score']) for r in pred),
             time_ms={},agreement={},accuracy={},peak_counts={},prior_change=[])
    for method in 'ABC':
        out['time_ms'][method]={}
        for lay in ['z_55','xyz_35','xyz_all','pool']:
            a=np.array([int(r[method]) for r in times if lay=='pool' or r['layout']==lay])/1e6
            out['time_ms'][method][lay]=dict(n=len(a),median=float(np.median(a)),p95=float(np.percentile(a,95)))
    out['offline_ms']=dict(load=sum(float(r['shared_load_ms']) for r in off if r['layout']=='z_55'),
         template=sum(float(r['build_ms']) for r in off),model=sum(float(r['offline_ns'])*1e-6 for r in off))
    for field in ['A_max_abs_score','B_max_abs_score','A_max_abs_d','B_max_abs_d','C_max_logw','C_max_d1','C_max_d2','C_max_ratio','C_delta_S']:
        out['accuracy'][field]=max(float(r[field]) for r in diag)
    for field in ['peak_left','peak_right','peak_inside']:
        out['peak_counts'][field]=sum(int(r[field]) for r in diag)
    check(sum(out['peak_counts'].values())==len(w),'peak counts')
    for x,y in combinations('ABC',2):
        e=[(r['pred'][x],r['pred'][y]) for r in pred]
        delta=[abs(a['point']-b['point']) for a,b in e if a['leader']==b['leader'] and a['point'] is not None and b['point'] is not None]
        check(max(delta)==0.,'point estimator')
        out['agreement'][x+y]=dict(same_point_n=len(delta),max_delta=max(delta),
            changed_set=sum(set(a['pre'])!=set(b['pre']) for a,b in e),
            changed_order_or_set=sum(a['pre']!=b['pre'] for a,b in e),
            changed_leader=sum(a['leader']!=b['leader'] for a,b in e))
    for scope,lay in sorted({(r['scope'],r['layout']) for r in forms}):
        for kind in ['health','cont','disc']:
            q=[r for r in forms if (r['scope'],r['layout'],r['kind'])==(scope,lay,kind)]
            u={r['token']:r for r in q if r['method']=='B'}
            v={r['token']:r for r in q if r['method']=='C'}
            check(v.keys()==u.keys(),'pair')
            out['prior_change'].append(dict(scope=scope,layout=lay,kind=kind,n=len(u),
                **{f:sum(u[i][f]!=v[i][f] for i in u) for f in ('pre_hit','alarm','issued','R3','R1','write')}))
    for method in 'ABC':
        for lay in ['z_55','xyz_35','xyz_all']:
            r=[x for x in forms if x['scope']==('C1' if lay=='xyz_all' else 'dev30') and x['layout']==lay and x['method']==method and x['kind']!='health']
            a,b=[{x['pair']:x for x in r if x['kind']==j} for j in ['cont','disc']]
            check(a.keys()==b.keys() and all(a[k]['truth']==b[k]['truth'] and
                    (float(a[k]['d_true'])<.175)==(float(b[k]['d_true'])==.1) for k in a),'matched damage')
    h=keep(E/'diagnostics.json',(json.dumps(out,indent=2,allow_nan=False)+'\n').encode())
    if CREATE: keep(E/'diagnostics_access.csv',csvbytes(access))
    print('PASS diagnostic summary',h[:16])
if __name__=='__main__':main()
