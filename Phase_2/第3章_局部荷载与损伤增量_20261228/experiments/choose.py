"""Length is chosen using only the original 18 ID grids and four local cases per grid."""
from common import *
from graph_filter import GraphFilter,load_bank
def work(out,bank_path):
    assert_fresh(out)
    bank=load_bank(bank_path)
    ids=ID
    records=[]
    for t in ids:
        x=get(t)
        op=GraphFilter(x)
        F=x['F'][np.r_[0:30,42:46]];keys=x['keys'][np.r_[0:30,42:46]]
        Y=exact(x,F)
        for n,P in op.evaluate_many(F,bank):
            arr=numeric(Y,P)
            for j,k in enumerate(keys):
                records.append(dict(tag=t,n=n,key=k,group='local' if j>=30 else 'regular',**{q:arr[q][j] for q in ('u','N','R','E','joint')}))
    table(out/'cases.csv',records)
    rows=[]
    for n in [0,*bank]:
        r=[v for v in records if v['n']==n]
        h=dict(n=n)
        for g in ('local','regular'):
            sub=[q for q in r if q['group']==g]
            assert len(sub)==18*(4 if g=='local' else 30)
            h[g+'_E']=float(col(sub,'E').mean())
            h[g+'_max_E']=max(col(sub,'E'))
            h[g+'_joint']=int(col(sub,'joint').sum())
        h['pass_rule']=int(h['local_joint']>=.95*72 and h['regular_joint']==540)
        rows.append(h)
    assert rows[0]['regular_joint']==540 and not rows[0]['local_joint']
    successful=[q for q in rows if q['pass_rule']]
    chosen=successful[0] if successful else min(rows[1:],key=lambda q:(-q['local_joint'],q['local_E'],q['n']))
    table(out/'length.csv',rows)
    dump(out/'selected.json',dict(**chosen,fit_sha=sha(bank_path),rule_sha=sha(ROOT/'refine-logs/EXPERIMENT_PLAN.md'),selection=ids))
    print('selection',chosen,sha(out/'selected.json'))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--fit',type=Path,default=RES/'fit/filters.json')
    a=p.parse_args()
    work(a.out,a.fit)
