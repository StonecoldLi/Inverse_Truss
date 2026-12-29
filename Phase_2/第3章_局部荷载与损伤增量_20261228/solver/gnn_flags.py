"""Inspect disagreement across three already trained graph operators without reading FE results."""
from order_flags import *
def infer_three(case,nets):
    x=case.x
    return [combine(case.C,solve(x,'gnn',net)) for net in nets]
def classify(case,sources):
    check=disagreements([Y[1] for Y in sources])
    review=[audit_response(case,Y,'gnn')['priority'] for Y in sources]
    together=[r|check['both'] for r in review]
    return check,review,together
def export_three(case,out):
    require(not out.exists(),'Choose a new output CSV')
    nets=[weights('gnn',s) for s in SEEDS]
    Y=infer_three(case,nets)
    d,o,e=classify(case,Y)
    def pick(N,q,j):
        v=q*N[:,j]
        return case.names[v.argmax()] if v.max()>0 else ''
    rows=[]
    for j,mid in enumerate(case.ids['member_ids']):
        rows.append([mid,*[pick(y[1],q,j) for q in [1,-1] for y in Y],int(d['T'][j]),int(d['C'][j]),
                     *[int(w[j]) for w in o+e],'FE_REVIEW'])
    out.parent.mkdir(parents=True,exist_ok=True)
    array_csv(out,['member',*[f'{q}_{s}' for q in ('T','C') for s in SEEDS],'T_disagree','C_disagree',
                   *[f'{kind}_{s}' for kind in ('original','combined') for s in SEEDS],'flag'],rows)
    print(len(rows),'bars; original counts',[int(r.sum()) for r in o],'combined counts',[int(r.sum()) for r in e])
if __name__=='__main__':
    p=argparse.ArgumentParser(description='Compare seeds 11, 29 and 47. An unmarked bar can also be wrong. Check all combinations.')
    p.add_argument('input',type=Path)
    p.add_argument('--csv',type=Path,required=True)
    a=p.parse_args()
    export_three(parse(a.input),a.csv)
