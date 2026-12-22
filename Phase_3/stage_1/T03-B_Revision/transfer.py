"""Common third load. Open only after scoring and all prediction files have been locked.
No new independent data are claimed for this previously opened development load."""
from driver import *
import numpy as np,pandas as pd,scipy.sparse as sp,ast,collections
from scipy.sparse.linalg import splu
from numpy.linalg import norm
def model_loaded():
    p=pin_b('third/check.py')
    tree=ast.parse(p.read_text(encoding='utf-8-sig'))
    parts=[q for q in tree.body if isinstance(q,ast.FunctionDef) and q.name=='model']
    assert len(parts)==1
    # The audited formula reads only the named basis column after validating the registered file.
    scope=dict(np=np,sp=sp,splu=splu,norm=norm,R=R,A=A,sha=sha,Path=Path,allow=allow,access=allow)
    exec(compile(ast.Module(body=parts,type_ignores=[]),str(p),'exec'),scope)
    return scope['model']
def main():
    src=obj('evaluation/receipt.json');validate(obj('evaluation/submitted.json')['files'])
    validate(src['source']);validate({'evaluation/'+k+'.csv':h for k,h in src['outputs'].items()})
    assert src['submitted']==sha('evaluation/submitted.json')
    pin=code('evaluation/receipt.json evaluation/submitted.json evaluation/thresholds.csv evaluation/cases.csv run.py transfer.py')
    first=Path('transfer/opening.json')
    if first.exists():
        old=obj(first)['pin']
        assert old=={**pin,'transfer.py':sha('history/transfer_first.txt')}
    opening=Path('transfer/restart.json')
    if not opening.exists():dump(opening,dict(time=now(),pin=pin,base=sha(pin_b('third/check.py')),old='previously opened development load'))
    assert obj(opening)['pin']==pin
    base={q['g']:q for q in read(pin_a('split.csv'))}
    srcs={(q['g'],q['row']):q for q in read(pin_a('private/cases.csv'))}
    model=model_loaded()
    groups=collections.defaultdict(list);skipped=0
    for r in read('evaluation/cases.csv'):
        if r['kind']=='bias':
            skipped+=1;continue
        groups[r['g']].append(r)
    out=[];summ=[]
    for g,s in base.items():
        childsrc(s)
        h,pred,z=model(s,pina)
        assert z['independent']==1
        summ.append(z)
        cache={}
        for r in groups[g]:
            j=r['row'];t=srcs[g,j]
            assert t['member']==r['member'] and t['d']==str(float(r['d'])) and t['noise']==r['noise']
            real=tuple(i for i in [t['member'],t['member2']] if i)
            if j not in cache:cache[j]=pred(real,[float(t[k]) for k in ('d','d2')][:len(real)])
            truth=cache[j]
            if int(r['issued']):bars=[r['first']];d=[float(r['rate'])]
            elif int(r['pair_issued']):bars=r['pair_first'].split('|');d=list(map(float,r['pair_rates'].split('|')))
            else:bars=[];d=[]
            calc=pred(bars,d)
            b=norm(truth);e=norm(truth-calc);bt=norm(h+truth-h);et=norm((h+truth)-(h+calc))
            better=e<b and et<bt;worse=e>b and et>bt
            assert bars or not (better or worse)
            exact=int(bool(real) and set(real)==set(bars))
            assert exact==int(r['valid'])
            out.append(dict(g=g,row=j,method=r['method'],seed=r['seed'],pool=r['pool'],noise=r['noise'],scope=r['scope'],
                            alarm=int(r['alarm']),submitted=len(bars),exact=exact,top_hit=int(r['top_hit']),
                            weak=int(np.max(abs(truth))<.01),true_increment_mm=b,true_total_mm=norm(h+truth),
                            inc_error_mm=e,total_error_mm=et,healthy_inc_error_mm=b,healthy_total_error_mm=bt,
                            better=int(better),worse=int(worse),right_better=int(better and exact),other_better=int(better and not exact)))
    assert skipped==38*450 and len(out)+skipped==src['n']
    table('transfer/graphs.csv',summ);table('transfer/cases.csv',out)
    z=pd.DataFrame(out)
    q=z.groupby(['pool','noise','scope','method','seed'])
    t=q[['alarm','exact','top_hit','weak','better','worse','right_better','other_better']].sum()
    t['n']=q.size();t['avg_inc_mm']=q.inc_error_mm.mean();t['avg_total_mm']=q.total_error_mm.mean()
    t['avg_healthy_inc_mm']=q.healthy_inc_error_mm.mean();t['avg_healthy_total_mm']=q.healthy_total_error_mm.mean()
    put('transfer/summary.csv',t.reset_index().to_csv(index=False,float_format='%.17g').encode('utf-8-sig'))
    v=dict(pins=pin,graphs=len(summ),direct=sum(q['n_direct'] for q in summ),
        max_err_mm=max(q['max_direct_err_mm'] for q in summ),scored=len(out),bias_skipped=skipped,
        outputs=code('transfer/graphs.csv transfer/summary.csv transfer/cases.csv transfer/restart.json'))
    dump('transfer/receipt.json',v)
    print(v['graphs'],v['direct'],v['scored'],skipped)
    return v
