"""Independent label-side checks. Never imported by the proposal processes."""
from collections import Counter
import math
def check(ctx):
    D,S,T,rows,job,table,receipt,save,issued,current=[ctx[k] for k in ('D','S','T','rows','job','table','receipt','save','issued','current')]
    full=job=='verify'
    data='features.csv' if full else 'main.csv'
    names=ctx['conditions'] if full else ['geo10']
    commit=receipt('features.json' if full else 'submitted.json',data)
    graph=list(rows(T/'split.csv'))
    assert graph==[r for r in rows(S/'T03-B/split.csv') if r['role']=='dev']
    assert len(graph)==len(set(r['parent'] for r in graph))==30
    by_g={r['g']:r for r in graph}
    key=lambda r:(r['condition'],r['g'],r['row'])
    def index(rs):
        out={}
        for r in rs:
            k=key(r)
            assert k not in out,k
            out[k]=r
        return out
    def chosen(name):
        return (r for r in rows(T/name) if r['condition'] in names and r['method']=='A0')
    orig=index(chosen('cases.csv'))
    pred=index(rows(D/data))
    assert len(pred)==1200*len(names) and orig.keys()==pred.keys()
    counts=Counter((c,g,r['scope']) for (c,g,j),r in orig.items())
    for c in names:
        for g in by_g:
            assert [counts[c,g,s] for s in ('healthy','primary','strong','pair')]==[12,12,12,4]
    diffs=[];err=Counter()
    def compare(k,name,x,b,numeric=False):
        ok=str(x)==b
        if numeric and x!='' and b!='':
            u=list(map(float,str(x).split('|')))
            v=list(map(float,b.split('|')))
            ok=len(u)==len(v) and all(math.isclose(i,j,abs_tol=1e-9,rel_tol=1e-10) for i,j in zip(u,v))
            err[name]=max(err[name],max(abs(i-j) for i,j in zip(u,v)))
        if not ok:diffs.append(dict(key=':'.join(k),field=name,now=x,old=b))
    cuts={};cutrows=[]
    for t in chosen('thresholds.csv'):
        c=t['condition'];f=int(t['fold']);cal=(f+1)%3
        h=[(g,j,float(r['score'])) for (z,g,j),r in pred.items() if z==c and int(by_g[g]['fold'])==cal and orig[z,g,j]['scope']=='healthy']
        ids=sorted(set(g for g,j,v in h))
        assert len(h)==120 and len(ids)==10
        cut=cuts[c,f]=sorted(v for g,j,v in h)[114]
        row=dict(condition=c,fold=f,cal_fold=cal,unused=(f+2)%3,n=120,rank=115,cut=cut,above=sum(v>cut for g,j,v in h),graphs='|'.join(ids),keys='|'.join(g+'r'+j for g,j,v in h))
        for name,val in row.items():compare((c,str(f)),name,val,t[name],name=='cut')
        cutrows.append(row)
    assert len(cutrows)==len(cuts)==3*len(names)
    totals=Counter();group={}
    for k,r in pred.items():
        current[:]=k
        c,g,j=k
        q=orig[k]
        graph=by_g[g]
        for name in ('fold','scale','family','design'):
            compare(k,name,graph[name],q[name])
        f=int(graph['fold'])
        assert int(r['candidates'])==int(graph['members'])
        for name in 'top first group_n tol_ok failed candidates'.split():
            compare(k,name,r[name],q[name])
        for name in 'rate amplitudes score lo hi prob quad_err'.split():
            compare(k,name,r[name],q[name],True)
        cut=cuts[c,f]
        above=float(r['score'])>cut
        failed=int(r['failed'])
        alarm=bool(above and int(r['tol_ok']) and not failed)
        n=int(r['group_n'])
        raw=set(r['top'].split('|')) if r['top'] else set()
        assert len(raw)<=3 and (len(raw)==0)==(r['logit_in']=='')
        refusal=not failed and (n==0 or (alarm and (n>3 or not raw)))
        show=raw if alarm and not refusal else set()
        issued_one=bool(show and n==1 and r['first'])
        truth={v for v in (q['member'],q['member2']) if v}
        vals=dict(above=above,alarm=alarm,refusal=refusal,issued=issued_one,raw_top=bool(truth and truth<=raw),
            top_hit=bool(truth and truth<=show),hit=bool(issued_one and {r['first']}==truth),failed=failed)
        compare(k,'cut',cut,q['cut'],True)
        ctr=group.setdefault((c,f,q['scope']),Counter())
        ctr['n']+=1
        for name,v in vals.items():
            compare(k,name,int(v),q[name])
            ctr[name]+=int(v)
            if c=='geo10':totals[q['scope'],name]+=int(v)
    a=[totals['healthy','alarm']]+[totals['primary',name] for name in ('alarm','raw_top','top_hit','hit')]
    label='verified' if full else 'baseline'
    table(label+'_failures.csv',diffs,'key field now old'.split())
    assert not diffs,(len(diffs),diffs[:5])
    assert a==[17,26,14,6,4],a
    table(label+'_cuts.csv',cutrows)
    table(label+'_by_fold.csv',[dict(condition=c,fold=f,scope=s,**v) for (c,f,s),v in sorted(group.items())])
    doc=dict(rows=len(pred),sha256=commit['sha256'],counts=a,graphs=30,thresholds=len(cuts),mismatches=len(diffs),max_abs_delta=dict(err),inputs=issued)
    save(label+'.json',doc)
    return {k:v for k,v in doc.items() if k!='inputs'}
