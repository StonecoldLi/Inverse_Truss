"""Post-submission only. Paired switches, retained alarms and diagnostic ranking."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *

draw=np.random.default_rng(11).integers(0,30,size=(2000,30))
weights=np.array([np.bincount(x,minlength=30) for x in draw],dtype=float)
bands=['healthy','primary','strong','d10','d25','d50','d80','pair']
policies=['frozen','matched']

def member_set(x):return set(x.split('|')) if x else set()
def in_band(t,b):
    return t['scope']==b or (b.startswith('d') and t['scope'] in ('primary','strong') and round(float(t['d'])*100)==int(b[1:]))
def ci(x):
    x=x[np.isfinite(x)]
    if not len(x):return '','',0
    lo,hi=np.percentile(x,[2.5,97.5])
    return lo,hi,len(x)
def ratio(a,b):return a/b if b else ''
def divide(x,y):return np.divide(x,y,out=np.full_like(x,np.nan),where=y>0)
def evaluate(t,v,policy):
    p='' if policy=='frozen' else 'matched_'
    def old(k):return int(t[p+k])
    def new(k):return int(v[p+k])
    alarm=old('alarm')
    assert alarm==new('alarm')==old('issued')==new('old_issued') and old('refusal')==new('old_refusal')==0
    assert abs(float(t['raw_in'])-float(v['q']))<1e-12
    assert new('issued')==int(alarm and float(t['raw_in'])>.5)
    assert new('refusal')+new('issued')==alarm and new('issued')<=old('issued')
    truth={k:float(v) for k,v in [(t['member'],t['d']),(t['member2'],t['d2'])] if k}
    final=member_set(v[p+'final_top'])
    first=v[p+'final_first']
    assert final==(member_set(t['top']) if new('issued') else set())
    assert first==(t['first'] if new('issued') else '')
    single=len(truth)==1
    correct=int(bool(first and {first}==truth.keys()))
    top=int(bool(truth and truth.keys()<=final))
    false=int(bool(first and first not in truth))
    covered=int(correct and float(t['lo'])<=truth[first]<=float(t['hi']))
    assert correct<=old('hit') and top<=old('top_hit') and false<=old('wrong')
    assert (correct,top,false)==tuple(old(k)*new('issued') for k in ['hit','top_hit','wrong'])
    estimates={first:float(t['rate'])} if first else {}
    l1=sum(abs(truth.get(k,0.)-estimates.get(k,0.)) for k in sorted(truth.keys()|estimates.keys()))
    assert l1==(float(t[p+'l1']) if new('issued') else sum(truth.values()))
    return dict(condition=t['condition'],g=int(t['g']),row=int(t['row']),policy=policy,scope=t['scope'],d=t['d'],alarm=alarm,
                old_issued=old('issued'),issued=new('issued'),refusal=new('refusal'),old_wrong=old('wrong'),wrong=false,
                old_top_hit=old('top_hit'),top_hit=top,old_hit=old('hit') if single else '',hit=correct if single else '',
                old_covered=old('covered') if single else '',covered=covered if single else '',
                old_recovered=old('recovered'),recovered=len(final&truth.keys()),old_extra=old('extra'),extra=len(final-truth.keys()),
                old_l1=float(t[p+'l1']),l1=l1,**{k:float(v[k]) for k in ('energy','r2','residual','entropy','gap14','q')})
def summarize(q,condition,policy,band,paired):
    h=band=='healthy'
    pair=band=='pair'
    graphs=np.asarray([r['g']-25 for r in q])
    n=len(q)
    assert n in (120,180,360) and all(np.bincount(graphs,minlength=30)==n//30)
    alarm=sum(r['alarm'] for r in q)
    out=dict(condition=condition,policy=policy,band=band,graphs=30,n=n,alarms_before=alarm,alarms_after=alarm,alarm_rate=alarm/n,
             refusal=sum(r['refusal'] for r in q),refusal_given_alarm=ratio(sum(r['refusal'] for r in q),alarm))
    for k in ['issued','wrong','top_hit','hit','covered','recovered','extra','l1']:
        valid=not ((k in ['hit','covered'] and (pair or h)) or (k in ['top_hit','recovered'] and h))
        if not valid:
            out['old_'+k]=out[k]=''
            continue
        a=np.array([r['old_'+k] for r in q])
        b=np.array([r[k] for r in q])
        out['old_'+k]=int(sum(a)) if k!='l1' else np.mean(a)
        out[k]=int(sum(b)) if k!='l1' else np.mean(b)
        diff=b-a
        if k!='l1':assert max(diff)<=0
        by_g=np.bincount(graphs,weights=diff,minlength=30)
        denom=n*(2 if pair and k=='recovered' else 1)
        lo,hi,valid=ci(weights@by_g/denom)
        paired.append(dict(condition=condition,policy=policy,band=band,metric=k,denom=denom,
                           before=sum(a)/denom,after=sum(b)/denom,increased=int((diff>0).sum()),decreased=int((diff<0).sum()),
                           delta=sum(diff)/denom,lo=lo,hi=hi,draws=valid))
    for v in ('old_',''):
        out[v+'top_given_alarm']=ratio(out[v+'top_hit'],alarm) if not h else ''
        out[v+'effective']=out[v+'top_hit']/n if not h else ''
        out[v+'coverage_given_hit']=ratio(out[v+'covered'],out[v+'hit']) if not (h or pair) else ''
    return out

def rank_comparison(pos,neg,metric,direction,meta):
    # Every pair of cases receives equal weight. The resampled graphs include their full case clusters.
    a=np.asarray([r[metric] for r in pos])
    b=np.asarray([r[metric] for r in neg])
    x=np.asarray([r['g']-25 for r in pos],dtype=int)
    y=np.asarray([r['g']-25 for r in neg],dtype=int)
    stats=dict(**meta,metric=metric,positive_when=direction,pos_n=len(pos),neg_n=len(neg),
               pos_g=len(set(x)),neg_g=len(set(y)),both_g=len(set(x)&set(y)))
    for values,pre in [(a,'pos_'),(b,'neg_')]:
        for f in [5,50,95]:stats[pre+'p'+str(f)]=np.percentile(values,f) if len(values) else ''
    if not len(a) or not len(b):return dict(**stats,auc='',lo='',hi='',draws=0,within_graph_auc='')
    cmp=(a[:,None]-b[None,:])*(1 if direction=='high' else -1)
    concordance=(cmp>0).astype(float)+.5*(cmp==0)
    count=np.outer(np.bincount(x,minlength=30),np.bincount(y,minlength=30))
    agree=np.bincount((30*x[:,None]+y[None,:]).ravel(),weights=concordance.ravel(),minlength=900).reshape(30,30)
    same=np.diag(count)>0
    def resample(z):return ((weights@z)*weights).sum(axis=1)
    lo,hi,num=ci(divide(resample(agree),resample(count)))
    auc=concordance.mean()
    within=(np.diag(agree)[same]/np.diag(count)[same]).mean() if same.any() else ''
    assert abs(auc-agree.sum()/count.sum())<1e-12 and 0<=auc<=1
    return dict(**stats,auc=auc,lo=lo,hi=hi,draws=num,within_graph_auc=within)

def run(record):
    doc=read(D/'submitted.json')
    assert doc['sha256']==sha(D/'unlabelled.csv') and doc['n']==7200
    for f in ['plan.md','common.py','submit.py']:assert sha(D/f)==doc['inputs'][f]
    record['inputs'].update(submitted=sha(D/'submitted.json'),unlabelled=doc['sha256'])
    raw={key(r):r for r in source(D/'unlabelled.csv')}
    truth={key(r):r for r in source(B/'cases.csv')}
    assert raw.keys()==truth.keys() and len(raw)==7200
    summary=[];paired=[];ranking=[];detail=[];by_group={}
    for c in conditions:
        for policy in policies:
            if c=='geo10' and policy=='matched':
                for idx in raw:
                    if idx[2]=='geo10':
                        assert all(raw[idx][k]==raw[idx]['matched_'+k] for k in ['alarm','issued','refusal','final_top','final_first'])
                continue
            batch=[]
            for idx,r in raw.items():
                if idx[2]!=c:continue
                record['current_key']=idx
                batch.append(evaluate(truth[idx],r,policy))
            assert len(batch)==1200
            detail+=batch
            for band in bands:
                q=[r for r in batch if in_band(r,band)]
                by_group[c,policy,band]=q
                summary.append(summarize(q,c,policy,band,paired))
    for band in ['primary','strong']:
        local=by_group['geo10','frozen',band]
        flagged=[r for r in local if r['alarm']]
        for field in ['old_hit','old_top_hit']:
            meta=dict(event=field,band=band,condition='geo10',subset='alarm',policy='frozen')
            for k,s in [('q','high'),('gap14','high'),('entropy','low'),('r2','high')]:
                ranking.append(rank_comparison([r for r in flagged if r[field]],[r for r in flagged if not r[field]],k,s,meta))
        for c in conditions[1:]:
            for policy,subset in [('frozen','all'),('frozen','alarm'),('matched','alarm')]:
                biased=by_group[c,policy,'healthy']
                lhs=biased if subset=='all' else [r for r in biased if r['alarm']]
                rhs=local if subset=='all' else flagged
                meta=dict(event='biased_healthy',band=band,condition=c,subset=subset,policy=policy)
                for k,s in [('energy','high'),('residual','high'),('r2','low')]:
                    ranking.append(rank_comparison(lhs,rhs,k,s,meta))
    assert len(detail)==13200 and len(summary)==88 and len(ranking)==106
    outputs={k:table(k,vals) for k,vals in [('decisions.csv',detail),('summary.csv',summary),('paired.csv',paired),('discrimination.csv',ranking)]}
    save('results.json',dict(submission=sha(D/'submitted.json'),scorer=sha(D/'score.py'),
                             cases=sha(B/'cases.csv'),outputs=outputs,arms=len(summary),ranking=len(ranking),paired=len(paired)))
    return dict(arms=len(summary),ranking=len(ranking),paired=len(paired),records=len(detail))
protocol(run,'score')
