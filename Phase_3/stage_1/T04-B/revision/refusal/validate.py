"""Internal reproduction using table joins, exact ranks and direct resampling."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
from scipy.stats import rankdata

def run(record):
    receipt=read(D/'results.json')
    assert receipt['scorer']==sha(D/'score.py') and receipt['cases']==sha(B/'cases.csv')
    assert receipt['submission']==sha(D/'submitted.json')
    assert read(D/'submitted.json')['sha256']==sha(D/'unlabelled.csv')
    for f,h in receipt['outputs'].items():assert sha(D/f)==h
    record['inputs']['results.json']=sha(D/'results.json')
    truth={key(r):r for r in source(B/'cases.csv')}
    assert len(truth)==7200
    groups={}
    def bands(t):
        yield t['scope']
        if t['scope'] in ('primary','strong'):yield 'd'+str(round(100*float(t['d'])))
    def ix(r):return r['condition'],r['policy'],r['band']
    inspected=set()
    for r in source(D/'decisions.csv'):
        z=key(r)
        assert (z,r['policy']) not in inspected
        inspected.add((z,r['policy']))
        t=truth[z]
        p='matched_' if r['policy']=='matched' else ''
        assert r['scope']==t['scope'] and r['alarm']==t[p+'alarm']
        accept=int(t[p+'issued']) and float(t['raw_in'])>.5
        assert int(r['issued'])==int(accept) and int(r['refusal'])+int(r['issued'])==int(r['alarm'])
        assert abs(float(r['q'])-float(t['raw_in']))<1e-12
        assert abs((float(r['energy'])-float(r['residual']))*2*int(t['points'])-float(t['score']))<1e-7
        for k in ['top_hit','hit','wrong','recovered','extra','covered']:
            if r[k]=='':continue
            assert int(r['old_'+k])==int(t[p+k])
            assert int(r[k])==int(t[p+k])*int(accept)
        for b in bands(t):groups.setdefault((z[2],r['policy'],b),[]).append(r)
    assert len(inspected)==13200 and len(groups)==88
    count=0
    for r in source(D/'summary.csv'):
        q=groups[ix(r)]
        for k in ['issued','refusal','hit','top_hit','wrong','recovered','extra','covered']:
            if r[k]!='':assert sum(int(t[k]) for t in q)==int(r[k])
        assert sum(int(t['alarm']) for t in q)==int(r['alarms_after'])==int(r['alarms_before'])
        count+=1
    assert count==88
    draws=np.random.default_rng(11).integers(25,55,size=(2000,30))
    max_err=0
    n=0
    for r in source(D/'paired.csv'):
        q=groups[ix(r)]
        delta=np.zeros(55)
        k=r['metric']
        for t in q:delta[int(t['g'])]+=float(t[k])-float(t['old_'+k])
        lo,hi=np.quantile(delta[draws].sum(axis=1)/int(r['denom']),[.025,.975])
        max_err=max(max_err,abs(lo-float(r['lo'])),abs(hi-float(r['hi'])),abs(delta.sum()/int(r['denom'])-float(r['delta'])))
        n+=1
    assert max_err<1e-12 and n==638
    nc=0
    for r in source(D/'discrimination.csv'):
        local=groups['geo10','frozen',r['band']]
        if r['subset']=='alarm':local=[v for v in local if int(v['alarm'])]
        if r['event']=='biased_healthy':
            pos=[v for v in groups[r['condition'],r['policy'],'healthy'] if r['subset']=='all' or int(v['alarm'])]
            neg=local
        else:
            pos=[v for v in local if int(v[r['event']])]
            neg=[v for v in local if not int(v[r['event']])]
        metric=r['metric']
        direction=1 if r['positive_when']=='high' else -1
        a,b=len(pos),len(neg)
        assert (a,b)==(int(r['pos_n']),int(r['neg_n']))
        ranks=rankdata([float(v[metric])*direction for v in pos+neg])
        auc=(ranks[:a].sum()-a*(a+1)/2)/(a*b)
        assert abs(auc-float(r['auc']))<1e-12
        nc+=1
    assert nc==106
    doc=dict(cases=len(truth),decisions=len(inspected),summaries=count,paired=n,max_delta_error=max_err,rank_auc=nc,failures=0)
    save('verified.json',doc)
    return doc
protocol(run,'validate')
