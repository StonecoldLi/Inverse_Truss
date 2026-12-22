"""Measurement replication, separated from training, thresholds and the primary denominator."""
from driver import *
from core import *
from learner import weights
from residual import logits
import collections,pandas as pd
from scipy.special import logsumexp
pool=Path('sensitivity')
variants=[('A0',0),('P10',0),('U3',0),('M3',0),('R3',11),('R3',29),('R3',47)]
labels=[m if not s else m+'_'+str(s) for m,s in variants]
draws=cfg['independent_repeats']['draws']
def direct(y,t,a,rho,W):
    """The same monotone scores. The first three are the only submitted members; skip output formatting."""
    z=np.linalg.norm(y);tol=1e-7+1e-10*z;b=t@y
    c,d,g,u=project(a,b,rho);m=len(t)
    res=np.linalg.norm(y-c[:,None]*t,axis=1)
    idx=simple10(t,y,rho)
    out=[]
    for ids in (np.arange(m),idx):
        if len(ids):
            r=res[ids];ix,_=groups(-r,3,tol)
            out.append((max(0,z*z-minimum(r)**2),ids[ix],bool(z-minimum(r)>tol)))
        else:out.append((0.,ids,False))
    lu,lm=evidence(a,b,rho)
    features=feature(a,b,rho,lu,lm)
    for l in [lu,lm]+[logits(u,(features,lm)) for u in W]:
        ix,_=groups(l,3)
        out.append((logsumexp(l[ix])-np.log(m) if len(ix) else -1.e100,ix,bool(len(ix) and np.max(g)>1e-14)))
    return out
def minimum(a):return np.min(a)
def sources():
    assert draws==64
    receipt=obj('evaluation/receipt.json')
    validate({'evaluation/'+k+'.csv':v for k,v in receipt['outputs'].items() if k in ('cases','thresholds')})
    validate(obj('evaluation/submitted.json')['files'])
    gold={};cuts={}
    for path in [pin_b('eval/cases.csv'),'evaluation/cases.csv']:
        for r in read(path):
            key=r['method'],int(r['seed'])
            if key not in variants or r['pool']!='dev' or r['scope'] not in ('healthy','primary','strong'):continue
            assert (r['g'],int(r['row']),key) not in gold
            gold[r['g'],int(r['row']),key]=r
            assert cuts.setdefault((r['g'],r['noise'],key),float(r['cut']))==float(r['cut'])
    assert len(gold)==2160*len(variants)
    by=collections.defaultdict(list)
    for r in read(pin_a('private/cases.csv')):
        if r['pool']=='dev' and r['kind'] in ('healthy','single'):by[r['g']].append(r)
    assert len(by)==30
    return by,gold,cuts,weights()[0]
def write_array(p,arr):
    fp=io.BytesIO();np.save(fp,arr,allow_pickle=False)
    put(p,fp.getvalue())
def batch(f):
    ids,gold,cuts,models=sources();progress=[]
    for g,s in split.items():
        if s['role']!='dev' or int(s['fold'])!=f:continue
        start=clock()
        x=graph(g);v=load_y(g,x);rho=x['rho'];p=len(x['pick']);names=x['member_ids']
        W=[models[k,f] for k in cfg['seeds']]
        cache={'main':signal(x,np.sqrt(2)*x['sigma']),'fixed':signal(x,np.full(2,.01*np.sqrt(2)))}
        errors=0.;ver=0
        for r in ids[g]:
            j=int(r['row']);y,_=obs(v,j)
            resp=direct(y,*cache[r['noise']],rho,W)
            for k,(score,top,ok) in zip(variants,resp):
                q=gold[g,j,k]
                errors=max(errors,abs(score-float(q['score'])))
                assert ok==bool(int(q['tol_ok'])) and set(names[top])==set(q['top'].split('|') if q['top'] else []),(g,j,k)
                assert (ok and score>cuts[g,r['noise'],k])==bool(int(q['alarm'])),(g,j,k)
                ver+=1
        assert errors<1e-7 and ver==72*len(variants)
        selected=sorted(set(int(r['i']) for r in ids[g] if r['kind']=='single'))
        assert len(selected)==6
        # Independent baseline/current, shared within each member's four amplitudes and both noise definitions.
        rng=np.random.default_rng(np.random.SeedSequence([cfg['independent_repeats']['seed'],int(g)]))
        z=rng.standard_normal((draws,18,2,2*p));diff=(z[:,:,1]-z[:,:,0])/np.sqrt(2)
        noise_id=hashlib.sha256(z.tobytes()).hexdigest()
        records=[(-1,0.,j) for j in range(12)]+[(i,d,12+j) for d in (.1,.25,.5,.8) for j,i in enumerate(selected)]
        results=np.zeros((draws,2,36,len(variants),4),dtype=np.uint8)
        for r in range(draws):
            for n,noise in enumerate(['main','fixed']):
                t,a=cache[noise];ts=[cuts[g,noise,k] for k in variants]
                for j,(i,d,idx) in enumerate(records):
                    y=diff[r,idx] if i<0 else diff[r,idx]+t[i]*d/(1-d*rho[i])
                    ans=direct(y,t,a,rho,W)
                    for u,(score,top,ok) in enumerate(ans):
                        alarm=ok and score>ts[u]
                        hit=i>=0 and i in top
                        results[r,n,j,u]=[alarm,alarm and hit,hit,alarm and not len(top)]
        write_array(pool/(g+'.npy'),results)
        plan=[dict(g=g,slot=slot,member=names[i] if i>=0 else '',d=d,stream=idx) for slot,(i,d,idx) in enumerate(records)]
        table(pool/(g+'_keys.csv'),plan)
        progress.append(dict(g=g,fold=f,n_replay=ver,max_score_diff=errors,draws=draws,obs=results.shape[0]*72,seconds=clock()-start,
                             noise_sha256=noise_id,results_sha=sha(pool/(g+'.npy')),key_sha=sha(pool/(g+'_keys.csv'))))
        print(g,ver,round(progress[-1]['seconds'],2),flush=True)
    assert len(progress)==10
    table(pool/f'fold{f}.csv',progress)
    dump(pool/f'fold{f}.json',dict(hash=sha(pool/f'fold{f}.csv'),axes=['draw','noise: main|fixed','slot: 0 to 35','method','metric'],
                             methods=labels,metric=['alert','effective_top','raw_top','refused_if_alerted'],
                             pins=code('stress.py sensitivity_plan.md config.json core.py residual.py learner.py evaluation/receipt.json')))
    return dict(n_graph=len(progress),max_score_diff=max(q['max_score_diff'] for q in progress))
def aggregate():
    checks=[];raw=[]
    for f in range(3):
        rec=obj(pool/f'fold{f}.json');validate(rec['pins'])
        assert rec['hash']==sha(pool/f'fold{f}.csv')
        for q in read(pool/f'fold{f}.csv'):
            g=q['g'];p=pool/(g+'.npy');assert sha(p)==q['results_sha'] and sha(pool/(g+'_keys.csv'))==q['key_sha']
            a=np.load(p,allow_pickle=False)
            assert a.shape==(draws,2,36,7,4)
            checks.append(q);raw.append(a)
    assert len(set(q['noise_sha256'] for q in checks))==len(checks)==30
    a=np.stack(raw)
    cuts={'healthy':slice(0,12),'primary':slice(12,24),'strong':slice(24,36)}
    summary=[];paired=[];graphs=[];rows=[]
    rep=np.random.default_rng(cfg['bootstrap_seed']).integers(0,30,size=(2000,30))
    for n,noise in enumerate(['main','fixed']):
        for key,ix in cuts.items():
            b=a[:,:,n,ix,:,:]
            rate=b.mean(2);pooling=rate.mean(0)
            for j,name in enumerate(labels):
                ap=pooling[:,j,0];hit=pooling[:,j,1];rawtop=pooling[:,j,2]
                summary.append(dict(noise=noise,scope=key,method=name,graphs=30,rounds=draws,n_per_round=360,
                    mean_alarm=ap.mean(),mean_top=hit.mean() if key!='healthy' else '',mean_raw=rawtop.mean() if key!='healthy' else '',
                    mean_count=(ap if key=='healthy' else hit).mean()*360,
                    q025_count=np.quantile((ap if key=='healthy' else hit)*360,.025),q975_count=np.quantile((ap if key=='healthy' else hit)*360,.975),
                    alarm_mc_se=ap.std(ddof=1)/np.sqrt(draws),top_mc_se=hit.std(ddof=1)/np.sqrt(draws)))
                for z,q in enumerate(checks):
                    graphs.append(dict(g=q['g'],noise=noise,scope=key,method=name,n=12*draws,alarm=rate[z,:,j,0].mean(),top=rate[z,:,j,1].mean()))
                for r in range(draws):
                    rows.append(dict(noise=noise,scope=key,method=name,draw=r,n=360,alarm=round(360*ap[r]),top_hit=round(360*hit[r]),raw=round(360*rawtop[r])))
            for u,v in [('P10','A0'),('M3','A0'),('M3','P10'),('M3','U3'),('U3','A0')]+[(m,'M3') for m in labels[4:]]+[('R3_mean','M3'),('R3_mean','P10')]:
                for k in ([0] if key=='healthy' else [0,1]):
                    val=rate[...,k]
                    delta=100*((val[:,:,4:].mean(2) if u=='R3_mean' else val[:,:,labels.index(u)])-val[:,:,labels.index(v)])
                    per=delta.mean(1);ci=np.quantile(per[rep].mean(1),[.025,.975])
                    paired.append(dict(noise=noise,scope=key,a=u,b=v,metric=('alarm','effective_top')[k],mean_pp=per.mean(),
                                       lo=ci[0],hi=ci[1],mc_se_pp=delta.mean(0).std(ddof=1)/np.sqrt(draws),graphs=30))
    table(pool/'noise.csv',summary);table(pool/'draws.csv',rows);table(pool/'noise_paired.csv',paired);table(pool/'noise_graphs.csv',graphs)
    receipt=dict(n_draws=draws,observations=sum(int(q['obs']) for q in checks),
         matched=sum(int(q['n_replay']) for q in checks),worst=max(float(q['max_score_diff']) for q in checks),
         outputs=code('sensitivity/noise.csv sensitivity/draws.csv sensitivity/noise_paired.csv sensitivity/noise_graphs.csv'))
    dump(pool/'repeat.json',receipt)
    return receipt
def main():return batch(int(args[0])) if job=='stress' else aggregate()
