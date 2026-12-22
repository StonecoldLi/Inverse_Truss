"""Strictly after the four submissions. Uses no raw observation, nominal template or model entry."""
from driver import *
import pandas as pd,numpy as np,collections,math
from scipy.stats import rankdata
from pathlib import Path
folder=Path('evaluation')
emitted={}
def emit(p,x,cols=None):
    x=pd.DataFrame(x,columns=cols) if not isinstance(x,pd.DataFrame) else x
    dest=folder/(p+'.csv')
    buf=x.to_csv(index=False,line_terminator='\n',float_format='%.17g').encode('utf-8-sig')
    put(dest,buf);emitted[p]=sha(dest)
def vec(x):return x.split('|') if x else []
def val(x):return float(x) if x not in ('',None) else None
def lock():
    files={}
    for k,n in [('single',17805),('learn',52572),('pair',64098),('bias',3375)]:
        s='pred/'+k
        a=obj(s+'.json');validate(a['source'])
        if 'model' in a:validate(a['model'])
        assert a['rows']==n and sha(s+'.csv')==a['sha']
        files[s+'.csv']=a['sha'];files[s+'.json']=sha(s+'.json')
    files.update(code('plan.md config.json run.py score_spec.md'))
    if not (folder/'submitted.json').exists():dump(folder/'submitted.json',dict(time=now(),files=files))
    assert obj(folder/'submitted.json')['files']==files
    return files
def assignment(p):
    q={k:p[k] for k in ('g','row','pool','kind','noise','role','member','member2','effect')}
    q.update(fold=int(p['fold']),d=float(p['d']),d2=float(p['d2']))
    g=q['g'];s=split[g];assert p['parent']==s['parent'] and p['fold']==s['fold']
    q.update(family=s['family'],scale=s['scale'],design=int(s['design']),stratum='S1-S3' if int(s['scale'][-1])<=3 else 'S4-S5',members=int(s['members']))
    kind=p['kind']
    scope='primary' if kind=='single' and q['d'] in (.1,.25) else 'strong' if kind=='single' and q['d'] in (.5,.8) else 'continuous' if kind=='single' else 'bias_'+p['effect'] if kind=='bias' else kind
    q.update(scope=scope,target=int(bool(p['member'])),reference=scope if kind=='bias' else 'nominal')
    return q
def assess(r,q,cut):
    score=float(r['score']);size=int(r['group_n'])
    ok=bool(int(r['tol_ok']))
    assert np.isfinite(score) and np.isfinite(cut)
    failed=int(r.get('converged')=='0')
    alarm=bool(score>cut and ok and not failed)
    top=vec(r['top']);one=r['first'];pf=vec(r.get('pair_first'));pr=list(map(float,vec(r.get('pair_rates'))))
    assert len(top)<=3 and len(set(top))==len(top) and (not one or (not pf and one==top[0]))
    assert len(pf)==len(pr) and len(pf) in (0,2)
    refusal=not failed and (size==0 or (alarm and (size>3 or not top)))
    shortlist=set(top) if alarm and not refusal else set()
    issue1=alarm and not refusal and size==1 and bool(one)
    issue2=alarm and not refusal and size==1 and bool(pf)
    offered={one:float(r['rate'])} if issue1 else dict(zip(pf,pr)) if issue2 else {}
    names=[q['member'],q['member2']]
    truth={a:d for a,d in zip(names,(q['d'],q['d2'])) if a}
    assert all(0.<=v<=.8 for v in offered.values())
    target=bool(truth);pair=len(truth)==2
    valid=target and truth.keys()==offered.keys()
    err=sum(abs(truth[i]-offered[i]) for i in truth)/len(truth) if valid else None
    l1=sum(abs(truth.get(i,0)-offered.get(i,0)) for i in sorted(truth.keys()|offered.keys()))
    screen=set(vec(r['screen']))
    n=int(r['candidates'])
    assert n==q['members'] or len(screen)==n and set(top)<=screen
    screened=n==q['members'] or truth.keys()<=screen
    # A 45-pair beam can touch both bars without trying the true unordered pair.
    pair_try=None
    if pair and r.get('pair_count') not in ('',None):
        candidate={frozenset(p.split(',')) for p in vec(r.get('pair_set'))}
        assert len(candidate)==int(r['pair_count'])<=45
        pair_try=int(frozenset(truth) in candidate)
    rank10=vec(r.get('rank10'))
    prob=val(r['prob'])
    return dict(**q,method=r['method'],seed=int(r['seed']),score=score,cut=cut,group_n=size,tol_ok=int(ok),
        top=r['top'],first=one,rate=val(r['rate']),pair_first=r.get('pair_first',''),pair_rates=r.get('pair_rates',''),
        n_screen=n,in_screen=int(screened) if target else None,rank10=int(truth.keys()<=set(rank10)) if target and 'rank10' in r and (rank10 or n==q['members']) else None,
        pair_tried=pair_try,pair_count=val(r.get('pair_count')),raw_top=int(target and truth.keys()<=set(top)),
        alarm=int(alarm),issued=int(issue1),pair_issued=int(issue2),refusal=int(refusal),failed=failed,
        top_hit=int(target and truth.keys()<=shortlist),hit=int(valid and not pair),pair_hit=int(valid and pair),
        valid=int(valid),error=err,l1=l1,recovered=len(shortlist & truth.keys()),extra=len(shortlist-truth.keys()),top_n=len(shortlist),
        prob=prob,brier=(prob-int(target))**2 if prob is not None and not pair and q['kind']!='bias' else None,
        clipped=val(r.get('clipped')),over=val(r.get('over')),ms=float(r['ms']),
        support_dof=r.get('x_dof',''),eta=val(r.get('eta')),joint_margin=val(r.get('second_gain')))
def analyze(files):
    # Only after the sha256 binding above may we access the truth map.
    truths={(r['g'],r['row']):assignment(r) for r in read(pin_a('private/cases.csv'))}
    assert len(truths)==6211
    for r in read(pin_a('checks/offline_only.csv')):
        q=truths[r['g'],r['row']]
        assert q['noise']==r['noise'] and q['member']==r['member']
        q['D0']=float(r['true_norm'])
    dev=[q for q in truths.values() if q['pool']=='dev' and q['noise']!='clean']
    assert len(dev)==2400
    for noise in ('main','fixed'):
        counts=collections.Counter((q['g'],q['role'],q['d']) for q in dev if q['noise']==noise and q['kind']=='single')
        assert len(counts)==360 and set(counts.values())=={2}
    thresholds=[];cal=[];out=[];controls=[]
    for name in ('single','learn','pair','bias'):
        block=collections.defaultdict(list)
        for r in read('pred/'+name+'.csv'):
            q=truths[r['g'],r['row']]
            assert q['pool'] in ('dev','held') or q['noise']=='clean'
            ef=int(r['eval_fold'])
            if q['noise']=='clean':
                if ef<0 or ef==q['fold']:
                    controls.append(dict(g=q['g'],row=q['row'],kind=q['kind'],method=r['method'],seed=r['seed'],
                        score=r['score'],group_n=r['group_n'],top=r['top'],first=r['first'],true=q['member'],d=q['d'],
                        listed=int(q['member'] in vec(r['top'])),unique=int(q['member']==r['first'])))
                continue
            assert q['fold']==ef or ef==-1 or (q['fold']==(ef+1)%3 and q['kind']=='healthy')
            block[r['method'],int(r['seed']),q['pool'],q['noise']].append((r,q))
        for (m,s,pool,noise),v in block.items():
            for f in range(3):
                records=[(r,q) for r,q in v if int(r['eval_fold']) in (-1,f)]
                healthy=[(r,q) for r,q in records if q['fold']==(f+1)%3 and q['scope']=='healthy']
                tests=[(r,q) for r,q in records if q['fold']==f]
                n=len(healthy)
                assert (n==120 if pool=='dev' else n in (32,36))
                assert {q['g'] for r,q in healthy}.isdisjoint({q['g'] for r,q in tests})
                rank=math.ceil(.95*(n+1));cut=sorted(float(r['score']) for r,q in healthy)[rank-1]
                vv=dict(method=m,seed=s,pool=pool,noise=noise,eval_fold=f,cal_fold=(f+1)%3,selection=(f+2)%3 if s else None)
                thresholds.append(dict(**vv,n=n,rank=rank,cut=cut,strict_above=sum(float(r['score'])>cut for r,q in healthy)))
                for r,q in healthy:cal.append(dict(**vv,g=q['g'],row=q['row'],score=r['score']))
                out.extend(assess(r,q,cut) for r,q in tests)
    z=pd.DataFrame(out)
    assert len(z)==(5+12+18)*3500+3*1100 and not z.duplicated(['g','row','method','seed']).any()
    assert len(controls)==35*61+3*25
    assert len(thresholds)==35*9+3*3
    assert len(z[z.pool=='dev'])==2400*35 and z[(z.pool=='dev')&(z.kind=='single')].D0.notna().all()
    emit('thresholds',thresholds);emit('calibration',cal);emit('cases',z);emit('controls',controls)
    emit('failures',z[z.failed==1])
    return z
def attach_base(z):
    t=pd.read_csv(pin_b('eval/cases.csv'),dtype={'g':str,'row':str,'first':str,'member':str,'member2':str,'top':str,'pair_first':str},
                  encoding='utf-8-sig',low_memory=False,float_precision='round_trip')
    t=t[t.method.isin(['A0','P10','Simple','A1','PairP','B','C10','Bplus'])&((t.method!='PairP')|(t.seed==11))].copy()
    t['reference']=np.where(t.kind=='bias',t.scope,'nominal');t['n_screen']=t.candidates
    t.loc[t.method!='A0',['prob','brier']]=np.nan
    t.loc[t.kind.isin(['bias','pair']),['prob','brier']]=np.nan
    t['pair_tried']=np.where((t.method=='PairP')&(t.scope=='pair'),t.in_screen,np.nan)
    check=['alarm','hit','pair_hit','top_hit','in_screen','l1','score','cut','pair_count']
    j=z[z.method=='JSimple_B'].set_index(['g','row']).sort_index()
    b=t[t.method=='PairP'].set_index(['g','row']).sort_index()
    assert j.index.equals(b.index)
    c=[]
    for k in check:
        delta=(j[k]-b[k]).abs()
        c.append(dict(field=k,n=delta.count(),max=delta.max(),over_tol=(delta>1e-7).sum()))
        assert delta.max()<1e-7,(k,c[-1])
    emit('pair_reproduction',c)
    z=z.copy();z['source']='new';t['source']='frozen'
    return pd.concat([z,t[[k for k in z if k in t]]],ignore_index=True,sort=False)
def summaries(allrows):
    base=['source','method','seed','pool','noise']
    damage=allrows[allrows.target==1];health=allrows[allrows.target==0]
    for out,cols in [('results',[]),('scale',['stratum']),('size',['scale']),('family',['family']),
                      ('graph',['g','family','scale','fold','design']),('by_rate',['d','role']),('exposure',['design'])]:
        rows=damage
        if out=='by_rate':rows=damage[damage.kind=='single']
        keys=base+['reference','scope']+cols
        g=rows.groupby(keys,dropna=False)
        cols_h=base+['reference']+([] if out=='by_rate' else cols)
        a=g[['alarm','hit','pair_hit','top_hit','raw_top','valid','issued','pair_issued','refusal','failed','extra','recovered']].sum()
        a['n']=g.size();a['graphs']=g.g.nunique();a['l1_mean']=g.l1.mean();a['l1_sum']=g.l1.sum();a['mae_hit']=g.error.mean()
        a['screen_recall']=g.in_screen.mean();a['in_screen']=g.in_screen.sum(min_count=1)
        a['rank10']=g.rank10.sum(min_count=1);a['true_pair_tried']=g.pair_tried.sum(min_count=1)
        a['mean_screen_size']=g.n_screen.mean();a['pair_count']=g.pair_count.sum(min_count=1);a['clipped']=g.clipped.sum(min_count=1)
        a['peak_over']=g.over.max();a['median_ms']=g.ms.median();a['p95_ms']=g.ms.quantile(.95)
        a['alarm_rate']=a.alarm/a.n;a['top_after_alarm']=a.top_hit/a.alarm.replace(0,np.nan)
        a['top_rate']=a.top_hit/a.n;a['first_rate']=(a.hit+a.pair_hit)/a.n
        a['brier_damage']=g.brier.mean()
        h=health.groupby(cols_h,dropna=False).agg(healthy_n=('row','size'),false_alarm=('alarm','sum'),healthy_fail=('failed','sum'),
            healthy_refusal=('refusal','sum'),healthy_ms=('ms','median'),healthy_p95=('ms',lambda c:c.quantile(.95)),
            brier_health=('brier','mean'),healthy_pair=('pair_issued','sum'))
        q=a.reset_index().merge(h.reset_index(),on=cols_h,how='left',validate='m:1')
        assert len(q)==len(a) and q.healthy_n.notna().all()
        q['false_rate']=q.false_alarm/q.healthy_n
        q['brier']=np.where(q.n==q.healthy_n,(q.brier_damage+q.brier_health)/2,np.nan)
        q['pair_recall']=np.where(q.scope=='pair',q.recovered/(2*q.n),np.nan)
        q['pair_extra_per_case']=np.where(q.scope=='pair',q.extra/q.n,np.nan)
        emit(out,q)
        if out=='results':
            h=q[(q.pool=='dev')&(q.scope=='primary')&(q.noise=='main')]
            assert set(h.n)=={360} and set(h.healthy_n)=={360}
            for name,data in [('main',h),('pairs',q[q.scope=='pair']),('bias',q[q.reference!='nominal']),
                              ('strong',q[(q.scope=='strong')&(q.pool=='dev')])]:
                emit(name,data)
            put('results.csv',(folder/'results.csv').read_bytes());put('failures.csv',(folder/'failures.csv').read_bytes())
def compare(t):
    basepairs=[('M3','A0'),('M3','P10'),('M3','U3'),('U3','UAll'),('Role3','M3'),('M10','P10'),
               ('R3','M3'),('R3','A0'),('R3','B'),('R3','RMask'),('R3','RShuffle'),('R10','M10'),('R10','P10'),
               ('R10','C10'),('B','A0'),('C10','B'),('C10','P10'),('P10','A0')]
    methods=['Simple','Profile','OMP10','OMP45','L1','ARD']
    basepairs+=[('J'+u+'_B','PairP') for u in methods]
    basepairs+=[('J'+u+'_'+k,'J'+u+'_B') for u in methods for k in ('N','A')]
    target=t[t.pool=='dev'].copy()
    target['key']=target.g+'_'+target.row
    result=[]
    for (noise,scope),frame0 in target.groupby(['noise','scope']):
        w=frame0.pivot(index=['g','key'],columns=['method','seed'],values=['alarm','top_hit','valid','pair_tried','l1'])
        seedmap={m:sorted(q.seed.unique()) for m,q in frame0.groupby('method')}
        assert len(w)==(120 if scope=='pair' else 360) and not w['alarm'].isna().any().any()
        for a,b in basepairs:
            sa,sb=seedmap[a],seedmap[b]
            seeds=sorted(set(sa+sb)) if len(sa)>1 and len(sb)>1 else sa if len(sa)>1 else sb if len(sb)>1 else [0]
            for metric in (['alarm'] if scope=='healthy' else (['top_hit','valid','alarm','l1','pair_tried'] if scope=='pair' else ['top_hit','valid','alarm','l1'])):
                diff=[]
                for seed in seeds:
                    left=sa[0] if len(sa)==1 else seed;right=sb[0] if len(sb)==1 else seed
                    val=(w[metric,a,left]-w[metric,b,right])
                    if val.isna().any():continue
                    diff.append((seed,val))
                if len(diff)>1:diff.append(('mean',sum(q[1] for q in diff)/len(diff)))
                if not diff:continue
                # For seed means count paired gains/losses within each seed first, then average.
                for seed,val in diff:
                    unit=1 if metric=='l1' else 100
                    def quant(a):
                        graph=a.groupby(level=0).mean().values
                        idx=np.random.default_rng(cfg['bootstrap_seed']).integers(0,len(graph),size=(cfg['bootstrap'],len(graph)))
                        avg=graph[idx].mean(1)*unit
                        return np.mean(graph)*unit,*np.quantile(avg,[.025,.975])
                    mean,lo,hi=quant(val)
                    gain=sum(val>0);loss=sum(val<0)
                    if seed=='mean':
                        gain=np.mean([sum(v>0) for _,v in diff[:-1]])
                        loss=np.mean([sum(v<0) for _,v in diff[:-1]])
                    result.append(dict(noise=noise,scope=scope,a=a,b=b,seed=seed,metric=metric,n=len(val),graphs=30,
                        higher=gain,lower=loss,estimate=mean,lo=lo,hi=hi,unit='L1' if metric=='l1' else 'pp'))
    emit('paired',result)
    emit('headlines',[r for r in result if r['metric']=='top_hit' and r['scope']=='primary' and r['noise']=='main'])
def extra(t):
    rows=[];cal=[]
    for (m,s,n,g),v in t[(t.pool=='dev')&t.scope.isin(['healthy','primary'])].groupby(['method','seed','noise','g']):
        vv=v.score.values;lab=v.target.values
        assert len(vv)==24 and sum(lab)==12
        auc=(sum(rankdata(vv)[lab>0])-78)/144.
        rows.append(dict(method=m,seed=s,noise=n,g=g,auc=auc,sd_healthy=v[v.target==0].score.std(),
                         avg_healthy=v[v.target==0].score.mean(),different_scores=v.score.nunique(),different_top=v.top.nunique()))
    emit('response',rows)
    for (m,noise),v in t[(t.pool=='dev')&t.prob.notna()].groupby(['method','noise']):
        for scope in ('primary','strong'):
            z=v[v.scope.isin([scope,'healthy'])]
            assert len(z)==720
            for b in range(10):
                p=z[np.minimum(9,np.floor(z.prob*10))==b]
                cal.append(dict(method=m,noise=noise,scope=scope,bin=b,n=len(p),pred=p.prob.mean(),observed=p.target.mean()))
    emit('reliability',cal)
    idx=t[t.g.isin(['25','41','45'])].copy()
    keys=[('25','6'),('41','18'),('45','65'),('25','22')]
    emit('counterexamples',idx[[k in keys for k in zip(idx.g,idx.row)]])
    r=[]
    for (m,s,n,scope),v in t[(t.pool=='dev')&(t.design==0)].groupby(['method','seed','noise','scope']):
        r.append(dict(method=m,seed=s,noise=n,scope=scope,ng=v.g.nunique(),n=len(v),top_hit=v.top_hit.sum(),alarm=v.alarm.sum(),hit=v.hit.sum(),failed=v.failed.sum()))
    emit('excluding_design',r)
def main():
    frozen=lock()
    z=analyze(frozen)
    t=attach_base(z)
    summaries(t);compare(t);extra(t)
    validate(frozen)
    report=dict(submitted=sha(folder/'submitted.json'),source=code('run.py score.py score_spec.md'),outputs=emitted,
                n=len(z),with_ref=len(t),fail=int(z.failed.sum()),refused=int(z.refusal.sum()))
    dump(folder/'receipt.json',report)
    print(report['n'],report['with_ref'],report['fail'],report['refused'])
    return {k:report[k] for k in ('n','with_ref','fail','refused')}
