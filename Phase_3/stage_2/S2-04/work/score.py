"""Separate post-submission scorer. Only this program instantiates H4."""
def compare(a,b,mm=False):
    if a=='' or b=='':return 'untested'
    eps=max(1.e-8,1.e-9*max(a,b)) if mm else 1.e-9
    return 'better' if a<b-eps else 'worse' if a>b+eps else 'same'
def main():
    assert g in G
    signed=get('seal',0,'fixed.json')
    fixed=obj(signed)['files']
    index=W/'submission_index.csv'
    assert len(rows(pin(index,obj(ticket('seal',0))['outputs'][key(index)])))==60
    local={}
    for stage in ['known','submit']:
        t=ticket(stage,g)
        r=obj(pin(t,fixed[key(t)]))
        for k,h in r['outputs'].items():
            assert h==fixed[k]
            pin(ROOT/k,h)
            local[k]=h
    x=arrays(folder('known',g)/'nominal.npz')
    lookup={str(member):i for i,member in enumerate(x['member_ids'])}
    meta={k:split[g][k] for k in ('family','scale','design','parent','p')}
    hold=module('held',pin(W/'held.py')).Hold(g,x)
    rec=[];changes=[];events=[];cost=[]
    def state(v):return tuple((lookup[k],d) for k,d in v.items())
    for stage,n in [('known',12),('submit',40)]:
        known=stage=='known'
        labels=rows(folder(stage,g)/'labels.csv')
        pools=rows(folder(stage,g)/'pools.csv')
        predictions=rows(folder(stage,g)/'submission.csv')
        trace=rows(folder(stage,g)/'traces.csv')
        stats=defaultdict(Counter)
        for t in trace:
            assert int(t['step'])<=5 and int(t['trials'])<=5 and 0<=float(t['after'])<=.8
            assert float(t['r_after'])<=float(t['r_before'])
            if t['status']=='accepted':assert float(t['r_after'])<float(t['r_before'])
            for step in (1,3,5):
                if int(t['step'])<=step:
                    a=stats[t['j'],t['branch']+str(step)]
                    a[t['status']]+=1
                    a['tries']+=int(t['trials'])
                    a['updates']+=1
                    a['clipped']+=int(t['clipped'])
                    a['backtracked']+=int(int(t['trials'])>1)
        for j in range(n):
            lab,pool=labels[j],pools[j]
            assert lab['j']==pool['j']==str(j)
            truth={lab['member'+s]:float(lab['d'+s]) for s in ('','2') if lab['member'+s]}
            true=state(truth)
            base=sum(truth.values())
            h0,p0=hold.errors(true,())
            single=len(truth)==1
            scope=lab['scope']
            alarm=bool(int(pool['gate'])) if not known else None
            cand=set(filter(None,pool['pool'].split('|')))
            assert len(cand)==int(pool['pool_n'])
            keyrow=dict(group=stage,g=g,j=j,row=lab['row'],scope=scope)
            common=dict(**keyrow,**meta,**{k:lab[k] for k in ('member','d','member2','d2','role','min_kN')},
                      weak=int(float(lab['min_kN'])<1) if single else '',pool=pool['pool'],pool_n=len(cand),
                      gate=pool['gate'],p_mc=pool['p_mc'],score=pool['score'],overflow=pool['overflow'],
                      in_pool=int(set(truth)<=cand) if truth and not known else '',
                      omitted=int(not set(truth)<=cand) if truth and not known else '',
                      L1_zero=base,H4_healthy=h0,H4p_healthy=p0)
            by={}
            for r in predictions[11*j:11*(j+1)]:
                assert r['j']==str(j)
                method=r['method'];first=r['member_hat']
                v={first:float(r['d_hat'])} if first else {}
                pre=set(filter(None,r['pre'].split('|')))
                issued=set(filter(None,r['issued'].split('|')))
                assert len(issued)<=3 and issued<=pre<=cand
                assert known or alarm or not issued
                assert not first or (int(r['tie_n'])==1 and first in issued)
                assert not (alarm and not issued and not int(r['refused']))
                correct=single and first in truth
                prehit=set(truth)<=pre
                hit=set(truth)<=issued
                loss=sum(abs(truth.get(i,0.)-v.get(i,0.)) for i in truth.keys()|v.keys())
                err,pe=hold.errors(true,state(v))
                coverage=int(bool(r['lo']) and float(r['lo'])<=truth[first]<=float(r['hi'])) if correct else ''
                loc=('given' if known else 'correct' if correct else 'one_of_two' if first and first in truth else
                     'wrong' if first else 'tied' if issued else 'refused' if alarm else 'no_alarm')
                a=stats[str(j),method]
                assert int(r['jac'])==a['updates'] and int(r['fe'])==a['tries']+len(cand) and a['clipped']==int(r['clips'])
                assert a['updates']<=5*len(cand) and a['tries']<=25*len(cand)
                assert int(r['stopped'])==sum(a[s] for s in ('boundary','converged','rejected','flat'))
                z=dict(**common,**{k:w for k,w in r.items() if k not in ('group','g','j')},
                     screen_ms=pool['screen_ms'],location=loc,published=int(bool(first)),missing=int(not first),
                     list_n=len(issued),extras=len(issued-set(truth)),false_list=int(bool(issued) and not issued.intersection(truth)),
                     wrong_first=int(bool(first) and first not in truth),pre_hit=int(prehit) if truth and not known else '',
                     top3=int(hit) if truth and not known else '',unique=int(correct) if truth and not known else '',
                     either=int(bool(issued.intersection(truth))) if len(truth)==2 else '',
                     rerank_miss=int(set(truth)<=cand and not prehit) if truth and not known else '',
                     gate_miss=int(prehit and not alarm) if truth and not known else '',
                     post_miss=int(prehit and alarm and not hit) if truth and not known else '',
                     abs_d_err=abs(truth[first]-v[first]) if correct else '',coverage=coverage,
                     interval_empty=int(bool(first) and not r['lo']),L1=loss,H4=err,H4p=pe,
                     accepted=a['accepted'],rejected=a['rejected'],flat=a['flat'],boundary=a['boundary'],
                     converged=a['converged'],backtracked=a['backtracked'],attempts=a['tries'])
                by[method]=z
                if truth and not known:assert sum(z[k] for k in ('omitted','rerank_miss','gate_miss','post_miss','top3'))==1
                if r['reason'] or int(r['failed']) or int(r['diverged']) or not cand or err=='':
                    events.append(dict(**keyrow,method=method,reason=r['reason'],failed=r['failed'],
                              diverged=r['diverged'],no_pool=int(not cand),unscored=int(err=='')))
            assert len(by)==11
            best=float(by['closed']['best_r'])
            for method,z in by.items():
                gap=float(z['best_r'])-best
                assert gap>=-1.e-7,(g,j,method,gap)
                z.update(gap=gap,same_precision=int(bool(cand) and gap<=1.e-6))
                rec.append(z)
                for ref in ('healthy','zero','physics1','physics5','closed'):
                    if ref==method:continue
                    a,b=(base,h0) if ref=='healthy' else (by[ref]['L1'],by[ref]['H4'])
                    l=compare(z['L1'],a)
                    f=compare(z['H4'],b,True)
                    changes.append(dict(**keyrow,method=method,reference=ref,location=z['location'],
                        list_hit=z['top3'],parameter=l,response=f,
                        delta_L1=z['L1']-a,delta_H4=z['H4']-b if f!='untested' else '',
                        ref_loc='none' if ref=='healthy' else by[ref]['location']))
            for branch in ('physics','0a-P','B11-S'):
                opts=[by['zero']]+[by[branch+str(u)] for u in (1,3,5)]
                winner=next((v for v in opts if v['same_precision']),None)
                charged=winner or opts[-1]
                cost.append(dict(**keyrow,branch=branch,attained=int(winner is not None),
                         first_checkpoint=winner['method'] if winner else '',fe=charged['fe'],jac=charged['jac'],
                         batches=charged['proxy_batches'],ms=charged['online_ms'],final_gap=opts[-1]['gap']))
    table('recovery.csv',rec)
    table('changes.csv',changes)
    table('cost.csv',cost)
    table('events.csv',events,'group g j row scope method reason failed diverged no_pool unscored'.split())
    table('H4.csv',[hold.checks])
    assert sha(signed)==inputs[key(signed)] and all(sha(ROOT/k)==h for k,h in local.items())
