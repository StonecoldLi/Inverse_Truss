"""Evaluate only frozen decisions. No inference, threshold fitting or selection."""
from freeze import verified,ANCHOR
from pilot import E,D,now,rel,check,sha,encode,csvbytes,keep,CREATE
import csv,json,math
from collections import defaultdict,Counter
from statistics import mean
import numpy as np

def main():
    log=[]
    rec=(E/'official_receipt.json').read_bytes()
    check(sha(rec)=='29bac94e5252fdb8817ba31ff862f6a549ab7e12e4a6ba7ee2ff1793c30fef57','decision receipt')
    pins=json.loads(rec)
    check(pins['prior']==ANCHOR,'chain')
    for name,h in pins['files'].items():
        check(sha((E/name).read_bytes())==h,'frozen '+name)
        log.append(dict(at=now(),role='grader',source=rel(E/name),sha256=h,fields='frozen input',decision='allow'))
    scores,roster=verified(log)
    def table(n):
        return list(csv.DictReader((E/n).read_text(encoding='utf-8-sig').splitlines()))
    cuts={(r['scope'],r['layout'],r['method']):r for r in table('thresholds.csv')}
    labels={r['token']:r for r in roster}
    methods='ABC'
    def output(name,rows):
        p=D/name
        h=keep(p,csvbytes(rows))
        log.append(dict(at=now(),role='grader',source=rel(p),sha256=h,fields='all rows',decision='allow'))
    groups=defaultdict(list)
    individual=[]
    seen=set()
    for line in (E/'official.jsonl').read_bytes().splitlines():
        d=json.loads(line)
        key,m,scope=d['token'],d['method'],d['scope']
        t=labels[key]
        pred=scores[key]['pred'][m]
        valid=(t['kind']!='cal' and d['layout']==t['layout'] and
               (scope=='dev30' and d['layout']!='xyz_all' or scope=='C1' and int(t['g'])<=34))
        check(valid and (key,m,scope) not in seen,'unexpected or duplicate key')
        seen.add((key,m,scope))
        n=int(t['M'])
        y,w=int(t['member']),d['write']
        check(0<=y<=n and (w is None or 1<=w<=n),'domain')
        true=float(t['d'])
        alarm=d['alarm']
        issued=d['issued']
        cut=float(cuts[scope,t['layout'],m]['tau'])
        check(d['status']=='ok' and d['score']==pred['score'] and d['cut']==cut and
              alarm==(pred['score']>cut) and d['pre']==pred['pre'] and
              issued==(d['pre'] if alarm else []) and len(issued)==len(set(issued))<=3,'gate')
        first=pred['leader'] if issued else None
        check(d['first']==first and w==(first if pred['point'] is not None else None)
              and d['d_hat']==(pred['point'] if w else 0.),'write')
        err=abs(d['d_hat']-true) if y and w==y else None
        loss=math.fsum(abs((true if i==y else 0.)-(d['d_hat'] if i==w else 0.)) for i in range(1,n+1))
        check(loss==(err if err is not None else true+d['d_hat']),'L1')
        row=dict(scope=scope,layout=t['layout'],method=m,token=key,pair=t['pair'],kind=t['kind'],g=int(t['g']),
                 fold=t['fold'],exposed=t['exposed'],M=n,truth=y,d_true=true,score=pred['score'],tau=cut,
                 alarm=int(alarm),pre_hit=int(y in pred['pre']) if y else None,
                 issued='|'.join(map(str,issued)),R3=int(y in issued) if y else None,
                 R1=int(y==first) if y else None,write=w,d_hat=d['d_hat'],abs_correct=err,L1=loss,status=d['status'])
        individual.append(row)
        groups[scope,t['layout'],m,t['kind']].append(row)
    check(len(seen)==1650,'missing test key')
    output('evaluation/scored.csv',individual)
    def count(rs,field):
        return sum(r[field] for r in rs)
    def bygraph(rs,field):
        z=defaultdict(list)
        for r in rs: z[r['g']].append(r[field])
        return mean(mean(v) for v in z.values())
    summary,pairs,graphs=[],[],[]
    for scope,layout,m in sorted(cuts):
        for kind in ('cont','disc'):
            h=groups[scope,layout,m,'health']
            ds=groups[scope,layout,m,kind]
            check((len(h),len(ds))==((90,40) if scope=='dev30' else (30,20)),'denominator')
            n=30 if scope=='dev30' else 10
            check(len(set(r['g'] for r in ds))==n,'missing graph')
            cross=Counter(f"{r['alarm']}{r['pre_hit']}" for r in ds)
            mae=[r['abs_correct'] for r in ds if r['abs_correct'] is not None]
            z=cuts[scope,layout,m]
            fp=count(h,'alarm')
            summary.append(dict(batch='interface_only',scope=scope,layout=layout,truth=kind,method=m,
                mothers=n,cal_n=z['n'],cal_rank=z['rank'],tau=z['tau'],equal=z['equal'],healthy=len(h),FP=fp,
                H_unknown=0,alpha=fp/len(h),H_write=sum(r['write'] is not None for r in h),H_L1=mean(r['L1'] for r in h),
                D=len(ds),D_alarm=count(ds,'alarm'),pre=count(ds,'pre_hit'),AP11=cross['11'],AP10=cross['10'],
                AP01=cross['01'],AP00=cross['00'],AP_unknown=0,hit=count(ds,'R3'),R3_sample=count(ds,'R3')/len(ds),
                R3_graph=bygraph(ds,'R3'),R3_given_alarm=count(ds,'R3')/count(ds,'alarm') if count(ds,'alarm') else None,
                first_hit=count(ds,'R1'),R1_graph=bygraph(ds,'R1'),right=len(mae),
                wrong=sum(r['write'] not in (None,r['truth']) for r in ds),not_written=sum(r['write'] is None for r in ds),
                cond_mae=mean(mae) if mae else None,D_L1=mean(r['L1'] for r in ds),D_graph_L1=bygraph(ds,'L1'),
                failed=0,over_budget=0,formal='not_run_K3-01_M2_M3'))
            for g in sorted(set(r['g'] for r in ds)):
                gd=[r for r in ds if r['g']==g]
                gh=[r for r in h if r['g']==g]
                graphs.append(dict(scope=scope,layout=layout,truth=kind,method=m,g=g,exposed=gd[0]['exposed'],
                    D=len(gd),hit=count(gd,'R3'),first=count(gd,'R1'),H=len(gh),FP=count(gh,'alarm'),
                    mean_L1=bygraph(gd,'L1')))
            if m=='A': continue
            prior='A' if m=='B' else 'B'
            prev={r['token']:r for r in groups[scope,layout,prior,kind]}
            for sub in (['all','exclude35_45','G35','G45','C1_mixed_cut'] if scope=='dev30' else ['all']):
                rels=[r for r in ds if sub=='all' or sub=='exclude35_45' and r['exposed']=='0' or
                      sub=='G'+str(r['g']) or sub=='C1_mixed_cut' and r['g']<=34]
                for event in ['R3','R1','pre_hit','alarm']:
                    x=[dict(g=r['g'],val=r[event]-prev[r['token']][event]) for r in rels]
                    gains=sum(r['val']==1 for r in x)
                    lost=sum(r['val']==-1 for r in x)
                    pairs.append(dict(scope=scope,layout=layout,truth=kind,contrast=m+'-'+prior,subset=sub,event=event,
                        n=len(x),gain=gains,lost=lost,same=len(x)-gains-lost,delta_sample=(gains-lost)/len(x),
                        delta_graph=bygraph(x,'val')))
    output('prior.csv',summary)
    output('evaluation/paired.csv',pairs)
    output('evaluation/by_graph.csv',graphs)
    # All likelihood comparisons and resource measurements precede evaluation.
    runtime=table('runtime.csv')
    offline=table('offline.csv')
    diagnostics=[]
    for o in offline:
        sel=[r for r in runtime if (r['g'],r['layout'])==(o['g'],o['layout'])]
        cs=[scores[r['token']]['checks'] for r in sel]
        row=dict(g=o['g'],layout=o['layout'],cases=len(sel),M=o['M'],zero=o['zero'],min_span=o['span_min'],
                 max_span=o['span_max'],input_ms_once=o['shared_load_ms'],T_ms=o['build_ms'],setup_ms=int(o['offline_ns'])/1e6,
                 process_peak_MiB=max(int(r['peak']) for r in sel)/2**20)
        for m in methods:
            a=[int(r[m])/1e6 for r in sel]
            row[m+'_median_ms'],row[m+'_p95_ms']=np.percentile(a,[50,95])
            if m!='C':
                row[m+'_max_abs_score']=max(c[m]['score_abs'] for c in cs)
                row[m+'_max_abs_d']=max(c[m]['d_abs'] for c in cs)
                row[m+'_mismatch']=sum(not c[m]['match'] for c in cs)
        row['C_list_changed']=sum(not c['C']['same'] for c in cs)
        for k in ['max_logw','max_ratio','max_d1','max_d2','delta_S']:
            row['C_'+k]=max(c['C'][k] for c in cs)
        for k in ['peak_left','peak_right','peak_inside']:
            row[k]=sum(c['C'][k] for c in cs)
        diagnostics.append(row)
    output('evaluation/timing_accuracy.csv',diagnostics)
    separations=[]
    for (scope,layout,m),r in cuts.items():
        if m!='C':continue
        test=[x for x in individual if x['scope']==scope and x['layout']==layout and x['method']==m]
        cap=max(x['checks']['C']['delta_S'] for x in scores.values())
        gap=min(abs(x['score']-x['tau']) for x in test)
        separations.append(dict(scope=scope,layout=layout,n=len(test),min_gap=gap,max_abs_score_change=cap,
            stable_by_order_statistic=gap>2*cap))
    output('evaluation/cut_stability.csv',separations)
    if CREATE:
        keep(E/'grading_access.csv',csvbytes(log))
    print('PASS',len(individual),'decisions,',len(summary),'pilot rows,',len(pairs),'paired events,',len(diagnostics),'graph-layout timings')
if __name__=='__main__':main()
