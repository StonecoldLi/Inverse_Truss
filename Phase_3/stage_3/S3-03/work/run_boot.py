"""Historical sensitivity only. Both resamples share fixed layout pairs."""
from h4 import *
import uncertainty

def run():
    a=archive()
    h4p=json.loads(read(W/'h4_run.json','pins'))
    hst=json.loads(read(W/'history_run.json','pins'))
    cases,extra=restore(a)
    need(emit(cases)==read(W/'h4_check.csv','digests,errors',pin=h4p['sha256']['h4_check.csv']),'H4 check')
    graph=table(read(W/'risk_by_graph.csv','paired graph input',pin=hst['sha256']['risk_by_graph.csv']))
    trade=table(read(W/'tradeoff.csv','graph30, sample',pin=hst['sha256']['tradeoff.csv']))
    for path,fields,digest in [(C/'submission.npz','designs,modes,score,ids,point / B_cont',PIN),
         (C/'keys.npz','gs,truth',a['sim']['outputs']['keys.npz']),
         (R/'errors.npz','ref,err / B_cont',a['meta']['outputs']['errors.npz'])]:
        read(path,fields,'recalibration',pin=digest)
    results=uncertainty.run(ROOT,W,extra_h4=extra,graph_rows=graph)
    for name,rows in results.items():
        for r in rows:
            l,q,m=r['design'],r['q_pct'],r['metric']
            def at(k,wt='graph30'):
                return next(x for x in trade if x['design']==l and x['q_pct']==k and x['weight']==wt)
            if m=='H4_missing_if_released':
                need(r['estimate']==r['hi95']==0,'missing H4')
            if m=='R_mix_p1pct_um' and q=='0.5-4':
                expected=float(at('0.5')['R_1pct_minus4'])
                need(abs(r['estimate']-expected)<1e-10,'paired delta')
            if m=='D_right_count' and q=='4-0.5':
                need(r['estimate']==float(at('0.5','sample')['lost_correct']),'correct cost')
            if m=='pstar_vs_never':
                need(abs(r['estimate']-float(at(q)['p_star']))<1e-10,'crossing')
        print(name,len(rows),'complete',sum(r['valid']==r['reps'] for r in rows))
    return {name:emit(rows) for name,rows in results.items()}

if __name__=='__main__':
    make,before,t0=start_run(['run_boot.py','h4.py','uncertainty.py','recal_plan.md'])
    outputs=run()
    finish(make,'bootstrap',outputs,before,t0)
