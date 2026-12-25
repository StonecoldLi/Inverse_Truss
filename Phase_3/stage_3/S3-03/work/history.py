"""Compare displayed pilot first. Evaluate equal-weight graphs only after reconciliation."""
from metrics import *

def source_check(a,pooled):
    pilot=table(read(V/'selective_updating_pareto.csv','all 14',pin=PILOT))
    overall=table(read(C/'overall.csv','B_cont',pin=a['meta']['inputs'][key(C/'overall.csv')]))
    need(len(pilot)==14,'pilot rows')
    log=[]
    def check(src,row,fields,exact=False):
        diffs={k:abs(v-float(row[k])) for k,v in fields.items()}
        for k,d in diffs.items():
            need(d==0 if exact or isinstance(fields[k],int) else
                 d<=max(abs(fields[k])*1.e-11,1.e-22),str((src,k,d,fields[k])))
        log.append(dict(source=src,design=row['design'],row_key=row.get('alpha_upd_nom_pct',
                   row.get('g',row.get('bucket','B_cont'))),n_checked=len(fields),
                   max_abs_diff=max(diffs.values()),precision='display' if exact else 'native',status='PASS'))
    def one(rows,**kw):
        pick=[r for r in rows if all(r[k]==v for k,v in kw.items())]
        need(len(pick)==1,'reference row '+str(kw))
        return pick[0]
    for j,l in enumerate(LAYOUTS):
        for k,q in enumerate(QS[:-1]):
            x=compare(pooled[l,q],pooled[l,'4'])
            f=dict(tau_upd=round(float(a['tau'][j,k]),6),test_H_upd_pct=round(x['H_write_rate']*100,4),
                test_D_upd_pct=round(x['D_write_rate']*100,4),D_wrong_upd=x['D_wrong'],D_right_upd=x['D_right'],
                Ed_damaged=round(x['L1_D'],6),Ed_healthy=round(x['L1_H'],6),
                H4_damaged_um=round(x['H4_D'],6),H4_healthy_um=round(x['H4_H'],6),
                p_star_H4_pct=round(100*x['p_star'],4),
                mixed_H4_1pct_vs_orig_pct=round((mix(x,1)/(.01*x['H4_ref'])-1)*100,3))
            check('ver_2/selective_updating_pareto.csv',one(pilot,design=l,
                  alpha_upd_nom_pct=str(float(q))),f,True)
        x=pooled[l,'4']
        check('continuous/overall.csv',one(overall,design=l,mode='B_cont'),
            dict(cut=a['tau'][j,0],h=N,n=N,fp=x['H_alarm'],fp_rate=x['H_alarm_rate'],
            healthy_publish=x['H_write'],pre=x['D_pre'],alarm=x['D_alarm'],refuse=0,hit=x['D_R3'],
            hit_rate=x['D_R3_rate'],unique=x['D_R1'],pub=x['D_write'],missed=x['D_nowrite'],
            wrong_first=x['D_wrong'],wrong_list=x['D_wrong_slots'],loss=mean(a['d'][N:]),
            l1=x['L1_D'],mae=x['MAE_correct']))
    return log,check,one

def graph_check(a,graph,scope,check,one):
    def source(n):
        return table(read(R/n,'B_cont',pin=a['meta']['outputs'][n]))
    by,avg=source('by_graph.csv'),source('structure_avg.csv')
    for l in LAYOUTS:
        def same(x):
            return dict(r=x['flex_D'],ref=x['H4_ref'],H4=x['H4_D'],Ed=x['L1_D'],health_H4=x['H4_H'],
                        health_flex=x['flex_H'],health_Ed=x['L1_H'])
        for g in a['graph']:
            x=graph[l,'4',g]
            src=one(by,design=l,mode='B_cont',g=str(g))
            need(src['family']==a['graph'][g]['family'] and src['scale']==a['graph'][g]['scale'],'graph mapping')
            check('restoration/by_graph.csv',src,dict(n=x['nD'],nH=x['nH'],pub=x['D_write'],
                right=x['D_right'],wrong=x['D_wrong'],absent=x['D_nowrite'],gain=x['D_gain_tol'],
                tie=x['D_equal']+x['D_near_nonzero'],worse=x['D_worse_tol'],H4_95=x['D_H4_p95'],
                health_fp=x['H_write'],**same(x)))
        for tag,idx in scope.items():
            if tag=='exposed': continue
            u=[graph[l,'4',g] for g in idx]
            rr=[x['flex_D'] for x in u]
            check('restoration/structure_avg.csv',one(avg,design=l,mode='B_cont',bucket=tag),
                  dict(count=len(u),graphs_r_lt1=sum(int(v<1) for v in rr),
                   graphs_H4_down=sum(int(x['H4_D']<x['H4_ref']) for x in u),r_min=min(rr),
                   r_max=max(rr),**same(aggregate(u))))

def replay(a):
    T=io.StringIO(newline='')
    writer=csv.writer(T,lineterminator='\n')
    pooled={};cases={}; tail=[];graph={}
    hs=np.arange(N);ds=hs+N
    groups=sorted(a['graph'])
    by={g:(hs[a['g'][:N]==g],ds[a['g'][N:]==g]) for g in groups}
    for j,l in enumerate(LAYOUTS):
        b=classify(a,j)
        action_rows(a,j,b,writer)
        for k,q in enumerate(QS):
            y=result(a,j,k,b)
            pooled[l,q]=stats(hs,ds,b,y,a['err'][:,j])
            cases[l,q]=(j,b,y)
    log,check,one=source_check(a,pooled)
    print('PASS displayed 14 rows, original B counts and sample means',flush=True)
    scope={'all':groups,'except_design':[g for g in groups if g not in (35,45)],'exposed':[35,45]}
    for f in ('C1','C2','F1'):
        scope[f]=[g for g in groups if a['graph'][g]['family']==f]
    for (l,q),(j,b,y) in cases.items():
        for g,(h,t) in by.items():
            graph[l,q,g]=stats(h,t,b,y,a['err'][:,j])
        tail.extend(tails(a,j,QS.index(q),b,y))
    graph_check(a,graph,scope,check,one)
    print('PASS by_graph 60 and structure_avg 10 B_cont rows',flush=True)
    risk=[]; trade=[]; sub=[]
    for j,l in enumerate(LAYOUTS):
        for k,q in enumerate(QS):
            head=dict(design=l,q_pct=q,alarm_tau=a['tau'][j,0],update_tau=a['tau'][j,k] if k<7 else None)
            for g in groups:
                z=a['graph'][g]
                r=compare(graph[l,q,g],graph[l,'4',g])
                lo,hi=cp(r['H_write'],r['nH'])
                risk.append(dict(**head,g=g,family=z['family'],scale=z['scale'],fold=z['fold'],exposure=z['exposure'],
                    **r,H_write_cp_lo=lo,H_write_cp_hi=hi))
            x=pooled[l,q]
            lo,hi=cp(x['H_write'],N)
            trade.append(dict(**head,weight='sample',graphs=len(groups),**compare(x,pooled[l,'4']),
                          H_write_cp_lo=lo,H_write_cp_hi=hi))
            for tag,idx in scope.items():
                r=compare(aggregate([graph[l,q,g] for g in idx]),aggregate([graph[l,'4',g] for g in idx]))
                if tag=='all':
                    need(all(x[k]==r[k] for k in COUNTS),'graph counts')
                    trade.append(dict(**head,weight='graph30',graphs=len(groups),**r,H_write_cp_lo=None,H_write_cp_hi=None))
                else:
                    sub.append(dict(**head,scope=tag,graphs=len(idx),**r))
    need(len(trade)==32 and len(risk)==480 and len(log)==86,'grid')
    return {'actions.csv':T.getvalue().encode('utf-8-sig'),'tradeoff.csv':emit(trade),
            'by_scope.csv':emit(sub),'risk_by_graph.csv':emit(risk),'tails.csv':emit(tail),'reconciliation.csv':emit(log)}
if __name__=='__main__':
    make,before,t0=start_run(['metrics.py','history.py'])
    outputs=replay(archive())
    finish(make,'history',outputs,before,t0)
