"""Summarise the seven fixed graphs. Input rows are never resampled as new parents."""
from bench063 import schedule
from kernels063 import *
from collections import defaultdict
def average(rows,k):
    return float(np.mean([float(r[k]) for r in rows]))
def med(rows,k):
    return float(np.median([float(r[k]) for r in rows]))
def history():
    raw=read('energy_062/training_costs.csv')
    costs={}
    for m in methods:
        rows=[r for r in raw if r['stage']=='formal' and r['method']==m]
        if m=='lu':
            costs[m]=dict(method=m,jobs=0,training_sum_s=0.,validation_sum_s=0.,job_sum_s=0.,job_mean_s=0.,
                          pool_wall_s='',job11_s=0.,convert11_ms=0.)
            continue
        assert sorted(int(r['seed']) for r in rows)==list(seeds) and all(r['steps']=='20000' for r in rows)
        pool={'direct':'','hard':'hard_B/pool_b.json','potential':'energy_062/pool.json'}[m]
        costs[m]=dict(method=m,jobs=3,training_sum_s=3*average(rows,'train_s'),
            validation_sum_s=3*average(rows,'validation_s'),job_sum_s=3*average(rows,'fit_job_s'),
            job_mean_s=average(rows,'fit_job_s'),pool_wall_s=js(pool)['wall_s'] if pool else '',
            job11_s=float(next(r for r in rows if r['seed']=='11')['fit_job_s']),
            convert11_ms=float(next(r for r in read(P/'deploy.csv') if r['seed']=='11' and r['method']==m)['extract_write_ms']))
    return costs
def summaries():
    gate()
    assert js(P/'accuracy/checks.json')['passed']
    for name,digest in js(P/'device.json')['files'].items():
        assert sha(P/name)==digest
    scores={(r['tag'],r['method'],r['work'],r['route'],r['seed']):r for r in read(P/'accuracy/by_graph.csv')}
    costs=history()
    prep={r['tag']:float(r['total_ms']) for r in read(P/'input_prep.csv')}
    table(P/'training_ledger.csv',list(costs.values()))
    log=[];cells=defaultdict(list);summary=[];amort=[]
    for i,tag in enumerate(tags):
        for r,(stage,rep,pos,cell) in zip(read(P/f'logs/{tag}.csv'),schedule(i),strict=True):
            m,w,route,mode=cell
            assert (r['tag'],r['method'],r['work'],r['route'],r['cache'])==(tag,*cell)
            assert (r['phase'],int(r['rep']),int(r['position']))==(stage,rep,pos)
            flag=mode=='fixed' and stage!='first'
            assert int(r['hit'])==flag and int(r['factorizations'])==int(m=='lu' and not flag)
            assert int(r['solve_calls'])==(m=='lu') and int(r['infer_calls'])==(m!='lu')
            assert r['success']==r['identical']=='1' and r['seed']==('0' if m=='lu' else '11')
            n=1 if w=='c06' else 30
            assert int(r['rhs'])==(8 if route=='basis' else n) and int(r['responses'])==n
            for k in parts+['e2e','io','setup']:
                assert 0<=float(r[k+'_ms'])<np.inf
            for k,active in dict(geom_io=not flag,weights_io=m!='lu' and not flag,load_io=True,
                           factor=m=='lu' and not flag,transfer=False,graph=m!='lu' and not flag,
                           assembly=not flag,setup=not flag,solve=m=='lu',infer=m!='lu',
                           recovery=m!='direct',combine=route=='basis').items():
                assert (float(r[k+'_ms'])>0)==active,(tag,cell,k,r)
            assert float(r['e2e_ms'])+1e-9>=sum(float(r[k+'_ms']) for k in parts)
            log.append(r);cells[(tag,*cell)].append(r)
    assert len(log)==5824 and len(cells)==224
    for (tag,m,w,rt,cache),records in sorted(cells.items()):
        first=records[0]
        rows=[r for r in records if r['phase']=='timed']
        assert len(rows)==20 and first['phase']=='first'
        key=dict(tag=tag,method=m,seed=first['seed'],work=w,route=rt,cache=cache)
        n=int(first['responses'])
        anchor=scores[tag,m,w,rt,first['seed']]
        total=scores[tag,m,w,rt,'0' if m=='lu' else 'mean']
        assert int(anchor['common'])==n and total['common']==total['planned']==total['valid']
        times=[float(r['e2e_ms']) for r in rows]
        avg=float(np.mean(times))
        summary.append(dict(**key,rhs=first['rhs'],responses=n,first_ms=first['e2e_ms'],first_setup_ms=first['setup_ms'],
            first_factors=first['factorizations'],n=20,median_ms=np.median(times),p95_ms=np.quantile(times,.95),
            mean_ms=avg,median_ms_per_response=np.median(times)/n,
            measured_factorizations=sum(int(r['factorizations']) for r in rows),
            **{'mean_'+k+'_ms':average(rows,k+'_ms') for k in parts+['io','setup']},
            E_timed=anchor['E_mean'],E_all_seeds=total['E_mean'],common=total['common'],all_joint=total['all_joint']))
        for count in [1,20,1000,10000]:
            online=(float(first['e2e_ms'])+(count-1)*avg)/count
            train=costs[m]['job11_s']*1000/count
            amort.append(dict(**key,requests=count,responses_per_request=n,online_ms_per_request=online,
                         online_ms_per_response=online/n,setup_ms_per_request=(float(first['setup_ms'])+
                         (count-1)*average(rows,'setup_ms'))/count,
                         job11_ms_per_request=train,online_plus_job11_ms=online+train,
                         convert11_ms_per_request=costs[m]['convert11_ms']/count,staging_ms_per_request=prep[tag]/count))
    table('timing.csv',log)
    table(P/'timing_summary.csv',summary)
    table(P/'amortization.csv',amort)
    metrics=read(P/'accuracy/summary.csv')
    grid=[]
    for w,m,rt in product(works,methods,routes):
        score=next(r for r in metrics if (r['method'],r['work'],r['route'],r['seed'])==(m,w,rt,'0' if m=='lu' else 'mean'))
        a=dict(work=w,method=m,route=rt,parents=7)
        for mode in ['cold','fixed']:
            rows=[r for r in summary if (r['method'],r['work'],r['route'],r['cache'])==(m,w,rt,mode)]
            assert len(rows)==7
            for col in ('first_ms','median_ms','mean_ms','p95_ms','median_ms_per_response'):
                a[mode+'_'+col]=med(rows,col)
            a[mode+'_min_ms']=min(float(r['median_ms']) for r in rows)
            a[mode+'_max_ms']=max(float(r['median_ms']) for r in rows)
        a.update({k:score[k] for k in ('E_mean','u_mean','N_mean','R_mean','equil_mean','valid','common','all_joint')})
        grid.append(a)
    table(P/'cost_grid.csv',grid)
    print(len(summary),'cells',len(log),'calls',len(amort),'amortization rows')
if __name__=='__main__':summaries()

