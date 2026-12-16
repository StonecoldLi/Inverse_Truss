"""Usage: python -B audit.py [--write]. No solver, training, or test inference."""
import argparse
import math
from engineering import engineering
from responses import SCALES, arm, responses
from sources import finish, group, mean, meta, records, report, require, same, table, unique
from tangents import fd_checks, main_bars, supplementary


def timing():
    out = []
    def add(source, tag, config, seed, n, cached, path, reps, ms, failed, fb=None, e=None, adjoint=None):
        out.append(dict(source=source, tag=tag, scale=tag.split('_')[2],
                        arm=arm(config) if config!='MAPDL' else 'MAPDL', method=config,
                        seed=seed, loads=n, cached=cached, path=path, reps=reps, mean_ms=ms, fb_ms=fb,
                        E=e, failed_rhs=failed, failed_adjoint_rhs=adjoint))

    # 03. Benchmark direct and basis passes separately. No new GPU time imputed for 1a or 1b.
    raw = [r for r in records('03/benchmark.csv') if int(r['rep'])>=0]
    key = ('tag','n','cached','mode','method')
    unique(raw,*key,'rep')
    src = unique(records('03/cost_summary.csv'),*key)
    for k,v in sorted(group(raw,*key).items()):
        tag,n,cached,mode,m = k
        ms = 1000*mean(r['total'] for r in v)
        same(ms,src.pop(k)['total_ms'],k)
        require(len(v)==20,'03 repeats')
        config,seed = ('LU','0') if m=='LU' else (m[:2]+'P_130',m.split('_')[-1])
        add('03_CPU',tag,config,seed,n,cached,mode,len(v),ms,None)
    require(not src,'03 CPU coverage')
    for s in SCALES:
        tag = 'dev_F1_'+s+'_01'
        data = records('03/timing/'+tag+'.csv')
        require(len(unique(data,'tag','rep','mode','seed')) == 640,'03 PCG repeats')
        for (mode,seed),v in sorted(group(data,'mode','seed').items()):
            if mode not in ('T20','eps6'):
                continue
            require(len(v)==20 and all(r['tag']==tag for r in v),'03 PCG scope')
            config = ('Classic_' if seed=='0' else 'Arm2_')+mode
            failed = sum(r['status']!='converged' for r in v) if mode=='eps6' else None
            add('03_CPU_PCG',tag,config,seed,1,False,'direct',len(v),1000*mean(r['total_s'] for r in v),failed)

    # 04. MAPDL's elapsed time includes input, licence and receipt. Its total_ms is blank by design.
    labels = dict(LU='LU', Classic='Classic_eps6', Arm2='Arm2_eps6',
                  gpu0a='0aP_130', gpu0b='0bP_130', MAPDL='MAPDL')
    times = records('04/tables/3-1.csv')
    require(len(unique(times,'tag','n','cached','method'))==88,'04 cost coverage')
    summary = {}
    for r in times:
        m = r['method']
        source = '04_cold' if m=='MAPDL' else ('04_GPU' if m.startswith('gpu') else '04_CPU')
        ms = 1000*float(r['sum_forward_s'])/int(r['reps'])
        same(ms, r['including_io_ms'] if m=='MAPDL' else r['total_ms'], (r['tag'],m,'time'))
        add(source,r['tag'],labels[m],r['seed'],r['n'],r['cached'],'direct',r['reps'],ms,
            r['failed_rhs'],r['forward_backward_ms'],r['E'],r['adjoint_failed_rhs'])
    ref = unique(records('04/tables/cost_totals.csv'),'method')
    for (m,),v in group(times,'method').items():
        a = dict(reps=sum(int(r['reps']) for r in v),rhs=sum(int(r['total_rhs']) for r in v),
                 failed=sum(int(r['failed_rhs']) for r in v),
                 sum_forward_s=math.fsum(float(r['sum_forward_s']) for r in v))
        for k,x in a.items():
            same(x,ref[m,][k], (m,k))
        summary[m] = a
    table('timing',out)
    return dict(table_3_1=summary,arm2_over_classic=summary['Arm2']['sum_forward_s']/summary['Classic']['sum_forward_s'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true', help='regenerate only the local CSV and JSON outputs')
    args = parser.parse_args()
    lock = meta('04/lock.json')
    require((len(set(lock['test'])),len(set(lock['C'])),len(set(lock['E'])))==(40,9,15)
            and set(lock['E'])<=set(lock['test']) and not set(lock['test']) & set(lock['C']), '04 population')
    result = dict(responses=responses(lock), all_bars=main_bars(lock), fd=fd_checks(lock),
                  supplementary=supplementary(lock),cost=timing())
    engineering()
    report('summary',result)
    finish(args.write)
    for k in ('responses','all_bars','fd'):
        print(k,result[k])


if __name__=='__main__':
    main()
