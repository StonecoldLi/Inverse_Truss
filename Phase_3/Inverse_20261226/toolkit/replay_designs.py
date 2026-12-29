"""Independent CPU replay of 618 from the distributed geometry and blank V/S/C masks.
No PyTorch, precomputed Green matrix, inverse labels, or historical project required.
"""
import argparse,os,time,json
from pathlib import Path
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1' if os.environ.get('INVERSE_WORKERS') else '3'
from cpu_trials import *
from inverse import Structure,read,csv_in,fingerprint,reading_count,save
from average_frames import write

def simulate(root,g,arms):
    base=root/'handoff'
    x=read(base/f'models/G{g}/model.json')
    s=Structure(x)
    configs={}
    for h in 'VSC':
        p=base/f'individual/G{g}/{h}'
        blank=csv_in(p/'readings_template.csv')
        check(all(not q['healthy'] and not q['current'] for q in blank),'blank template required')
        axes=[3*(int(q['id1'])-1)+'XYZ'.index(q['axis']) for q in blank]
        n=len(axes)//2
        check(len(axes)==n*2 and axes[:n]==axes[n:] and len(set(axes[:n]))==n,'mask')
        check(len(set(q['load'] for q in blank))==2,'two loads only')
        configs[h]=(blank,np.asarray(axes[:n]))
    union=np.unique(np.concatenate([x1 for b,x1 in configs.values()]))
    def stream(k,*extra):
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261226,618,k,g,*extra])))
    st,t,d=roster(s.role,(40000,30000,30000),stream)
    results=[]
    for h in arms:
        tic=time.time()
        blank,axes=configs[h]
        arch,_=s.channels([dict(q,healthy=0.,current=0.) for q in blank])
        cols=np.searchsorted(union,axes)
        a=submit(arch,sim(arch,t,d,stream(36),len(union),cols))
        action=issue(a,st==0)
        out=grade(action,st,t,.05/480)
        u=dict(g=g,arm=h,raw=reading_count(blank),fingerprint=fingerprint(x,blank),**out)
        results.append(u)
        print(f"G{g} {h}   fa={out['fa']}, hits={out['hits3']}, joint={out['joint']}   {time.time()-tic:.1f} s",flush=True)
    return results

def check_reference(root,out):
    # Access published results only after all submitted decisions.
    ref={(int(q['g']),q['arm']):q for q in csv_in(root/'handoff/individual_designs.csv')}
    ext=root/'runs/individual/by_graph.csv'
    counts={(int(q['g']),q['arm']):q for q in csv_in(ext)} if ext.is_file() else {}
    compare=[]
    for q in out:
        k=q['g'],q['arm']
        r=ref[k]
        diff={v:int(q[v])-int(r[v]) for v in ['raw','nh','nd','hits3','fa','joint']}
        if k in counts:
            for v in ['correct_strict','wrong_strict','health_strict']:
                diff[v]=int(q[v])-int(counts[k][v])
        mismatch=any(diff.values()) or q['fingerprint']!=r['fingerprint']
        err=max(abs(q[v]-float(r[v])) for v in ['threshold','write_threshold'])
        err_ci=max(abs(q[v]-float(r[v])) for v in ['alpha','R3','lo','hi','alo','ahi'])
        compare.append(dict(g=k[0],arm=k[1],max_threshold_error=err,max_metric_error=err_ci,
                     counts_and_inputs_equal=int(not mismatch),**{'delta_'+u:v for u,v in diff.items()}))
    return compare

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers',type=int,default=1,choices=(1,2,3),help='simultaneous structures')
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--graphs',nargs='+',default=['G100'],help='G25 G35 or all')
    p.add_argument('--arms',default='C',choices=('C','V','S','VSC'))
    p.add_argument('--dest',type=Path,required=True)
    a=p.parse_args()
    valid=[*range(25,55),*range(100,110)]
    graphs=valid if a.graphs==['all'] else [int(v.upper().removeprefix('G')) for v in a.graphs]
    check(len(graphs)==len(set(graphs)) and set(graphs)<=set(valid),'check graph list')
    a.dest.mkdir(parents=True,exist_ok=False)
    out=[]
    if a.workers==1:
        for g in graphs:
            rows=simulate(a.root,g,a.arms)
            out.extend(rows)
            save(a.dest/f'G{g}.json',rows)
    else:
        from concurrent.futures import ProcessPoolExecutor,as_completed
        os.environ['INVERSE_WORKERS']=str(a.workers)
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            futures={pool.submit(simulate,a.root,g,a.arms):g for g in graphs}
            for f in as_completed(futures):
                rows=f.result()
                out.extend(rows)
                save(a.dest/f'G{futures[f]}.json',rows)
        out.sort(key=lambda u:(graphs.index(u['g']),a.arms.index(u['arm'])))
    comp=check_reference(a.root,out)
    write(out,a.dest/'cpu.csv')
    write(comp,a.dest/'check.csv')
    sums=[]
    for h in a.arms:
        f=[v for v in out if v['arm']==h]
        sums.append(dict(arm=h,graphs=len(f),**{k:sum(v[k] for v in f) for k in
           ['raw','hits3','nd','fa','nh','joint','correct_strict','wrong_strict','health_strict']}))
    report=dict(arms=sums,unequal=sum(1-z['counts_and_inputs_equal'] for z in comp),
            max_threshold_error=max(z['max_threshold_error'] for z in comp),
            max_metric_error=max(z['max_metric_error'] for z in comp))
    save(a.dest/'summary.json',report)
    print(json.dumps(report,indent=2))
    if report['unequal'] or report['max_threshold_error']>1.e-5 or report['max_metric_error']>1.e-10:
        raise SystemExit('Differences from published result. See check.csv for details.')
if __name__=='__main__':main()

