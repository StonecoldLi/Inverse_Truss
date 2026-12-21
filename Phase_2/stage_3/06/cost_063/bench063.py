"""Run sequential; one cache per cell, deterministic interleaving within each graph."""
from kernels063 import *
import winreg,ctypes,platform,datetime,time,gc
proc=b.psutil.Process()
def clock_info():
    proc.cpu_affinity([2])
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as k:
        cpu=winreg.QueryValueEx(k,'ProcessorNameString')[0].strip()
    libs={}
    for dll in proc.memory_maps():
        if 'openblas' in dll.path.lower():
            lib=ctypes.CDLL(dll.path)
            fn=next(q for q in ['scipy_openblas_get_num_threads','scipy_openblas_get_num_threads64_'] if hasattr(lib,q))
            libs[Path(dll.path).name]=getattr(lib,fn)()
    assert len(libs)==2 and set(libs.values())=={1} and proc.cpu_affinity()==[2]
    return dict(cpu=cpu,ram_bytes=b.psutil.virtual_memory().total,platform=platform.platform(),python=platform.python_version(),
        numpy=np.__version__,scipy=b.scipy.__version__,gpu=False,precision='FP64',libraries=libs,
        threads={k:os.environ[k] for k in ['MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']},
        logical_cpu=proc.cpu_affinity(),timer=str(time.get_clock_info('perf_counter')),seed=11,
        LU='scipy.sparse.linalg.splu MMD_AT_PLUS_A SymmetricMode=True Equil=False diag_pivot_thresh=0',
        order='For each graph in input order, shuffle 32 cells separately for each first, warmup or measured sweep. PCG64 seed 6300+graph index.',
        clock='Immediately before static lookup through final u,N,R in host memory. CPU only. Excludes checksums, logging, process startup, writing outputs and cache disposal.',
        files={p:sha(P/p) for p in ['kernels063.py','bench063.py','inputs_gate.json','deploy.csv','prediction_checks.csv','accuracy/checks.json']})
def schedule(index):
    rng=np.random.default_rng(6300+index)
    cells=list(product(methods,works,routes,('cold','fixed')))
    for stage,count in [('first',1),('warmup',5),('timed',20)]:
        for rep in range(1,count+1):
            for pos,i in enumerate(rng.permutation(len(cells)),1):
                yield stage,rep,pos,cells[i]
def run_graph(index,expected):
    tag=tags[index]
    rows=[];caches={}
    start=tick()
    for stage,rep,pos,cell in schedule(index):
        m,work,route,mode=cell
        s=0 if m=='lu' else 11
        cache=None if mode=='cold' else caches.setdefault(cell,{})
        Y,d=request(tag,m,s,work,route,cache)
        # Only compare hashes after the timer stops. No response file opened.
        ref=expected[tag,m,work,route]
        assert all(b.digest(a)==ref[q+'_digest'] for q,a in zip(Q,Y,strict=True)),(tag,cell)
        assert d['hit']==int(stage!='first' and mode=='fixed')
        assert d['factorizations']==int(not d['hit'] and m=='lu')
        assert d['rhs']==int(ref['rhs']) and d['responses']==int(ref['responses'])
        rows.append(dict(tag=tag,method=m,seed=s,work=work,route=route,cache=mode,phase=stage,rep=rep,position=pos,
                         **d,identical=1,success=1))
    assert len(rows)==832 and len(caches)==16 and all(len(x)==1 for x in caches.values())
    b.table(P/f'logs/{tag}.csv',rows)
    print(datetime.datetime.now().isoformat(),tag,len(rows),'wall_s',round((tick()-start)/1e9,3),flush=True)
def main():
    gate()
    assert js(P/'accuracy/checks.json')['passed']
    meta=clock_info()
    for r in read(P/'deploy.csv'):
        assert sha(deploy(r['method'],r['seed']))==r['deploy_sha']
    expected={(r['tag'],r['method'],r['work'],r['route']):r for r in read(P/'prediction_checks.csv') if r['seed'] in ('0','11')}
    assert len(expected)==112
    dump(P/'device.json',meta)
    print(meta['cpu'],meta['libraries'],flush=True)
    for i,tag in enumerate(tags):
        if (P/f'logs/{tag}.csv').exists():continue
        gc.collect()
        run_graph(i,expected)
    assert clock_info()==meta
    print('All 7 graph logs present. Peak process working set MiB',proc.memory_info().peak_wset/2**20,flush=True)
if __name__=='__main__':main()

