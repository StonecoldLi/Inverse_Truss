"""Read-only v1.1 reproduction after the K3-03 registration. No new upstream output."""
import sys,os,subprocess,time
sys.dont_write_bytecode=True
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS','MKL_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[var]='1'
from versions import audit,read,V,D,ROOT,enc,check,sha,json
import psutil,threadpoolctl,numpy as np

def replay():
    t=time.perf_counter()
    # Run the archived modules only after verifying their original manifest and sources.
    pins,_=audit()
    sys.path.insert(0,str(V))
    import curves,evaluate
    np.eye(3)@np.ones(3)
    threadpoolctl.threadpool_info()
    pools=threadpoolctl.threadpool_info()
    check(pools and all(x['num_threads']==1 for x in pools),'thread count')
    raw=subprocess.check_output([sys.executable,'-B','-X','utf8',str(V/'interface_check.py')],cwd=V,timeout=900)
    packet=json.loads(raw)
    child=packet['receipt']
    check(child['pools_before']==child['pools_after'] and child['pools_unchanged'],'child pools')
    def match(name,blob):
        check(sha(blob)==pins[V][name],'numerical reproduction: '+name)
    match('probe_packet.json',enc(packet['result']))
    tests=json.loads(read(V/'probe_packet.json',pins[V]['probe_packet.json'],'frozen_probes'))
    IA=read(D.parent/'review/independent_audit.json',
        '2af3151cbf4ce8834551595983c109dac8ed57470d2742253a22a609f6726418','review_reference')
    moments,pairs=evaluate.adjudicate(tests,json.loads(IA)['part2_check2_and_leakage'])
    match('checks.json',enc(tests['checks']))
    for name,rows in [('moments',moments),('review_pairs',pairs),('probes',tests['cases'])]:
        match(name+'.csv',curves.emit(rows))
    figures=curves.build()
    check(set(figures)=={'risk_curve.csv','crossings.csv','curves.svg'},'curves')
    for name,data in figures.items(): match(name,data)
    check(pools==threadpoolctl.threadpool_info(),'threads changed')
    info=psutil.Process().memory_info()
    check(getattr(info,'peak_wset',info.rss)<4*2**30 and time.perf_counter()-t<900,'resources')
    print('PASS v1.1 read-only replay: 8 byte-identical numerical/figure outputs. No new review or confirmation.')
if __name__=='__main__': replay()
