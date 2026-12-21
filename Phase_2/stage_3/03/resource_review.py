"""Retrospective CPU measurement only. Each graph, arm and microbatch has a fresh process."""
from engine03 import *
import subprocess
from statistics import median

def probe(t, arm, micro):
    assert t in sample and arm in A and micro in (4,16)
    proc=psutil.Process()
    baseline=proc.memory_info()
    tic=now()
    x=dev.inputs(t,templates[:16])
    input_s=now()-tic
    F=x['F']
    tic=now()
    G=graph(x)
    W=init(3104,G,arm[1]=='1')
    setup_s=now()-tic

    def one():
        grad=[np.zeros_like(w) for w in W]
        times=np.zeros(3)
        for start in range(0,16,micro):
            f=F[start:start+micro]
            tic=now()
            pred=prediction(x,G,f,W)
            times[0]+=now()-tic
            assert all(np.isfinite(a).all() for a in pred)
            dummy={q:np.full(v.shape,b) for q,v,b in zip(Q,pred,[.001,1000.,1000.])}
            del pred
            tic=now()
            cache=stats(x,f,dummy,arm[1]=='1')
            times[1]+=now()-tic
            tic=now()
            val,part=loss(W,cache,np.arange(micro))
            for g,d in zip(grad,part):
                g+=d*(micro/16)
            times[2]+=now()-tic
            assert np.isfinite(val)
            del cache,part,dummy
        assert all(np.isfinite(g).all() for g in grad)
        return times

    one()
    runs=np.array([one() for _ in range(3)])
    peak=proc.memory_info().peak_wset
    return dict(tag=t,arm=arm,micro=micro,effective=16,chunks=16//micro,loads='C01-C16',
                device='CPU FP64',threads=1,warmup=1,repeats=3,synthetic=1,updates=0,process=proc.pid,
                input_s=input_s,setup_s=setup_s,forward_s=median(runs[:,0]),prepare_s=median(runs[:,1]),
                loss_gradient_s=median(runs[:,2]),base_rss_MiB=baseline.rss/2**20,
                pre_peak_MiB=baseline.peak_wset/2**20,peak_host_MiB=peak/2**20,
                increase_over_pre_peak_MiB=(peak-baseline.peak_wset)/2**20,vram='NA')

def main():
    assert sha('cost_probe.csv')==read('budget.json')['cost_sha']
    output=[]
    for t,a,m in product(sample,A,(16,4)):
        name=f'resource_rows/{t}_{a}_{m}.json'
        if not (R/name).exists():
            result=subprocess.run([sys.executable,'-B',str(R/'resource_review.py'),t,a,str(m)],
                check=True,cwd=R,stdout=subprocess.PIPE,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            dump(name,json.loads(result.stdout))
        rec=read(name)
        assert (t,a,m)==(rec['tag'],rec['arm'],rec['micro'])
        assert rec['updates']==0 and rec['peak_host_MiB']>=rec['pre_peak_MiB']
        output.append(rec)
        print(t,a,m,rec['peak_host_MiB'],flush=True)
    table('resource_review.csv',output)
if __name__=='__main__':
    if len(sys.argv)==4:print(json.dumps(probe(sys.argv[1],sys.argv[2],int(sys.argv[3]))))
    else:main()

