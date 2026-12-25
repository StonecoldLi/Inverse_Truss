"""One nominal layout at a time, one released observation per call. No evaluator imports."""
import time, sys, os, hashlib, traceback
from pathlib import Path
D = Path(__file__).resolve().parent
sys.path[:0] = [str(D), str(D.parent)]
import numpy as np
import psutil, threadpoolctl
from pipeio import send,receive
from scorer import Model
from integrals import evidence
from itertools import permutations
ORDERS = list(permutations(('B','C0','C2')))
import importlib.util

# The only imported historical function has no I/O. Source pinned against simulation.json.
p = D.parents[3]/'stage_2/S2-06/work/continuous/predictor.py'
if hashlib.sha256(p.read_bytes()).hexdigest()!='0fa8dca99d231c971ee278dab6ef825e4a4fa41c9dbe705e74c2527d83c44331':
    raise ValueError('historical predictor version')
spec = importlib.util.spec_from_file_location('archived_ab',p)
reference = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reference)
proc = psutil.Process()
np.ones((2,2))@np.ones((2,2))
def snapshot():
    # Fresh library enumeration, not a cached copy of the startup record.
    return threadpoolctl.threadpool_info()
def peak():
    n = proc.memory_info()
    return getattr(n,'peak_wset',n.rss)
peak()
deny = []
def guard(event,args):
    if event in ('open','os.listdir','os.scandir','os.system','subprocess.Popen','socket.connect','os.remove','os.rename'):
        deny.append([event,str(args[0])[:120]])
        raise PermissionError('no project or file access during inference: '+event)

def prepare(x):
    start = time.perf_counter_ns()
    if set(x)!={'T','rho','role'} or x['T'].shape[-1]!=2:
        raise ValueError('model fields')
    model = Model(x['T'],x['rho'],x['role'],sd=.00125)
    return model,dict(offline_ns=time.perf_counter_ns()-start,M=len(model.s),
        sigma_min=float(model.s.min()),sigma_max=float(model.s.max()),
        span_min=float(np.min((model.hi-model.lo)*model.s)),
        span_max=float(np.max((model.hi-model.lo)*model.s)),zero=int((model.s==0).sum()))

def compact(r):
    return {k:r[k] for k in ('score','pre','leader','point','log_norm')} | {'groups':r['groups'][:4]}

def cost(model,b,position,full):
    order = ORDERS[position % len(ORDERS)]
    elapsed = {'order':'/'.join(order)}
    for name in order:
        method,moments = name[0], name=='C2'
        t = time.perf_counter_ns()
        logz,m1,m2 = evidence(method,model.s,b,model.rho,return_moments=moments)
        elapsed[name] = time.perf_counter_ns()-t
        if not np.array_equal(logz+model.log_prior,full[method]):
            raise ArithmeticError('evidence changed with moment switch')
        if moments:
            if not (np.array_equal(m1,full['mean']) and np.array_equal(m2,full['second'])):
                raise ArithmeticError('moments changed')
        elif m1 is not None or m2 is not None:
            raise ArithmeticError('unexpected extra output')
        del logz,m1,m2
    return elapsed

def run_one(model,x,delta,position=0):
    # Same two-load observation and same sd for the previous and current interfaces.
    ref = reference.fit(delta[None,:,:],x['T'],None,x['rho'],x['role'],.00125,False)
    scores,times,checks,full = {},{},{},{}
    for j,method in enumerate('ABC'):
        t0 = time.perf_counter_ns()
        r = model.score(delta,method)
        times[method] = time.perf_counter_ns()-t0
        scores[method] = compact(r)
        full[method] = r['logw']
        if method in 'AB':
            v,ids,d = ref[j]
            v = float(v[0])
            old_pre = [int(i)+1 for i in ids[0] if i>=0]
            old_d = float(d[0])
            gap,dd = abs(r['score']-v), abs((r['point'] or 0.)-old_d)
            # Old code estimates the raw winner before truncation. Expose this comparison.
            ok = gap<=1e-7+1e-10*abs(v) and dd<=1e-9 and old_pre==r['pre']
            checks[method] = dict(score=v,pre=old_pre,point=old_d,score_abs=gap,d_abs=dd,match=ok)
        else:
            lo = model.score(delta,'C',order=16)
            diff = np.abs(lo['logw']-r['logw'])
            full['mean'],full['second'] = r['d_mean'],r['d_second']
            b = model.project(delta)
            a = model.s**2
            types = (b<=a*model.lo),(b>=a*model.hi)
            checks['C'] = dict(max_logw=float(diff.max()),
                max_ratio=float((diff/(1e-8+1e-11*np.abs(r['logw']-model.log_prior))).max()),
                max_d1=float(np.abs(lo['d_mean']-r['d_mean']).max()),
                max_d2=float(np.abs(lo['d_second']-r['d_second']).max()),
                delta_S=abs(lo['score']-r['score']),same=lo['pre']==r['pre'] and lo['leader']==r['leader'],
                peak_left=int((types[0]&(a>0)).sum()),peak_right=int((types[1]&(a>0)).sum()),
                peak_inside=int((~types[0]&~types[1]&(a>0)).sum()),zero=int((a==0).sum()))
    return dict(pred=scores,ns=times,checks=checks,cost=cost(model,b,position,full)),full

def main():
    inp,out = sys.stdin.buffer,sys.stdout.buffer
    # Warm numerical imports using virtual inputs before the no-open interval.
    warm = dict(T=np.ones((6,2,2))*.01,rho=np.ones(6)*.5,role=np.arange(6)%3)
    run_one(prepare(warm)[0],warm,np.zeros((2,2)))
    pools = snapshot()
    position = 0
    sys.addaudithook(guard)
    send(out,dict(pools=pools,peak=peak(),mode='stdin-only'))
    while True:
        cmd,arr,stamp = receive(inp)
        try:
            if cmd=='stop':
                end_pools = snapshot()
                send(out,dict(denied=deny,peak=peak(),pools=end_pools))
                return
            if cmd=='model':
                x = arr
                model,details = prepare(x)
                send(out,dict(**details,stamp=stamp,peak=peak()))
            elif cmd=='case' and set(arr)=={'delta'}:
                response,matrix = run_one(model,x,arr['delta'],position)
                position += 1
                if peak()>4*1024**3:
                    raise MemoryError('peak over budget')
                send(out,dict(**response,stamp=stamp,peak=peak()),**matrix)
                del response,matrix
            else:
                raise ValueError('unsupported field')
            del arr
        except Exception as exc:
            send(out,dict(error=repr(exc),denied=deny,stamp=stamp))
            return
if __name__=='__main__':
    main()
