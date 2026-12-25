"""Estimator: exact model binding, no project reads after imports, no case key or labels."""
import sys,os,hashlib,struct,json,time
from pathlib import Path
import numpy as np,psutil,threadpoolctl
W=Path(__file__).resolve().parent
sys.path[:0]=[str(W),str(W.parents[1]/'S2-01/work')]
import engine
import threshold as mc
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
def pools():
    np.eye(2)@np.eye(2)
    t=threadpoolctl.threadpool_info()
    assert all(v['num_threads']==1 for v in t)
    return t
before=pools()
def guard(ev,args):
    if ev=='open' and isinstance(args[0],(str,bytes,os.PathLike)):
        if Path(os.path.abspath(os.fsdecode(args[0]))).is_relative_to(W.parents[3]):
            raise PermissionError('no project files in estimator')
sys.addaudithook(guard)
def check():
    try:
        with open(W/'plan.md','rb'):raise AssertionError('file permission')
    except PermissionError as e:
        assert e.args==('no project files in estimator',)
        return True
ok=check()
def take(n):
    a=sys.stdin.buffer.read(n)
    if len(a)!=n:raise EOFError
    return a
def vector(shape):
    return np.frombuffer(take(8*int(np.prod(shape))),dtype='<f8').reshape(shape)
def configure():
    data=json.loads(take(struct.unpack('<I',take(4))[0]))
    noise=data.pop('noise')
    for k in ('ids','loads','channels'):data[k]=tuple(data[k])
    m,q=len(data['ids']),len(data['channels'])
    data.update(rho=vector((m,)),directions=vector((q,2)),cov=vector((q,)),T=vector((m,q)))
    scores=vector((9999,))
    started=time.perf_counter()
    model=engine.model(data,noise)
    cuts=mc.table(model,scores)
    return model,cuts,time.perf_counter()-started
def send(v):
    print(json.dumps(v,allow_nan=False,separators=(',',':')),flush=True)
def one(m,c):
    a=vector((m['q'],))
    t=time.perf_counter_ns()
    v=engine.fit_one(m,c,a)
    ms=(time.perf_counter_ns()-t)/1e6
    send([v,ms,hashlib.sha256(a.tobytes()).hexdigest()])
model=None
while True:
    op=take(1)
    if op==b'M':
        model=None
        model,cuts,sec=configure()
        send([model['model_id'],cuts['mc'],sec,check()])
    elif op==b'D':one(model,cuts)
    elif op==b'E':
        send(dict(version=engine.VERSION,base=mc.VERSION,before=before,after=pools(),real_open=ok and check(),
                  peak_mib=psutil.Process().memory_info().peak_wset/2**20))
        break
    else:raise ValueError('OP')
