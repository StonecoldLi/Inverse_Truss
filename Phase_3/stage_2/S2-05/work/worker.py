"""Unlabelled inference worker. No filesystem access after imports. One packet per request."""
import sys,os,io,time,json,math
import numpy as np,threadpoolctl,psutil
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
me=psutil.Process()
def snapshot():
    np.ones((2,2))@np.eye(2)
    a=threadpoolctl.threadpool_info()
    assert any(q['user_api']=='blas' for q in a) and all(q['num_threads']==1 for q in a)
    return a
before=snapshot()
def hook(event,args):
    if event in ('open','os.listdir','os.scandir','subprocess.Popen','socket.connect'):
        raise PermissionError(event)
def send(v):
    print(json.dumps(v,allow_nan=False,separators=(',',':')),flush=True)
def process(packet):
    if mode=='node':
        key=packet['layout'];v=np.asarray(packet['frames'],float);mask=np.asarray(packet['mask'],bool)
        a=time.perf_counter_ns()
        p=record(v,mask,matrices[key],cuts[key])
        b=time.perf_counter_ns()
        r=infer(p)
        c=time.perf_counter_ns()
        return [p,r,(b-a)/1e6,(c-b)/1e6]
    if mode=='local':
        p=packet['pre'];a=time.perf_counter_ns()
        r=infer(p,model,packet['lines'],packet['raw'])
        return [r,(time.perf_counter_ns()-a)/1e6]
    visible=np.asarray(packet['visible'],int)
    return _o_single(visible,packet['method'],np.asarray(packet['samples'],float),packet['cut'])
src=sys.stdin.buffer
init=json.loads(src.readline());mode=init['mode']
if mode!='optical':
    with np.load(io.BytesIO(src.read(init['bytes'])),allow_pickle=False) as f:
        model={k:f[k] for k in f.files}
# Initialize libraries, then forbid all file operations during the kernels.
sys.addaudithook(hook)
for name,text in init['kernels'].items():exec(compile(text,name,'exec'),globals())
if mode=='node':
    cuts=init['cuts']
    matrices={k:make(model,k) for k in cuts}
send(dict(ready=mode,before=before))
n=0
for raw in src:
    if raw==b'END\n':break
    send(process(json.loads(raw)))
    n+=1
    del raw
send(dict(packets=n,after=snapshot(),peak_mib=me.memory_info().peak_wset/2**20,io='denied after startup',mode=mode))
