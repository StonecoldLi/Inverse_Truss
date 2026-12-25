"""Single-case worker. No project reads after importing the frozen inference code.
Protocol: trusted parent sends a nominal model+cuts, then one float64 vector per message.
No graph keys, case indices, deviation labels or evaluation fields are accepted.
"""
import os, sys, time, struct, io, json
from pathlib import Path
import numpy as np, psutil, threadpoolctl
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W))
import threshold as api
assert sys.flags.isolated and sys.dont_write_bytecode
def pools():
    np.eye(2) @ np.eye(2)
    libs=threadpoolctl.threadpool_info()
    assert libs and all(v["num_threads"]==1 for v in libs)
    return libs
before=pools()
def guard(event,args):
    if event=="open" and isinstance(args[0],(str,bytes,os.PathLike)):
        if Path(os.path.abspath(os.fsdecode(args[0]))).is_relative_to(W.parents[3]):
            raise PermissionError("worker has no project file access")
sys.addaudithook(guard)
def send(x):
    print(json.dumps(x,allow_nan=False,separators=(",",":")),flush=True)
def receive(n):
    v=sys.stdin.buffer.read(n)
    if len(v)!=n:raise EOFError
    return v
def predict(model,cuts,delta):
    obs={k:model[k] for k in ("channels","loads","support","reference","model_id")}
    obs.update(delta=delta,valid=np.ones(model["q"],bool))
    output={}
    for line in ("mc","union"):
        t=time.perf_counter_ns()
        r=api.infer(model,cuts,obs,line)
        output[line]=[r,(time.perf_counter_ns()-t)/1e6]
    return output
while True:
    flag=receive(1)
    if flag==b"E":
        send(dict(version=api.VERSION,before=before,after=pools(),peak_MiB=psutil.Process().memory_info().peak_wset/2**20))
        break
    if flag==b"M":
        data=receive(struct.unpack("<I",receive(4))[0])
        t=time.perf_counter()
        with np.load(io.BytesIO(data),allow_pickle=False) as f:
            spec=json.loads(str(f["spec"]))
            for key in ("ids","channels","loads"):spec[key]=tuple(spec[key])
            spec.update({k:f[k] for k in ("T","rho","directions","cov")})
            model=api.prepare(spec,str(f["noise"]),str(f["projection"]))
            cuts=api.table(model,f["scores"])
        send(dict(model_id=model["model_id"],mc=cuts["mc"],union=cuts["union"],prep_s=time.perf_counter()-t))
        del data,spec
    elif flag==b"D":
        send(predict(model,cuts,np.frombuffer(receive(8*model["q"]),dtype="<f8")))
    else:raise ValueError("unrecognized frame")
