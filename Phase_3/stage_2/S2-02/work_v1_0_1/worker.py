"""Isolated inference: no graph or case key, no history, one anonymous measurement at a time."""
import sys,os,struct,json,io,time,hashlib
from pathlib import Path
import numpy as np,psutil,threadpoolctl
HERE=Path(__file__).resolve().parent
W=HERE.parent/"work"
S=W.parents[1]/"S2-01/work"
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
sys.path[:0]=[str(W),str(S)]
import core
import threshold as mc
def pool():
    np.eye(2)@np.eye(2)
    t=threadpoolctl.threadpool_info()
    assert t and all(d["num_threads"]==1 for d in t)
    return t
before=pool()
def guard(event,args):
    if event=="open" and isinstance(args[0],(str,bytes,os.PathLike)):
        p=Path(os.path.abspath(os.fsdecode(args[0])))
        if p.is_relative_to(W.parents[3]):raise PermissionError("no project files inside estimator")
sys.addaudithook(guard)
def check_open():
    # A real, present, harmless file. Require denial specifically by this registered hook.
    try:
        with open(HERE/"plan.md","rb"):
            raise AssertionError("project file unexpectedly accessible")
    except PermissionError as exc:
        if exc.args!=("no project files inside estimator",):raise
        return True
at_start=check_open()
def send(data):
    print(json.dumps(data,allow_nan=False,separators=(",",":")),flush=True)
def take(n):
    b=sys.stdin.buffer.read(n)
    if len(b)!=n:raise EOFError
    return b
def load(b):
    with np.load(io.BytesIO(b),allow_pickle=False) as f:
        spec=json.loads(str(f["spec"]))
        for k in ("channels","ids","loads"):spec[k]=tuple(spec[k])
        for k in ("T","rho","directions","cov"):spec[k]=f[k]
        m=core.model(spec,str(f["method"]),f["roles"])
        cuts=core.bind(m,f["scores"])
    return m,cuts
def common(m):
    return dict(channels=m["channels"],loads=m["loads"],reference=m["reference"],
                support=m["support"],model_id=m["model_id"],valid=np.ones(m["q"],bool))
def predict(m,c,b):
    a=np.frombuffer(b,dtype="<f8")
    r=common(m)
    if m["method"]=="joint":
        assert a.size==2*m["q"]
        r.update(baseline=a[:m["q"]],current=a[m["q"]:])
    else:r["delta"]=a
    t=time.perf_counter_ns()
    out=core.infer(m,c,r)
    return out,(time.perf_counter_ns()-t)/1e6
def probe(m,c,b):
    # Check schema and same-call invariance. No joint fit or label material here.
    q=m["q"]
    a=np.frombuffer(b,dtype="<f8").reshape(2,q)
    r=dict(common(m),delta=a[1]-a[0])
    out=core.infer(m,c,r)
    rejected=[]
    for bad in (dict(r,case_id=1),dict(r,valid=np.zeros(q,bool)),dict(r,delta=a),
                dict(r,reference=""),dict(r,channels=m["channels"][::-1])):
        v=core.infer(m,c,bad)
        rejected.append(v["refusal"] and not v["applicable"] and not v["alarm"])
    # Anonymous pairs only. Interface validation with a stacked and an unlabelled invalid frame.
    for bad in (dict(common(m),baseline=a[0],current=a),dict(common(m),baseline=a[0],current=a[1],tag=0)):
        try:core.reduce_case(dict(m,method="joint"),bad)
        except mc.Invalid:rejected.append(True)
        else:rejected.append(False)
    blocked=check_open()
    return [hashlib.sha256(b).hexdigest(),hashlib.sha256(json.dumps(out,sort_keys=True).encode()).hexdigest(),
            all(rejected) and out["applicable"] and blocked,len(rejected)]
while True:
    op=take(1)
    if op==b"E":
        send(dict(before=before,after=pool(),peak_mib=psutil.Process().memory_info().peak_wset/2**20,
                  version=core.VERSION,base=mc.VERSION,open_start=at_start,open_end=check_open()))
        break
    if op==b"G":
        send({"blocked":check_open()})
    elif op==b"M":
        raw=take(struct.unpack("<I",take(4))[0])
        t=time.perf_counter()
        model,cuts=load(raw)
        send([model["model_id"],model["binding"],cuts["mc"],time.perf_counter()-t])
        del raw
    elif op==b"D":
        send(predict(model,cuts,take(model["q"]*(16 if model["method"]=="joint" else 8))))
    elif op==b"P":send(probe(model,cuts,take(16*model["q"])))
    else:raise ValueError("invalid message")
