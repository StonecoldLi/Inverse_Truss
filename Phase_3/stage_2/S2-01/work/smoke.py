"""Exercise cached routing on nominal inputs only, without generating another Monte Carlo trial."""
import sys,os,hashlib,json,csv,time
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[k]="1"
import numpy as np,threadpoolctl,psutil
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W))
import threshold as api,sources,reuse
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
root=W.parents[3]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
out=W/"reuse_test.json"
if out.exists():
    old=json.loads(out.read_bytes())
    assert all(sha(root/k)==v for k,v in old["inputs"].items())
    print("Cached checks intact.")
    sys.exit(0)
beg=time.perf_counter()
before=threadpoolctl.threadpool_info()
inputs={W/k for k in ("smoke.py","reuse.py","threshold.py","sources.py","cuts.csv","sources.csv")}
paths=[W.parents[2]/f"stage_1/T03-A/registry/{g}.npz" for g in (35,44)]
inputs.update(paths)
inputs.update(W/f"calibration/g{g}_{n}_{p}.npz" for g in (35,44) for n in ("main","fixed") for p in ("raw","proj"))
def guard(event,args):
    if event=="open" and isinstance(args[0],(bytes,str,os.PathLike)):
        path=Path(os.path.abspath(os.fsdecode(args[0])))
        if path.is_relative_to(root):
            write=bool(args[2]&(os.O_WRONLY|os.O_CREAT|os.O_RDWR|os.O_APPEND|os.O_TRUNC))
            if not (path==out if write else path in inputs):raise PermissionError(path)
sys.addaudithook(guard)
def hashes():return {p.relative_to(root).as_posix():sha(p) for p in sorted(inputs)}
access=hashes()
with (W/"sources.csv").open(encoding="utf-8") as f:
    history={r["path"]:r["sha256"] for r in csv.DictReader(f)}
tests=[]
for path in paths:
    assert sha(path)==history[path.relative_to(root).as_posix()]
    x=sources.read_registry(path)
    for n in ("main","fixed"):
        for p in ("raw","proj"):
            spec=sources.spec(x,"C2",n)
            model,cut=reuse.load_calibration(spec,n,p)
            zero=sources.one(model,np.zeros(model["q"]))
            r=api.infer(model,cut,zero)
            assert r["applicable"] and r["p_mc"]==1 and not r["alarm"] and not r["candidates"]
            assert api.infer(model,cut,dict(zero,reference=""))["failure"]=="REFERENCE"
            assert api.infer(model,cut,dict(zero,support="different"))["failure"]=="SUPPORT"
            assert api.infer(model,cut,dict(zero,valid=~zero["valid"]))["failure"]=="MISSING"
            assert api.apply(dict(spec,validated=False),cut,zero,n,p)["failure"]=="DOMAIN"
            # Non-diagonal demonstrator: positive definite rank-one shared component.
            v=np.sqrt(spec["cov"].diagonal())
            shifted=dict(spec,profile="declared",reference="shared",cov=spec["cov"]+.25*np.outer(v,v))
            other=api.prepare(shifted,"declared",p)
            err=np.max(abs(other["W"]@shifted["cov"]@other["W"].T-np.eye(other["dim"])))
            assert err<1e-10 and api.infer(other,cut,zero)["failure"]=="CUT_MISMATCH"
            assert reuse.current_case(shifted,zero,"declared",p)["failure"]=="NO_MATCH"
            tests.append(dict(g=path.stem,noise=n,projection=p,dim=model["dim"],cut=cut["mc"],
                              non_diagonal_error=err,zero_no_alarm=True,negative_checks=6))
after=threadpoolctl.threadpool_info()
assert all(v["num_threads"]==1 for v in before+after) and hashes()==access
status=dict(inputs=access,output="reuse_test.json",tests=tests,before=before,after=after,
            seconds=time.perf_counter()-beg,peak_MiB=psutil.Process().memory_info().peak_wset/2**20)
with out.open("x",encoding="utf-8") as f:json.dump(status,f,indent=2,ensure_ascii=False)
print(len(tests),"cached interfaces OK")
