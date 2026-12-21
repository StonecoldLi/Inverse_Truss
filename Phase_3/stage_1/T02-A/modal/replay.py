"""Run check.py without publishing to its original paths. Emit only JSON on stdout."""
import hashlib, json, os, sys, io, csv, ctypes, runpy
from pathlib import Path
D=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256((D/p).read_bytes()).hexdigest()
pins={r["file"]:r["sha256"] for r in csv.DictReader((D/"manifest.csv").read_text(encoding="utf-8-sig").splitlines())}
out={"replay_sha256":sha("replay.py"),"check_sha256":sha("check.py"),"command":"python -I -B replay.py"}
assert pins["check.py"]==out["check_sha256"]
module=runpy.run_path(str(D/"check.py"),run_name="numerical_check")
g=module["main"].__globals__
np=g["np"]
kernel=ctypes.WinDLL("kernel32.dll")
lookup=kernel.GetModuleHandleW
lookup.argtypes=[ctypes.c_wchar_p]
lookup.restype=ctypes.c_void_p
def read():
    pools=g["threadpoolctl"].threadpool_info()
    paths=[p.path for p in g["psutil"].Process().memory_maps() if any(z in p.path.lower() for z in ("iomp","mkl","openblas","gomp","vcomp","libomp"))]
    counts={}
    for dll,fn in (("mkl_rt.1.dll","MKL_Get_Max_Threads"),("libiomp5md.dll","omp_get_max_threads")):
        handle=lookup(dll)
        if handle:
            f=getattr(ctypes.CDLL(dll,handle=handle),fn)
            f.argtypes=[]; f.restype=ctypes.c_int
            counts[dll]=f()
        else:counts[dll]=None
    return dict(clock=g["stamp"](),pools=pools,maps=paths,direct=counts)
np.eye(260)@np.eye(260)
out["before"]=read()
module["main"]()
out["after"]=read()
for t in ("before","after"):
    x=out[t]["direct"]
    assert x["mkl_rt.1.dll"]==1 and x["libiomp5md.dll"] in (None,1)
assert not g["bad"]
out["run"]=g["run"]
out["confirmation"]={}
for path,items in (("states.csv","physical"),("derivatives.csv","derivatives"),("modes.csv","shapes"),
                   ("relative_flags.csv","strict"),("witness.csv","probes")):
    buf=io.StringIO(newline="")
    head=(D/path).read_bytes().split(b"\n",1)[0]+b"\n"
    csv.writer(buf).writerows(g[items])
    now=hashlib.sha256(head+buf.getvalue().encode("utf8")).hexdigest()
    out["confirmation"][path]={"observed":now,"original":pins[path],"same":now==pins[path]}
out["access"]=g["events"]
out["seconds"]=g["clock"]()-g["start"]
out["peak_B"]=g["psutil"].Process().memory_info().peak_wset
print(json.dumps(out,indent=2))
