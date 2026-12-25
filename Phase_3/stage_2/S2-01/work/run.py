"""Run with python -I -B run.py <phase>. Each phase records project I/O, digests and resources."""
import os,sys,io,datetime,time,hashlib,csv,json,traceback,platform
from pathlib import Path
from collections import Counter
for k in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[k]="1"
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
import numpy as np, scipy, psutil, threadpoolctl
from scipy import sparse
from scipy.sparse.linalg import splu
W=Path(__file__).resolve().parent
BASE=W.parents[2]
OLD=BASE/"stage_1"
ROOT=BASE.parent
sys.path.insert(0,str(W))
mode=sys.argv[1]
phases=["pilot","cal","verify","submit","score","summary","check"]
assert mode in phases and len(sys.argv)==2
G=list(range(25,55))
REG=OLD/"T03-A"
OBS=OLD/"T04-A"
FRAME=OLD/"Stage1_Framework"
pins={REG:"b5501a6cf25b236f070a477e0958da184113a1d6b3c0cc369366c1e1f62c17e7",
      OBS:"ef03de4bef54572b68fa65ba665ca7415ceb3e7f9f5b4434ba538b90f1fe8cdf"}
start=time.perf_counter()
now=lambda:datetime.datetime.now().astimezone().isoformat()
log=W/"logs"/(mode+"_"+datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
log.mkdir(parents=True,exist_ok=False)
def key(p):return Path(p).relative_to(ROOT).as_posix()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def mem():return psutil.Process().memory_info().peak_wset/2**20
def threads():
    np.eye(3)@np.eye(3)
    lib=threadpoolctl.threadpool_info()
    assert lib and all(v["num_threads"]==1 for v in lib),lib
    return lib
info=dict(phase=mode,at=now(),cpu=platform.processor(),command=[sys.executable,"-I","-B",*sys.argv],
          python=sys.version,versions=dict(numpy=np.__version__,scipy=scipy.__version__,
          psutil=psutil.__version__,threadpoolctl=threadpoolctl.__version__),before=threads())
events=Counter()
allowed=set()
seen={}
written=set()
def guard(event,args):
    if event!="open" or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(ROOT):return
    wr=bool(args[2]&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
    ok=p.is_relative_to(W) or (p in allowed and not wr)
    events[(key(p),"w" if wr else "r",int(ok))]+=1
    if not ok:raise PermissionError(str(p))
    if wr and not p.is_relative_to(log):written.add(p)
sys.addaudithook(guard)
def read(p,expected=None):
    assert p.resolve()==p and p.is_relative_to(ROOT)
    allowed.add(p)
    digest=sha(p)
    if expected:assert expected==digest,p
    seen[p]=digest
    return p
def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def obj(p):return json.loads(p.read_bytes())
def save(p,b):
    assert p.is_relative_to(W) and p.resolve()==p
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        assert sha(p)==hashlib.sha256(b).hexdigest(),("existing result differs",p)
    else:
        with p.open("xb") as f:f.write(b)
def dump(p,j):save(p,(json.dumps(j,ensure_ascii=False,indent=2,allow_nan=False)+"\n").encode())
def csvout(p,data,fields=None):
    o=io.StringIO(newline="")
    f=csv.DictWriter(o,fieldnames=fields or list(data[0]),lineterminator="\n")
    f.writeheader()
    f.writerows(data)
    save(p,o.getvalue().encode("utf8"))
def archive(p,arrays):
    o=io.BytesIO()
    np.savez_compressed(o,**arrays)
    save(p,o.getvalue())
def contents(p):
    with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in f.files}
def snapshot(paths):return {key(p):sha(p) for p in sorted(paths)}
def verify_files(mapping):
    for k,v in mapping.items():
        p=ROOT/k
        assert p.is_relative_to(W) and sha(p)==v,p
catalog={}
def historical(base,name):
    if base not in catalog:
        m=read(base/"manifest.csv",pins[base])
        catalog[base]={r["file"]:r["sha256"] for r in rows(m)}
    if base==REG:assert name in {f"registry/{g}.npz" for g in G}
    elif name=="truth.csv":assert mode in ("score","check") and submitted
    else:assert mode in ("submit","check") and name in {f"cache/{g}.npz" for g in G}
    return read(base/name,catalog[base][name])
def registry(g):return sources.read_registry(historical(REG,f"registry/{g}.npz"))
def bounds():
    assert mem() < 3072 and time.perf_counter()-start+prior_seconds<5400
    assert sum(p.stat().st_size for p in W.rglob("*") if p.is_file())<2**31
def stamp(phase):
    data=obj(W/(phase+"_receipt.json"))
    verify_files(data["outputs"])
    return data
def label(g,noise,proj):return f"g{g}_{noise}_{proj}"
def configs():
    for n in cfg["noise"]:
        for p in cfg["projection"]:yield n,p
def common(g,n,p):
    return dict(g=g,family=split[g]["family"],scale=split[g]["scale"],design=split[g]["design"],
                noise=n,projection=p)
def summary_of_history():
    return {key(p):v for p,v in sorted(seen.items()) if not p.is_relative_to(W)}
submitted=False
try:
    prior_seconds=sum(obj(p)["seconds"] for p in W.glob("logs/*/session.json"))
    receipt=W/(mode+"_receipt.json")
    if receipt.exists():
        stamp(mode)
        print("Verified existing result. No computation:",mode)
        info["reused"]=True
    else:
        import threshold as api, sources
        cfg=obj(W/"rules.json")
        assert (cfg["version"],cfg["B"],cfg["rank1"],cfg["verify"],cfg["batch"])==(
            api.VERSION,api.B,api.RANK,api.CHECK,api.BATCH)
        core=snapshot([W/n for n in ("rules.json","plan.md","threshold.py","run.py","sources.py","simulate.py")])
        if mode!="pilot":
            verify_files(obj(W/"configuration.json")["core"])
            stamp("pilot")
        if mode not in ("pilot","cal"):stamp("cal")
        if mode not in ("pilot","cal","verify"):stamp("verify")
        if mode in ("score","summary","check"):
            stamp("submit")
            verify_files(obj(W/"submission.json")["files"])
            submitted=True
        if mode in ("summary","check"):stamp("score")
        if mode=="check":stamp("summary")
        if mode in ("pilot","cal","verify","submit","score","summary","check"):
            splitpath=read(FRAME/"split.csv","7f9423aee8b79dd7d235836c603c25ea8368648b35ec42bdcf40f7ad2502785f")
            split={int(v["g"]):{k:v[k] for k in ("tag","family","scale","parent","design","p","members","free_z","sigma_C06","sigma_WX","role","loads")} for v in rows(splitpath)}
            assert list(split)==G and len(set(v["parent"] for v in split.values()))==30
            assert all(v["role"]=="dev" and v["loads"]=="C06|W+X" and v["tag"].startswith("dev_") for v in split.values())
            assert [g for g in G if split[g]["design"]=="1"]==[35,45]
        script=W/({"submit":"adapter","score":"score","summary":"summarize","check":"audit"}.get(mode,"simulate")+".py")
        info["script"]=snapshot([script])
        if mode=="pilot":dump(W/"configuration.json",dict(at=now(),core=core,roster=sha(splitpath)))
        exec(compile(script.read_bytes(),str(script),"exec"),globals())
        main()
        bounds()
        verify_files(core)
        assert all(sha(p)==v for p,v in seen.items())
        assert all(x[2] for x in events)
        info["history_unchanged"]=True
        info["after"]=threads()
        outputs=snapshot(written)
        dump(receipt,dict(phase=mode,at=now(),script=info["script"],outputs=outputs,
                          upstream=summary_of_history()))
    info["ok"]=True
except BaseException:
    info.update(ok=False,error=traceback.format_exc())
    raise
finally:
    info.update(seconds=time.perf_counter()-start,peak_MiB=mem(),ended=now(),after=threads(),
                history=summary_of_history(),denied=sum(v for k,v in events.items() if not k[2]))
    csvout(log/"access.csv",[dict(path=p,mode=m,allowed=a,opens=c) for (p,m,a),c in sorted(events.items())],
           ["path","mode","allowed","opens"])
    info["access_sha256"]=sha(log/"access.csv")
    info["written"]=snapshot(written)
    dump(log/"session.json",info)
    print(log.name,round(info["seconds"],2),"s",round(info["peak_MiB"],1),"MiB",flush=True)
