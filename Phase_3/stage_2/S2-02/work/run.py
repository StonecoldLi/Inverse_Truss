"""S2-02 phase driver. Strict project allowlist and immutable per-phase output receipts."""
import os,sys,hashlib,io,csv,json,time,datetime,platform,traceback,itertools,math,subprocess
from collections import Counter,defaultdict
from pathlib import Path
for k in ("MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","BLIS_NUM_THREADS"):
    os.environ[k]="1"
import numpy as np,psutil,scipy,threadpoolctl
from scipy.special import logsumexp
from scipy.sparse.linalg import splu
assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode and len(sys.argv)==2
W=Path(__file__).resolve().parent
ROOT=W.parents[3]
S1=W.parents[2]/"stage_1"
S2=W.parents[1]
OLD=S2/"S2-01/work"
F=S1/"Stage1_Framework"
R=S1/"T03-A"
A=S1/"T04-A"
mode=sys.argv[1]
order=["pilot","cal","verify","generate","gate","calj","verifyj","submit","score","summary","check"]
assert mode in order
G=list(range(25,55))
start=time.perf_counter()
now=lambda: datetime.datetime.now().astimezone().isoformat()
key=lambda p:p.relative_to(ROOT).as_posix()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rss=lambda:psutil.Process().memory_info().peak_wset/2**20
pins={F:"ff2e5457a78155031c4f4edb05a3456fd0c933a681ac43325430e0f37ad9763a",
      R:"b5501a6cf25b236f070a477e0958da184113a1d6b3c0cc369366c1e1f62c17e7",
      A:"ef03de4bef54572b68fa65ba665ca7415ceb3e7f9f5b4434ba538b90f1fe8cdf",
      OLD:"74db5ee088ef59014c0ae1a1e49547747e56869042507463294118fb31d70266"}
def pools():
    np.eye(2)@np.eye(2)
    t=threadpoolctl.threadpool_info()
    assert t and all(v["num_threads"]==1 for v in t)
    return t
receipt=W/(mode+"_receipt.json")
log=W/"logs"/(mode+"_"+datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
log.mkdir(exist_ok=False,parents=True)
access=Counter()
allowed=set()
up={}
cats={}
written=set()
def guard(event,args):
    if event!="open" or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(ROOT):return
    wr=bool(args[2]&(os.O_WRONLY|os.O_RDWR|os.O_TRUNC|os.O_APPEND|os.O_CREAT))
    ok=p.is_relative_to(W) or (not wr and p in allowed)
    access[key(p),"w" if wr else "r",int(ok)]+=1
    if not ok:raise PermissionError(p)
    if wr and not p.is_relative_to(log):written.add(p)
sys.addaudithook(guard)
def pin(p,expected=None):
    assert p.resolve()==p
    allowed.add(p)
    if p not in up:up[p]=sha(p)
    assert not expected or up[p]==expected,p
    return p
def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def obj(p):return json.loads(p.read_bytes())
def src(base,name):
    if base not in cats:
        catalog=rows(pin(base/"manifest.csv",pins[base]))
        cats[base]={v.get("file",v.get("path")):v["sha256"] for v in catalog}
    if base==F:
        assert name in ("split.csv","axial/stations.csv") or name in {f"axial/templates/{g}.npz" for g in G}
    if base==R:assert name in {f"registry/{g}.npz" for g in G}
    if base==A:assert mode=="generate" and name=="truth.csv"
    if base==OLD:
        assert name in ("threshold.py","sources.py","cuts.csv","null_check.csv") or name in {
             f"{d}/g{g}_main_raw.npz" for d in ("calibration","verification") for g in G}
    return pin(base/name,cats[base][name])
def module(name,p):
    from types import ModuleType
    m=ModuleType(name)
    m.__file__=str(p)
    sys.modules[name]=m
    exec(compile(p.read_bytes(),str(p),"exec"),vars(m))
    return m
def save(p,b):
    assert p.is_relative_to(W) and p.resolve()==p
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():assert p.read_bytes()==b,("existing output differs",p)
    else:
        with p.open("xb") as f:f.write(b)
def default(x):
    if isinstance(x,np.generic):return x.item()
    raise TypeError(str(type(x)))
def dump(p,v):save(p,(json.dumps(v,ensure_ascii=False,allow_nan=False,default=default,indent=2)+"\n").encode())
def table(p,data,fields=None):
    buf=io.StringIO(newline="")
    f=csv.DictWriter(buf,fieldnames=fields or list(data[0]),lineterminator="\n")
    f.writeheader()
    f.writerows(data)
    save(p,buf.getvalue().encode("utf8"))
def arrays(p,fields=None):
    with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in (fields or f.files)}
def archive(p,d):
    buf=io.BytesIO()
    np.savez_compressed(buf,**d)
    save(p,buf.getvalue())
def digest(paths):return {key(p):sha(p) for p in sorted(paths)}
def match(mapping):
    for k,h in mapping.items():
        p=ROOT/k
        assert p.is_relative_to(W) and sha(p)==h,p
def budget():
    assert time.perf_counter()-start+spent<5400 and rss()<3072
    assert sum(p.stat().st_size for p in W.rglob("*") if p.is_file())<2**31
def readx(g):return sources.read_registry(src(R,f"registry/{g}.npz"))
def specs(g):
    x=readx(g)
    ax=arrays(src(F,f"axial/templates/{g}.npz"),["ids","rho","role","p","sigma","nodes","Q","N","U"])
    models,stats=nominal.prepare(x,stations[g],split[g],ax)
    return x,models,stats
def pack(g):
    v=arrays(W/f"nominal/g{g}.npz")
    d=json.loads(str(v["metadata"]))
    for k,sp in d.items():
        for field in ("channels","ids","loads"):sp[field]=tuple(sp[field])
        for field in ("T","directions","rho","cov"):sp[field]=v[k+field]
    return d,v["roles"]
def frozen(phase):
    prior=obj(W/(phase+"_receipt.json"))
    match(prior["outputs"])
    match(prior["code"])
def evidence(g,method,stream):
    return W/("calibration" if stream==1 else "verification")/f"g{g}_{method}.npz"
def phase_file():
    return {"generate":"generation","gate":"pipeline","submit":"pipeline","score":"scoring",
            "summary":"summaries","check":"checks"}.get(mode,"simulation")
info=dict(at=now(),phase=mode,python=sys.version,cpu=platform.processor(),before=pools(),
          numpy=np.__version__,scipy=scipy.__version__,psutil=psutil.__version__,threads=threadpoolctl.__version__)
try:
    spent=sum(obj(p)["seconds"] for p in W.glob("logs/*/session.json"))
    if receipt.exists():
        frozen(mode)
        info["reused"]=True
        print("Existing stage verified",mode)
    else:
        for stage in order[:order.index(mode)]:frozen(stage)
        mc=module("threshold",src(OLD,"threshold.py"))
        sources=module("sources",src(OLD,"sources.py"))
        core=module("core",W/"core.py")
        nominal=module("nominal",W/"nominal.py")
        paths=["plan.md","rules.json","run.py","core.py","nominal.py",phase_file()+".py"]
        if mode=="generate":paths+=["generate.py"]
        if mode in ("gate","submit"):paths+=["worker.py"]
        if mode=="summary":paths+=["report.py"]
        code=digest([W/n for n in paths])
        cfg=obj(W/"rules.json")
        assert cfg["version"]==core.VERSION
        if mode in ("pilot","cal"):
            split={int(r["g"]):{k:r[k] for k in ("family","p","scale","members","free_z","design","role","parent","sigma_C06","sigma_WX","loads")} for r in rows(src(F,"split.csv"))}
            assert list(split)==G and len({v["parent"] for v in split.values()})==30
            assert all(v["role"]=="dev" and v["loads"]=="C06|W+X" for v in split.values())
            stations=defaultdict(list)
            for v in rows(src(F,"axial/stations.csv")):
                if v["condition"]=="mixGain":stations[int(v["g"])].append(v)
            assert sorted(stations)==G and sum(map(len,stations.values()))==1344
        if mode in ("pilot","generate","gate","submit"):
            p=W/(mode+"_config.json")
            if not p.exists():dump(p,dict(at=now(),files=code))
            else:assert obj(p)["files"]==code
        script=W/(phase_file()+".py")
        exec(compile(script.read_bytes(),str(script),"exec"),globals())
        main()
        match(code)
        budget()
        assert all(sha(p)==h for p,h in up.items())
        assert not any(not k[2] for k in access)
        info.update(history_unchanged=True,after=pools())
        dump(receipt,dict(at=now(),phase=mode,code=code,outputs=digest(written),history={key(p):h for p,h in up.items()}))
    info.update(ok=True)
except BaseException:
    info.update(ok=False,error=traceback.format_exc())
    raise
finally:
    info.update(ended=now(),seconds=time.perf_counter()-start,peak_MiB=rss(),after=pools(),
                history={key(p):h for p,h in up.items()},outputs=digest(written),denied=sum(v for k,v in access.items() if not k[2]))
    table(log/"access.csv",[dict(path=k[0],mode=k[1],allowed=k[2],opens=v) for k,v in sorted(access.items())],
          ["path","mode","allowed","opens"])
    info["access"]=sha(log/"access.csv")
    dump(log/"session.json",info)
    print(log.name,round(info["seconds"],2),round(rss(),1),flush=True)
