"""03 orchestration. Default is read-only. A complete directory is always verified, never refit."""
from ops import *
import subprocess

def files():
    return sorted(p.relative_to(R).as_posix() for p in R.rglob("*") if p.is_file()
             and p.name not in ("manifest.csv","seal.json") and p.suffix not in (".md",".pyc",".tmp")
             and "__pycache__" not in p.parts)
def sources():
    folder=R.parent/"02"/"learning"
    src=sorted(folder.glob("*/*.json"))+[folder/"reader.py",R.parents[1]/"configs"/"combos.csv"]
    return {p.relative_to(R.parents[1]).as_posix():sha(p) for p in src}
def check():
    from pcg import rescore_pairs
    plan=read("plan.json");a=read("audit.json")
    need(all(sha(k)==v for k,v in plan["code"].items()),"plan")
    tr=rows("training.csv");need(len(tr)==len(plan["jobs"])==a["training_runs"]==48,"roster")
    need({i["id"] for i in tr}=={i["id"] for i in plan["jobs"]} and
         all(i["plan"]==sha("plan.json") and i["weights_sha"]==sha("runs/"+i["id"]+"/weights.npz") for i in tr),"weights")
    need(sum(int(i["step"]) for i in tr)==a["updates"] and a["histories"]*100==a["updates"],"updates")
    idx=read("index.json");need(idx["common"]==min(int(i["step"]) for i in tr) and idx["total"]==KEYS,"checkpoints")
    dev=Library("dev");it_count=0;timing=0;pcg_failed=0
    for t in dev.tags:
        with np.load(R/f"cases/{t}.npz") as v:
            for prefix,n in (("total_E",51),("basis_E",30),("delta_strong_N",12)):
                need(v[prefix].shape==(len(idx["methods"]),n) and np.isfinite(v[prefix]).all(),"score "+t)
        rs=rows("pcg/"+t+".csv")
        need(len(rs)==len({(i["key"],i["seed"],i["mode"]) for i in rs})==448 and
             {i["key"] for i in rs}==set(cases(t)),"iteration coverage")
        rescore_pairs(rs,verify=True)
        it_count+=len(rs)
        for i in rs:
            if int(i["it"]):need(float(i["pKp_min"])>0,"curvature")
            if i["mode"].startswith("eps"):
                pcg_failed+=int(i["status"]=="limit")
                need((float(i["residual"])<=10**-int(i["mode"][-1]))==(i["status"]=="converged"),"stopping")
    for file in (R/"timing").glob("*.csv"):
        rs=rows(file);need(len(rs)==len({(r["rep"],r["mode"],r["seed"]) for r in rs})==640,"timing")
        timing+=len(rs)
    need(timing==3200 and len(rows("exact.csv"))==1530 and len(rows("exact_cost.csv"))==210,"coverage")
    need(len(rows("curves.csv"))==128 and len(rows("scores.csv"))==1112,"scores")
    need(len(rows("linearity.csv"))==19440 and len(rows("directions.csv"))==10800,"controls")
    d=read("direction_checks.json")
    need(d["fe_failures"]==0 and (not d["fd_failed"] or d["fd_failed"]==len(rows("failures/fd.csv"))),"FD")
    return dict(runs=len(tr),updates=a["updates"],common=idx["common"],budget_flags=a["truncated"],
            PCG=it_count,unconverged=pcg_failed,timing=timing,direction_fd_failed=d["fd_failed"])
def seal():
    need(not (R/"seal.json").exists(),"use verify")
    outcome=check()
    inv=[dict(path=p,bytes=(R/p).stat().st_size,sha256=sha(p)) for p in files()]
    table("manifest.csv",inv)
    dump("seal.json",dict(files=len(inv),manifest_sha256=sha("manifest.csv"),inputs=sources(),outcome=outcome))
def verify():
    s=read("seal.json")
    need(sha("manifest.csv")==s["manifest_sha256"] and s["inputs"]==sources(),"manifest or inputs")
    inv=rows("manifest.csv")
    need(len(inv)==s["files"] and files()==[r["path"] for r in inv],"inventory")
    for r in inv:need(sha(r["path"])==r["sha256"],"modified: "+r["path"])
    for role in ("train","dev"):
        lib=Library(role)
        for t,a in lib.items.items():
            for kind,k in (("x","inputs_sha"),("y","labels_sha")):
                need(sha(lib.folder/t/("main_"+kind+".npz"))==a[k],"input "+t)
    need(check()==s["outcome"],"summary")
    print("verified",s["files"],"files",s["outcome"])
def build():
    if (R/"seal.json").exists():return verify()
    need(not (R/"plan.json").exists(),"for a clean reproduction copy *.py and protocol.md into a new sibling")
    for cmd in ("prepare.py","train.py probe","train.py lock","exact.py","fit.py","metrics.py","pcg.py run",
              "pcg.py speed","checks.py","directions.py","refine.py","benchmark.py","aggregate.py","crosscheck.py","plot.py"):
        print(cmd,flush=True)
        subprocess.run([sys.executable,"-B","-u",*cmd.split()],cwd=R,check=True)
    seal();verify()
if __name__=="__main__":
    mode=sys.argv[1] if len(sys.argv)>1 else "verify"
    if mode=="verify":verify()
    elif mode=="all":build()
    elif mode=="seal":seal();verify()
    else:raise SystemExit("verify | all | seal")
