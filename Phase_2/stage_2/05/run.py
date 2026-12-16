"""No training or test entrypoint. Default: verify stored development evidence."""
from records05 import *
import subprocess,sys,platform
from importlib.metadata import version

JOBS=("prepare.py","static05.py","sealed_scoring.py prepare","loop05.py","sealed_scoring.py score",
      "controls05.py","arms/check.py","physics/check.py","modal/validate.py","evidence/audit.py --write","domains.py",
      "review/check.py --write")
REPORT=OUT/"run.json"
def execute(job):
    start=time.perf_counter()
    print(job,flush=True)
    subprocess.run([sys.executable,"-B",*job.split()],check=True,cwd=ROOT)
    return time.perf_counter()-start
def files():
    for p in sorted(ROOT.rglob("*")):
        if p.is_file() and p!=REPORT and p.suffix in (".py",".json",".npz",".csv"):
            yield p
def receipts():
    return {p.relative_to(ROOT).as_posix():sha(p) for p in files()}
def verify():
    summary=read(OUT/"static/summary.csv")
    need([r["method"] for r in summary]==CONFIG["methods"],"methods")
    for r in summary:
        need((r["forward"],r["FD"],r["observations"])==("72","108","144"),"denominators")
        if r["method"]=="FE" or r["method"].endswith("_tight"):
            need(all(int(r[k])==0 for k in ("fail_FD","fail_dual","fail_mask_fd")) and
                 float(r["worst_response"])<=1e-12,"reference tolerance")
    for name,n in (("anchors",72),("balance",162)):
        data=read(OUT/f"static/{name}.csv")
        need(len(data)==n and all(r["passed"]=="True" for r in data),name)
    for name,n in (("material",18),("guards",34),("permutation",21),("omissions",18)):
        data=read(OUT/f"controls/{name}.csv")
        need(len(data)==n and all(r.get("passed",r.get("detected"))=="True" for r in data),name)
    leak=read(OUT/"controls/leakage.csv")
    need(len(leak)==342 and all(all(r[k]=="True" for k in ("inputs","mask","prediction","jvp","gradient","decision"))
                                 for r in leak),"leak checks")
    for r in read(OUT/"controls/frozen.csv"):
        need(sha(ROOT.parent/"03/runs"/r["run"]/"weights.npz")==r["weights"],"frozen weights")
    d=OUT/"loop"
    commit=json.loads((d/"commit.json").read_bytes()); receipt=json.loads((d/"scored/receipt.json").read_bytes())
    need(len(commit["denied"])==8 and receipt["commit"]==sha(d/"commit.json") and commit["clock"]<receipt["joined_at"]
         and commit["steps"]==sha(d/"steps.csv") and commit["predictions"]==sha(d/"predictions.npz")
         and receipt["responses"]==sha(d/"scored/channels.csv") and receipt["outcomes"]==sha(d/"scored/summary.csv")
         and receipt["rows"]==len(read(d/"scored/channels.csv"))==108,"loop receipt")
    need(json.loads((ROOT/"arms/check.json").read_bytes())["passed"]==84,"arms")
    need(json.loads((ROOT/"physics/run.json").read_bytes())["status"]=="passed","counterexamples")
    need(len(read(OUT/"applicability.csv"))==7254,"scope")
def run():
    need(sys.argv[1:] in ([],["verify"],["reproduce"]),"run.py [verify|reproduce]")
    guard=check04()
    redo=sys.argv[1:]==["reproduce"]
    if redo:
        start=time.perf_counter()
        elapsed={job:execute(job) for job in JOBS}
    else:
        data=json.loads(REPORT.read_bytes())
        need(receipts()==data["files"],"stored files changed")
    for job in ("example.py","modal/example.py","modal/verify.py","evidence/audit.py","review/check.py"):
        execute(job)
    verify()
    need(check04()==guard,"02 access log changed")
    if redo:
        write(REPORT,dict(wall_s=time.perf_counter()-start,seconds=elapsed,python=sys.version,system=platform.platform(),
              versions={k:version(k) for k in ("numpy","scipy","torch","psutil")},threads=1,
              source_log=guard,files=receipts()))
    print("PASS: Gate 2 development artifacts and frozen sources. Retained negative results are expected.")
if __name__=="__main__":run()
