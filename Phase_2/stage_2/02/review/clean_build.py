"""Exercise run.main in an empty sibling. Supply only existing MAPDL evidence at its scheduled step."""
import csv, hashlib, json, os, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORIGINAL = ROOT / "review" / "original"

def require(ok, message):
    if not ok:
        raise AssertionError(message)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def inner(which):
    # Keep production imports and all writes in the temporary copy.
    d = Path.cwd().resolve()
    require(d.parent == ROOT.parent and d.name.startswith("02_check_"), "unexpected test directory")
    sys.path.insert(0, str(d))
    import run
    require(run.ROOT == d, "wrong build root")
    orig = run.command
    steps = []
    def stage(script, *args):
        audit = list((d / "audit").glob("*.json.gz"))
        step = dict(command=" ".join((script, *args)), audit_parents_at_entry=len(audit))
        steps.append(step)
        if script == "mapdl02.py":
            require(which == "after" and digest(d/"admitted.json") == digest(ROOT/"admitted.json"),
                    "cannot reuse other inputs")
            # No call to the solver launcher. cross02.py re-parses the archived job receipts.
            shutil.copytree(ROOT/"apdl", d/"apdl")
            step["action"] = "reuse 13 original MAPDL jobs, no launch"
            return
        if script == "conditions02.py":
            roster = run.read("roster.json")["conditional"]
            step["available_C_parents"] = sum((d/"audit"/(t+".json.gz")).is_file() for t in roster)
        orig(script, *args)
    run.command = stage
    sys.argv = ["run.py","build"]
    report = dict(version=which, steps=steps, solver_starts=0)
    try:
        run.main()
    except subprocess.CalledProcessError as exc:
        if which != "before" or not str(exc.cmd[-1]).endswith("conditions02.py"):
            raise
        report["failed_step"] = "conditions02.py"
        report["missing"] = "audit/"+run.read("roster.json")["conditional"][0]+".json.gz"
        require(not (d/report["missing"]).exists(), "failure input was present")
    else:
        require(which == "after", "expected original failure")
        c, = [s for s in steps if s["command"] == "conditions02.py"]
        require(c["audit_parents_at_entry"] == 200 and c["available_C_parents"] == 9, "incomplete audit roster")
        require([s["command"] for s in steps].index("produce02.py") < steps.index(c)
                < [s["command"] for s in steps].index("audit02.py"), "producer/consumer order")
        report["identical"] = {}
        for filename in ("roster.json","admitted.json","parents.csv","conditional_closure.csv",
                         "conditional_closure.json.gz","responses.csv","pairs.csv","states.csv",
                         "learning/train/catalog.json","learning/dev/catalog.json"):
            same = digest(d/filename) == digest(ROOT/filename)
            require(same, "unexpected change: "+filename)
            report["identical"][filename] = same
        def content(p):
            return {r["path"]:r["plain_sha256"] for r in rows(p/"archives.csv")}
        a,b = content(d),content(ROOT)
        require(len(a)==958 and a==b, "rebuilt archive content mismatch")
        report["same_plaintext_digests"] = len(a)
        report["variants"] = len(rows(d/"conditional_closure.csv"))
        report["extra_pairs"] = len(run.read("conditional_closure.json.gz")["added_pairs"])
        report["replayed_responses"] = run.read("replay.json")["checks"]
        require((report["variants"],report["extra_pairs"],report["replayed_responses"])==(21,5985,11602),"coverage")
    print("CHECK_RESULT "+json.dumps(report))

def exercise(which):
    with tempfile.TemporaryDirectory(dir=ROOT.parent, prefix="02_check_") as temp:
        d = Path(temp).resolve()
        require(d.parent==ROOT.parent and d.name.startswith("02_check_") and not list(d.iterdir()), "temporary path")
        scripts=[r["path"] for r in rows(ORIGINAL/"batch1a_manifest.csv") if r["path"].endswith(".py")]
        for name in scripts:
            p = ROOT/name
            if which=="before" and name in ("run.py","audit02.py"):
                p = ORIGINAL/("batch1a_"+name)
            (d/name).parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(p,d/name)
        require(not (d/"audit").exists() and not (d/"seal.json").exists(), "cache exists")
        env=dict(os.environ,PYTHONIOENCODING="utf-8")
        out=subprocess.run([sys.executable,"-B",str(Path(__file__).resolve()),"inner",which],
                           cwd=d,env=env,capture_output=True,encoding="utf8",errors="replace")
        if out.returncode:
            raise RuntimeError(out.stdout[-1200:]+"\n"+out.stderr[-2000:])
        result,=[json.loads(l[13:]) for l in out.stdout.splitlines() if l.startswith("CHECK_RESULT ")]
        if which=="before":
            error,=[s for s in out.stderr.splitlines() if s.startswith("FileNotFoundError:")]
            require(result["missing"].split("/")[-1] in error,error)
            result["error"]="FileNotFoundError: "+result["missing"]
        print(json.dumps(result,indent=2))

if __name__=="__main__":
    if sys.argv[1:2]==["inner"]:
        inner(sys.argv[2])
    else:
        require(len(sys.argv)==2 and sys.argv[1] in ("before","after"),"use before or after")
        exercise(sys.argv[1])
