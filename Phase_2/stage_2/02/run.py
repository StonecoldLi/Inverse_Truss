"""Entry point for Batch 1a. Default reads digests, never trains or runs solvers."""
from batch02 import *
import argparse, subprocess

def command(script,*extra):
    subprocess.run([sys.executable,"-B","-u",str(ROOT/script),*extra],cwd=ROOT,check=True)

def files():
    skip={"manifest.csv","seal.json","access.jsonl"}
    return sorted(p.relative_to(ROOT).as_posix() for p in ROOT.rglob("*") if p.is_file()
                 and p.name not in skip and p.suffix not in (".pyc",".md",".tmp") and "__pycache__" not in p.parts)

def complete():
    a=read("summary.json")
    need(a["accepted"]==200 and a["reserve"]==30 and a["attempts"]==230+a["rejected"] and
        a["splits"]=={"train":130,"dev":30,"test":40},"split")
    need(a["responses"]==11602 and a["states"]==2081 and a["max_replay"]<=1e-10,"states")
    need(a["apdl"]["static"]["cross"]["passed"]==288 and a["apdl"]["modal_segments"]==4,"APDL")
    from audit02 import ALPHA_FAULTS
    rejected=csvrows("key_rejections.csv")
    reasons={r["test"]:r["reason"] for r in rejected if r["passed"]=="True"}
    need(len(csvrows("conditional_closure.csv"))==21 and len(rejected)==len(reasons)==7+len(ALPHA_FAULTS)
         and all(reasons.get(k)=="response_alpha:"+slot for k,(slot,_) in ALPHA_FAULTS.items()),"closure_controls")
    need(len(csvrows("controls.csv"))==132 and all(r["passed"]=="True" for r in csvrows("controls.csv")),"controls")
    need(len(csvrows("archives.csv"))==958,"archive_count")
    need(len(csvrows("replay.csv"))==200 and len(csvrows("new_loads.csv"))==49,"read_back")
    need(all(int(r["accepted"])==int(r["target"]) for r in csvrows("quota.csv")),"quota")
    return a

def seal():
    complete()
    src=list((P/"src").glob("**/*.py"))+[P/"configs"/k for k in ("mechanics.json","load_templates.json","combos.csv")]
    upstream={p.relative_to(P).as_posix():sha(p) for p in sorted(src)}
    manifest=[dict(path=f,bytes=(ROOT/f).stat().st_size,sha256=sha(f)) for f in files()]
    table("manifest.csv",manifest)
    lock("seal.json",dict(version="Batch1a-r1",files=len(manifest),manifest_sha256=sha("manifest.csv"),
         payload_bytes=sum(r["bytes"] for r in manifest),inputs=upstream,
         excluded="append-only access.jsonl, documentation, pyc, temporary files"))

def verify():
    seal_data=read("seal.json")
    need(sha("manifest.csv")==seal_data["manifest_sha256"],"manifest")
    rows=csvrows("manifest.csv")
    need(len(rows)==len({r["path"] for r in rows})==seal_data["files"],"inventory")
    for r in rows:
        f=ROOT/r["path"]
        need(f.stat().st_size==int(r["bytes"]) and sha(f)==r["sha256"],"checksum:"+str(f))
    extra=set(files())-{r["path"] for r in rows}
    if extra:print("unregistered paths",sorted(extra)[:8])
    drift=[k for k,h in seal_data["inputs"].items() if not (P/k).exists() or sha(P/k)!=h]
    if drift:print("upstream changed since production",drift)
    a=complete()
    command("learning/reader.py")
    print("verified",len(rows),"files",a["splits"],"states",a["states"],"responses",a["responses"])
    print("MAPDL",a["apdl"]["starts"],"jobs",a["apdl"]["steps"],"steps",a["apdl"]["static"]["cross"]["passed"],
          "channels",a["apdl"]["modal_segments"],"modal segments")
    print("native storage diagnostic failures",a["apdl"]["static"]["native_storage_diagnostic"]["count"]
          -a["apdl"]["static"]["native_storage_diagnostic"]["passed"])

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("verify","build","replay"),nargs="?",default="verify")
    mode=parser.parse_args().mode
    if mode=="build" and not (ROOT/"seal.json").exists():
        if not (ROOT/"geometry_summary.json").exists():command("admit02.py")
        command("controls02.py")
        command("produce02.py","--probe")
        command("produce02.py")
        # Table C belongs to training. Its nine audits exist only after full production.
        command("conditions02.py")
        command("audit02.py")
        command("mapdl02.py")
        command("cross02.py")
        command("catalog02.py")
        seal()
    verify()
    if mode=="replay":
        from audit02 import verify_archive
        from concurrent.futures import ProcessPoolExecutor
        roster=read("roster.json")
        with ProcessPoolExecutor(max_workers=4) as pool:
            rows=list(pool.map(verify_archive,[(k,v,roster) for k,v in models().items()]))
        need(len(rows)==200 and sum(r["checks"] for r in rows)==11602,"replay")
        print("physical replay from archives",max(r["max_replay"] for r in rows))
        from mapdl02 import planned
        from cross02 import cross
        results=[r for j in planned() for r in cross(j,models()[j["tag"]])]
        need(len(results)==424 and all(r["passed"] for r in results if r["check"]!="native_storage_diagnostic"),"cross")
        print("static MAPDL receipts replayed without launching MAPDL")

if __name__=="__main__": main()
