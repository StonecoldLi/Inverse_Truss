"""Read-only comparison to the archived 1.1 release. Run from any working directory."""
import csv, io, json, subprocess, sys, zipfile
from copy import deepcopy
from pathlib import Path
from probe import encode, sha, require, physical_ref, APPROVED_PHYSICAL

BASE = Path(__file__).resolve().parent
ARCHIVE = BASE/"verification/history/T01-1.1.zip"
EXPECTED = "2d0d11cff037bd04c402837d53d160403e4a621ad4c8a5767c613cc986351fed"

def read(rel):
    return (BASE/rel).read_bytes()

def rows(buf):
    return list(csv.DictReader(io.StringIO(buf.decode("utf-8-sig"))))

def without(buf, key):
    return [{k:v for k,v in r.items() if k!=key} for r in rows(buf)]

def trial(case):
    x = json.loads(read("minimal.json"))
    m = x["nominal"]
    if case=="CE13":
        m["xyz_m"]=[[1000.*v for v in row] for row in m["xyz_m"]]
    elif case=="CE14":
        m["E_Pa"][0]=-206.e9
    elif case in ("CE15","CE16"):
        a,b=m["fixed"],m["free"]
        i,j=next(d for d in a if d%3==0),next(d for d in b if d%3==0)
        a[a.index(i)],b[b.index(j)]=j,i
        a.sort()
        b.sort()
    if case!="CE16":
        x["registered"]=sha(encode(m))
        x["observations"][0]["model"]=x["registered"]
    run=subprocess.run([sys.executable,"-I","-B",str(BASE/"probe.py")],
                       input=encode(x)+b"\n",stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if case=="clean":
        ans=deepcopy(json.loads(read("verification/minimal_expected.json")))
        ans.pop("token")
        require(run.returncode==0 and json.loads(run.stdout)==[ans],"clean worker")
        return "accepted"
    expected={"CE13":"geometric length","CE14":"E_Pa","CE15":"unregistered physical model",
              "CE16":"nominal registration"}[case]
    require(run.returncode!=0 and not run.stdout and
            run.stderr.decode(errors="replace").strip().endswith("ValueError: "+expected),case+" worker")
    return expected

def compare():
    require(sha(ARCHIVE.read_bytes())==EXPECTED,"original archive checksum")
    out={}
    with zipfile.ZipFile(ARCHIVE) as prev:
        old=prev.read
        manifest=rows(old("verification/manifest.csv"))
        require(len(manifest)==274 and all(sha(old(v["relative"]))==v["sha256"] and
                len(old(v["relative"]))==int(v["bytes"]) for v in manifest),"archived files")
        out["baseline_files"]=len(manifest)
        for prefix,n in (("visible/models/",25),("visible/observations/",175),("nominal/",27),("labels/",1)):
            names=[k for k in prev.namelist() if k.startswith(prefix)]
            require(len(names)==n and all(old(k)==read(k) for k in names),prefix)
            out[prefix]=n
        refs={physical_ref(json.loads(old(k))) for k in prev.namelist() if k.startswith("visible/models/")}
        require(refs==APPROVED_PHYSICAL and len(refs)==25,"pinned cohort")
        for k in ("minimal.json","verification/layout.csv","verification/renumber.json",
                  "verification/positions.csv","verification/by_load.csv","verification/packets.csv",
                  "verification/force_controls.csv","verification/minimal_expected.json"):
            require(old(k)==read(k),k)
        for k,skip in (("split.csv","version"),("verification/responses.csv","fe_ms")):
            require(without(old(k),skip)==without(read(k),skip),k)
            out[k+"_unchanged_except_"+skip]=len(rows(read(k)))
        for k,field in (("results.csv","check"),("verification/controls.csv","test")):
            earlier=rows(old(k))
            latest=rows(read(k))
            keys={r[field] for r in earlier}
            require(earlier==[r for r in latest if r[field] in keys],k)
            out[k]={"unchanged":len(earlier),"added":len(latest)-len(earlier)}
    out["stdin"]={c:trial(c) for c in ("clean","CE13","CE14","CE15","CE16")}
    audit=rows(read("verification/layout_audit.csv"))
    out["layout"]={k:dict(total=sum(int(r[k]) for r in audit),
                          parents=sum(int(r[k])>0 for r in audit))
                   for k in ("points","steps","exact_ties","near_including_exact",
                             "rerun_replaced","same_first_replaced","same_first_order_changed")}
    return out

if __name__=="__main__":
    print(json.dumps(compare(),ensure_ascii=True,indent=2))
