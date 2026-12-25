"""Evaluation only. Export changed width summaries without copying or rewriting the old results."""
from pathlib import Path
from collections import defaultdict
import time, csv, sys, hashlib, json
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
start=time.perf_counter()
p=Path(__file__).resolve().parent
base=p.parent/"work"
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def rows(f):
    with f.open(newline="",encoding="utf-8") as data:yield from csv.DictReader(data)
old={r["path"]:r["sha256"] for r in rows(base/"manifest.csv")}
src=[p/"widths.py",p/"compare_receipt.json",p/"interval_changes.csv",base/"manifest.csv",
     base/"transfer.csv",base/"strata.csv",base/"scored.csv"]
snapshot=lambda:{q.relative_to(p.parent).as_posix():sha(q) for q in src}
receipt=p/"widths_receipt.json"
dest=p/"width_updates.csv"
if receipt.exists():
    ref=json.loads(receipt.read_bytes())
    assert ref["inputs"]==snapshot() and ref["output_sha256"]==sha(dest)
    print("Width summaries verified")
    sys.exit(0)
before=snapshot()
assert sha(base/"manifest.csv")=="74db5ee088ef59014c0ae1a1e49547747e56869042507463294118fb31d70266"
for f in src[-3:]:assert sha(f)==old[f.name]
prior=json.loads((p/"compare_receipt.json").read_bytes())
assert prior["ok"] and prior["outputs"]["Phase_3/stage_2/S2-01/work_v1_0_1/interval_changes.csv"]==sha(p/"interval_changes.csv")
def ident(r):return tuple(r[k] for k in ("g","row","noise","projection","scenario","line"))
def group(r):return tuple(r[k] for k in ("noise","projection","scenario","line","scope"))
changes={ident(r):float(r["new_width"]) for r in rows(p/"interval_changes.csv")}
cells=defaultdict(list)
for r in rows(base/"scored.csv"):
    if not r["width"]:continue
    x=float(r["width"])
    y=changes.pop(ident(r),x)
    grp=group(r)
    item=(int(r["g"]),int(r["row"]),x,y,int(r["unique_hit"]))
    for dim,val in (("all","all"),("family",r["family"]),("scale",r["scale"]),("design",r["design"]),("graph",r["g"])):
        cells["transfer",grp,dim,val].append(item)
    if r["scope"] in ("primary","strong"):
        for dim in ("role","d","force_bin","signal_bin"):
            cells["strata",grp,dim,r[dim]].append(item)
assert not changes
out=[]
n_fields=0
maxdiff=0.
for name in ("transfer","strata"):
    for i,r in enumerate(rows(base/(name+".csv")),start=1):
        dim=r["level" if name=="transfer" else "stratum"]
        a=sorted(cells[name,group(r),dim,r["value"]])
        for field in ("mean_width","mean_width_correct"):
            idx=a if field=="mean_width" else [t for t in a if t[-1]]
            if not idx:
                assert r[field]==""
                continue
            prev=sum(t[2] for t in idx)/len(idx)
            new=sum(t[3] for t in idx)/len(idx)
            assert prev==float(r[field])
            n_fields+=1
            if prev!=new:
                maxdiff=max(maxdiff,abs(prev-new))
                out.append(dict(source=name+".csv",data_row_1based=i,dimension=dim,value=r["value"],
                    noise=r["noise"],projection=r["projection"],scenario=r["scenario"],line=r["line"],
                    scope=r["scope"],field=field,n_width=len(idx),original=prev,revised=new))
with dest.open("x",encoding="utf-8",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(out)
assert before==snapshot()
with receipt.open("x",encoding="utf-8") as f:
    json.dump(dict(inputs=before,output_sha256=sha(dest),nonempty_checked=n_fields,updated=len(out),
                   max_abs_diff=maxdiff,seconds=time.perf_counter()-start),f,indent=2)
print(n_fields,len(out),maxdiff)
