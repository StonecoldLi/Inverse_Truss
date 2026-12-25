"""Verify this exact release without running the model or accessing any upstream case."""
from pathlib import Path
import sys,csv,hashlib,json
P=Path(__file__).resolve().parent
index=P/"manifest.csv"
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert __debug__ and sys.dont_write_bytecode
items=[dict(path=p.relative_to(P).as_posix(),bytes=str(p.stat().st_size),sha256=sha(p))
       for p in sorted(P.rglob("*")) if p.is_file() and p!=index and "__pycache__" not in p.parts]
assert sha(P.parent/"work/manifest.csv")=="74db5ee088ef59014c0ae1a1e49547747e56869042507463294118fb31d70266"
for phase in ("smoke","submit","compare"):
    d=json.loads((P/(phase+"_receipt.json")).read_bytes())
    assert d["ok"] and d["unchanged"] and not d["denied"]
    for name,h in {**d["code"],**d["outputs"]}.items():
        assert sha(P.parents[3]/name)==h,name
assert sha(P/"width_updates.csv")==json.loads((P/"widths_receipt.json").read_bytes())["output_sha256"]
with (P/"references.csv").open(encoding="utf8") as f:
    for r in csv.DictReader(f):assert sha(P.parent/r["path"])==r["sha256"],r
if sys.argv[1:]==["create"]:
    with index.open("x",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=("path","bytes","sha256"),lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)
with index.open(encoding="utf8") as f:
    assert list(csv.DictReader(f))==items
print(len(items),"files OK,",round(sum(int(x["bytes"]) for x in items)/2**20,2),"MiB",sha(index))
