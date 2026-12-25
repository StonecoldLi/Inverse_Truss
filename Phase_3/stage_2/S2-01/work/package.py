"""Create once or verify the S2-01 file inventory. Never reads history or reruns experiments."""
from pathlib import Path
import sys,csv,re,hashlib,json
assert sys.flags.isolated and sys.dont_write_bytecode and __debug__
W=Path(__file__).resolve().parent
manifest=W/"manifest.csv"
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    assert len(sys.argv)==2 and sys.argv[1] in ("create","verify")
    files=sorted(p for p in W.rglob("*") if p.is_file() and p!=manifest)
    assert all(p.resolve()==p and p.suffix!=".pyc" for p in files)
    rows=[dict(path=p.relative_to(W).as_posix(),bytes=str(p.stat().st_size),sha256=digest(p)) for p in files]
    names={r["path"] for r in rows}
    assert {"plan.md","README.md","interface.md","reproduction.md","threshold.py","rules.json",
            "cuts.csv","null_check.csv","transfer.csv","reuse_test.json","check_receipt.json"}<=names
    for d in ("calibration","verification"):
        assert sum(p.startswith(d+"/") and p.endswith(".npz") for p in names)==120
    hashes={r["path"]:r["sha256"] for r in rows}
    for name in ("pilot","cal","verify","submit","score","summary","check"):
        data=json.loads((W/(name+"_receipt.json")).read_bytes())
        for k,v in {**data["outputs"],**data["script"]}.items():
            assert hashes[k.split("/S2-01/work/")[-1]]==v,k
    for file in ("configuration.json","submission.json","evaluation_config.json","reuse_test.json"):
        d=json.loads((W/file).read_bytes())
        for k,v in d.get("files",d.get("core",d.get("inputs"))).items():
            if "/S2-01/work/" in k:assert hashes[k.split("/S2-01/work/")[-1]]==v,k
    for doc in ("README.md","interface.md","reproduction.md"):
        for match in re.findall(r"\]\(([^)]+)\)",(W/doc).read_text(encoding="utf8")):
            if match.startswith("../") or match=="manifest.csv":continue
            assert match in names or match=="logs",(doc,match)
    if sys.argv[1]=="create":
        with manifest.open("x",encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=["path","bytes","sha256"],lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    with manifest.open(encoding="utf8",newline="") as f:
        assert list(csv.DictReader(f))==rows,"inventory changed"
    print("Verified",len(rows),"files",round(sum(int(r["bytes"]) for r in rows)/2**20,2),"MiB")
    print("manifest SHA256",digest(manifest))
if __name__=="__main__":main()
