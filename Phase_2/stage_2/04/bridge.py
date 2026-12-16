"""Separate 02 archive reader. Only input archives before the global prediction receipt."""
import sys,hashlib,json,io
from pathlib import Path
O=Path(__file__).resolve().parent
sys.path.insert(0,str(O.parent/"02"))
from vault02 import inspect_arrays
from batch02 import csvrows,need,sha,np
def config(p):return json.loads((O/p).read_bytes())
L=config("lock.json")
def fetch(kind,tag):
    need(kind in ("x","y") and tag in L["test"]+L["C"],"scope")
    scopes=(["main","table_C"] if kind=="x" else ["table_C"]) if tag in L["C"] else ["main","control","table_D"]+(["region"] if tag in L["E"] else [])
    if kind=="y":
        cert=config("predictions.json")
        need(cert["lock"]==sha(O/"lock.json") and set(cert["tags"])==set(L["C"]+L["test"]),"missing prediction seal")
        need(config("scoring.json")["receipt"]==sha(O/"predictions.json"),"scoring disabled")
    else:need(not (O/"predictions.json").exists(),"already committed")
    allrows={r["kind"]:r for r in csvrows("archives.csv") if r["tag"]==tag}
    a={}
    for key in scopes:
        h=allrows[key+"_"+kind];h["protected"]=h["protected"]=="True"
        need(h["path"].endswith(key+"_"+kind+".npz"+(".dpapi" if h["protected"] else "")),"path")
        v=inspect_arrays(h,"final_score")
        need(not (a.keys()&v.keys()),"duplicate field")
        a.update(v)
    if kind=="x":need(not any(k.endswith(("_u","_N","_R")) for k in a),"labels")
    return a
if __name__=="__main__":
    if sys.argv[1]=="inputs":
        need(config("preregistered.json")["lock"]==sha(O/"lock.json"),"preflight")
        for t in L["test"]+L["C"]:
            p=O/"inputs"/(t+".npz");p.parent.mkdir(exist_ok=True)
            if p.exists():continue
            tmp=p.with_suffix(".part")
            with tmp.open("wb") as f:np.savez(f,**fetch("x",t))
            tmp.replace(p)
    elif sys.argv[1]=="label":
        tag=sys.argv[2]
        need(not (O/"score"/(tag+".json")).exists(),"already scored")
        buf=io.BytesIO();np.savez(buf,**fetch("y",tag));sys.stdout.buffer.write(buf.getvalue())
