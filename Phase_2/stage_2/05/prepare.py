"""Project only nominal fields, before and outside inference."""
from records05 import *
from gate import BASES,FIELDS,HD
def prepare():
    dev=ROOT.parent/"02/learning/dev"
    catalog=json.loads((dev/"catalog.json").read_bytes())
    manifest={}
    for tag in CONFIG["development"]:
        p=dev/tag/"main_x.npz"
        need(tag.startswith("dev_") and sha(p)==catalog[tag]["inputs_sha"],"input source")
        with np.load(p,allow_pickle=False) as arr:
            x={k:arr[k] for k in FIELDS}
            need(np.array_equal(arr["H__A"],x["area_m2"]) and np.array_equal(arr["H__E"],x["E_Pa"]),"nominal")
        x["tag"]=np.array(tag);x["units"]=np.array("m,N,kg,Pa")
        out=ROOT/"nominal"/(tag+".npz")
        write(out,x)
        manifest[tag]=dict(source=sha(p),sha=sha(out),members=len(x["member_ids"]),nodes=len(x["node_ids"]))
    write(ROOT/"nominal/manifest.json",manifest)
    print(manifest)
if __name__=="__main__":prepare()
