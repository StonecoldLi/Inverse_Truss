"""Read-only revision checks. Uses public QC metadata and one development input, no held-out labels."""
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec
from copy import deepcopy
from collections import Counter
import json, sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from batch02 import ROOT, B, csvrows, fe, geom, models, need, np, read, sha
import audit02

ORIGINAL = ROOT / "review/original"
TAG = "dev_C1_S5_01"

def original_files():
    seal = ORIGINAL / "batch1a_seal.json"
    manifest = ORIGINAL / "batch1a_manifest.csv"
    need(sha(seal)=="08a252295c01da9687e5cce604a44e7b7ec9b356c7ebe75c98575d4ddf9f1da0","original seal")
    old = read(seal)
    need(sha(manifest)==old["manifest_sha256"],"original manifest")
    rows = csvrows(manifest)
    changed = {}
    for r in rows:
        name = r["path"]
        h = sha(name)
        if h != r["sha256"]:
            need(name in {"run.py","audit02.py","key_rejections.csv"} and
                 sha(ORIGINAL/("batch1a_"+name))==r["sha256"],"unexpected change: "+name)
            changed[name] = dict(before=r["sha256"], after=h)
    need(len(rows)==old["files"]==3143 and len(changed)==3,"revision scope")
    return dict(previous_seal_sha256=sha(seal),previous_manifest_sha256=sha(manifest),
                unchanged=len(rows)-len(changed),changed=changed)

def bindings(data):
    # Read the published table directly, without calling the code that generates combinations.
    d = {r["case"]:float(r["D"]) for r in csvrows("coefficients.csv")}
    need(len(d)==30 and d["C06"]==1,"D column")
    d.update({name:int(name=="D") for name in B})
    d.update(fixed_C06=d["C06"],point_Z=0)
    index = {}
    for tag,v in data.items():
        a = read(f"audit/{tag}.json.gz")
        audit02.match(v,a)
        for r in a["responses"]:
            key = tag,r["slot"]
            need(key not in index and r["alpha"]==d[r["case"]],str(key))
            index[key] = r
    seen = set()
    for r in csvrows("responses.csv"):
        key = r["tag"],r["slot"]
        a = index[key]
        need(key not in seen and float(r["alpha"])==a["alpha"] and
             all(r[k]==a[k] for k in ("state_id","case","case_type","force_sha256")),str(key))
        seen.add(key)
    need(len(index)==len(seen)==11602,"response coverage")
    pairs,G = set(),Counter()
    for r in csvrows("pairs.csv"):
        key = r["tag"],r["damaged"]
        need(key not in pairs,str(key))
        pairs.add(key)
        for side in ("healthy","damaged"):
            a = index[r["tag"],r[side]]
            need((r[side+"_state"],r["case"],float(r["alpha"]))==
                 (a["state_id"],a["case"],a["alpha"]),str(key))
        if r["mechanism"]=="G":
            G[r["case"]] += 1
    need(len(pairs)==3720 and G=={"W+X":630,"C06":630},"pair coverage")
    views = {}
    for p in sorted((ROOT/"learning").glob("*/*.json")):
        n = 0
        for tag,v in read(p).items():
            for slot,s in v["slots"].items():
                a = index[tag,slot]
                need(type(s["alpha"]) in (float,int) and
                     all(s[k]==a[k] for k in ("case","case_type","state_id","alpha","force_sha256")),tag+slot)
                n += 1
        views[p.relative_to(ROOT).as_posix()] = n
    main = sum(n for k,n in views.items() if k.endswith("/catalog.json"))
    need(main==8160 and sum(views.values())==22134,"view coverage")
    return dict(parents=len(data),responses=len(index),pairs=len(pairs),G_pairs=G,
                train_dev_main_slots=main,views_including_references=views)

def injections(v):
    spec = spec_from_file_location("original_audit", ORIGINAL/"batch1a_audit02.py")
    old = module_from_spec(spec)
    spec.loader.exec_module(old)
    base = read(f"audit/{TAG}.json.gz")
    need(len(old.match(v,base))==len(audit02.match(v,base))==12,"original")
    result = {}
    for slot,wrong in (("G3__basis__W+X",1),("G3__direct_combo__C06",0)):
        a = deepcopy(base)
        r, = [r for r in a["responses"] if r["slot"]==slot]
        original,r["alpha"] = r["alpha"],wrong
        need(original!=wrong and len(old.match(v,a))==12,"legacy check")
        try:
            audit02.match(v,a)
        except ValueError as e:
            need(str(e)=="response_alpha:"+slot,str(e))
            result[slot] = dict(original=original,injected=wrong,before="accepted",after=str(e))
        else:
            raise AssertionError(slot)
    return result

def tangent(v):
    # G at d=0: K u' = F' - K' u. Pure wind has F'=0. Only the injected case adds dead load.
    m = fe.build(geom(TAG),v["seat"],independent=True)
    j = m["member_ids"].index("2934")
    need(v["single"][2]["member_id"]=="2934","G3 member")
    with np.load(ROOT/"learning/dev"/TAG/"main_x.npz") as x:
        F = x["H__basis__W+X_F"].ravel()
        need(np.array_equal(F,x["G3__basis__W+X_F"].ravel()) and
             np.array_equal(F,m["forces"]["W+X"].ravel()),"wind input")
    u = fe.solve(m,{"wind":F})["wind"]["u"]
    b = m["B"].getrow(j).toarray().ravel()
    rhs = m["axial_stiffness"][j]*b*(b@u)
    error = np.zeros_like(rhs)
    error[3*m["edges"][j]+2] = 9.81*m["mass"][j]/2
    y = fe.solve(m,{"correct":rhs,"wrong":rhs+error})
    a,w = [y[k]["u"][m["free"]] for k in ("correct","wrong")]
    norm = np.linalg.norm
    return dict(tag=TAG,member="2934",case="W+X",at_damage=0,
                node_ids=[str(m["node_ids"][i]) for i in m["edges"][j]],
                added_Fprime_z_sum_N=error.sum(),added_Fprime_norm_N=norm(error),
                added_Fprime_free_norm_N=norm(error[m["free"]]),
                u_prime_norm_mm=1000*norm(a),wrong_u_prime_norm_mm=1000*norm(w),
                difference_norm_mm=1000*norm(w-a),relative_difference=norm(w-a)/norm(a))

if __name__=="__main__":
    data = models()
    print(json.dumps(dict(revision=original_files(),checked=bindings(data),
                          faults=injections(data[TAG]),synthetic=tangent(data[TAG])),
                     indent=2,allow_nan=False))
