"""Reconcile T02-A with the read-only review and test the frozen noise scale.

Default: recompute in memory and compare to the supplemental tables.
--record: create the first set of supplemental tables without overwriting files.
"""
import os
import sys
import csv
import io
import json
import time
import platform
from pathlib import Path
from datetime import datetime
from collections import Counter
from copy import deepcopy

for k in ("MKL_NUM_THREADS","OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
sys.dont_write_bytecode = True
import numpy as np
import scipy
import threadpoolctl
D = Path(__file__).resolve().parent
sys.path.insert(0, str(D))
from verify_delivery import ROOT, digest, reviewed, safe, need
from fixed_sigma import from_healthy, require_sigma, LOADS, REGISTERED_MM, PREFIXES

REVIEW = ROOT.parent/"T02-A_Review"
SOURCES = ("review.md","independent_audit.py","recomputed_main_table.csv","static_benchmark_recheck.json",
           "modal_recheck.json","modal_compare_replay_out.json","reassembly_36_recheck.csv",
           "ansys_14_recheck.csv","third_load_recheck.json")
checks, events, inputs = [], [], {}
start = time.perf_counter()
now = lambda:datetime.now().astimezone().isoformat(timespec="milliseconds")
started = now()
record = sys.argv[1:]==["--record"]
need(record or len(sys.argv)==1,"use --record only for initial publication")

def audit(event,args):
    if event!="open" or not isinstance(args[0],(str,bytes,os.PathLike)):
        return
    path=Path(os.path.abspath(os.fsdecode(args[0])))
    if not path.is_relative_to(ROOT.parents[2]):
        return
    writing=bool(args[2] & (os.O_CREAT|os.O_TRUNC|os.O_WRONLY|os.O_RDWR|os.O_APPEND))
    allowed=(path.is_relative_to(ROOT) and ".ansys" not in path.parts and not writing
             or path.parent==REVIEW and path.name in SOURCES and not writing
             or record and writing and path.parent==D and path.suffix in (".csv",".json"))
    events.append(dict(at=now(),path=path.relative_to(ROOT.parents[2]).as_posix(),write=int(writing),ok=int(allowed)))
    if not allowed:raise PermissionError(path.name)

def raw(name):
    p=ROOT/name
    b=p.read_bytes()
    inputs[str(name)]=digest(b)
    return b

def obj(name):return json.loads(raw(name))
def rows(name):return list(csv.DictReader(io.StringIO(raw(name).decode("utf-8-sig"))))
def rev(name):return "../T02-A_Review/"+name
def save(name,b):
    if record:
        with (D/name).open("xb") as f:f.write(b)
    else:
        need((D/name).read_bytes()==b,name+" changed")
def table(name,items):
    buf=io.StringIO(newline="")
    w=csv.DictWriter(buf,fieldnames=list(items[0]))
    w.writeheader()
    w.writerows(items)
    save(name,buf.getvalue().encode("utf-8-sig"))
def tally(name,ok,n):
    need(ok==n and n>0,(name,ok,n))
    checks.append(dict(check=name,passed=ok,n=n))
def reject(fn,reason):
    try:fn()
    except ValueError as err:return str(err)==reason
    return False

def scaling():
    # Only load approved source after the baseline manifest check.
    sys.path.insert(0,str(ROOT))
    from mechanics import Structure,physical
    m=obj("visible/model.json")
    c=obj("config.json")
    o=obj("visible/observations.json")
    layout=rows("layout.csv")
    need(physical(m)==c["approved"] and tuple(c["prefix"])==PREFIXES,"registration")
    s=Structure(m)
    scale=from_healthy(m,layout,s.u)
    need(np.array_equal(s.base,o["baseline"]) and tuple(o["nodes"])==scale.nodes,"healthy baseline")
    for sigma in (m["sigma_mm"],o["sigma_mm"],c["sigma_mm"],s.sigma):
        require_sigma(sigma)
    tally("registered_pairs",4,4)
    rr=obj(rev("static_benchmark_recheck.json"))
    need(max(abs(s.sigma-rr["sigma_mm_recomputed"]))<1e-12,"review sigma")
    sig=[]
    for n in PREFIXES:
        fixed=scale.for_prefix(m["sensors"][:n],declared=c["sigma_mm"])
        alt=np.maximum(.005*np.sqrt(np.mean(s.base[:n]**2,axis=0)),.01)
        if n!=72:
            need(reject(lambda:scale.for_prefix(m["sensors"][:n],declared=alt),
                        "registered sigma"),"subset calibration regression")
        for i,l in enumerate(LOADS):
            sig.append(dict(points=n,load=l,rms_full_mm=scale.rms_mm[i],sigma_mm=fixed[i],
                diff_scale_mm=np.sqrt(2)*fixed[i],if_recomputed_mm=alt[i],
                if_recomputed_change_pct=(alt[i]/fixed[i]-1)*100))
    table("sigma.csv",sig)
    tally("fixed_prefix_load",sum(row["sigma_mm"]==REGISTERED_MM[LOADS.index(row["load"])] for row in sig),12)
    tally("reject_reestimated_pair",5,5)
    bad=deepcopy(layout)
    bad[3]["free_row"]=bad[2]["free_row"]
    shifted=deepcopy(layout)
    shifted[4]["node"]=shifted[5]["node"]
    corrupt=s.u.copy()
    corrupt[0,0]=np.nan
    tests=[(lambda:from_healthy(m,layout,s.u[:8]),"complete FP64 solution"),
           (lambda:from_healthy(m,layout,corrupt),"complete FP64 solution"),
           (lambda:from_healthy(m,layout[:8],s.u),"all Z ranks"),
           (lambda:from_healthy(m,bad,s.u),"free Z coverage"),
           (lambda:from_healthy(m,shifted,s.u),"layout mapping"),
           (lambda:from_healthy(m,layout,s.u*1e3),"full nominal scale"),
           (lambda:scale.for_prefix(scale.nodes[:8],LOADS[::-1]),"load order"),
           (lambda:scale.for_prefix(scale.nodes[:8][::-1]),"physical order"),
           (lambda:scale.for_prefix(scale.nodes[:7]),"physical order"),
           (lambda:scale.for_prefix(scale.nodes,declared=REGISTERED_MM[::-1]),"registered sigma")]
    tally("invalid_input",sum(reject(*t) for t in tests),len(tests))
    return {"max_review_sigma_difference_mm":float(max(abs(s.sigma-rr["sigma_mm_recomputed"]))),
            "raw_order_C06_mm":float(.005*np.sqrt(np.mean((s.u[s.free%3==2]*1000.)**2,axis=0))[0])}

def reconcile():
    cases=rows("cases.csv")
    score=[v for v in cases if v["scope"]=="main"]
    review=rows(rev("recomputed_main_table.csv"))
    need(len(score)==len(set((v["d"],v["member"]) for v in score))==672,"case keys")
    need(len(set((r["group"],r["rate"]) for r in review))==9,"summary keys")
    for r in review:
        g=[v for v in score if r["group"] in (v["role"],"ALL_RATE","ALL_MAIN")
           and (r["rate"]=="ALL" or float(r["rate"])==float(v["d"]))]
        expected={"n":len(g),"unique_hit":sum(int(v["unique_hit"]) for v in g),
                  "top3_hit":sum(int(v["top_hit"]) for v in g),"ties":sum(int(v["group_n"])>1 for v in g),
                  "D0_le_1":sum(float(v["D0"])<=1 for v in g),
                  "D0_gt_1_D1_le_1":sum(float(v["D0"])>1>=float(v["D1"]) for v in g),
                  "D1_gt_1":sum(float(v["D1"])>1 for v in g)}
        need(all(int(r[k])==v for k,v in expected.items()),r["group"])
        for key,func in (("min",min),("median",np.median)):
            for k in ("D0","D1"):
                need(abs(func([float(v[k]) for v in g])-float(r[key+"_"+k]))<1e-9,k)
        need(abs(np.mean([float(v["d_abs_hit"]) for v in g])-float(r["mae_d"]))<1e-12,"mae")
    tally("matched_table_rows",len(review),9)
    third=obj(rev("third_load_recheck.json"))
    tally("third_improved",sum(int(r["improved"]) for r in rows("verification/third_load.csv")
                                if r["scope"]=="main"),third["main_672_improved"])
    re=rows(rev("reassembly_36_recheck.csv"))
    need({r["key"] for r in re}=={r["key"] for r in rows("reassembly/results.csv")} and len(re)==36,"reassembly")
    tally("independent_increment",sum(all(r[k+"_pass"]=="1" for k in ("u","uz","N","R")) for r in re),36)
    a=rows(rev("ansys_14_recheck.csv"))
    for metric,f,n in [("total","totals",14),("increment","increments",12)]:
        z=[r for r in a if r["metric"]==metric]
        orig={r["step"]:r for r in rows("ansys/"+f+".csv")}
        need(len(z)==len(orig)==n and set(orig)=={r["step"] for r in z},"step keys")
        cols=[("u","u_m"),("z72","z72_m"),("N_rec","N_rec_N"),("R","R_N"),("N_raw","N_raw_N")]
        tally("ansys_"+metric+"_verdicts",sum(r[k+"_pass"]==orig[r["step"]][j+"_pass"] for r in z for k,j in cols),n*5)
    tally("native_quantization",sum(np.count_nonzero(v[:,1].astype(np.float32)==v[:,2])
        for v in (np.loadtxt(io.BytesIO(raw("ansys/job/bar%02d.txt"%k))) for k in range(1,15))),4704)
    need(Counter(v["scope"] for v in rows("failures.csv"))=={"native_diagnostic":12,"relative_diagnostic":45},"diagnostic keys")
    p=[r for r in rows("results.csv") if r["scope"]=="primary"]
    tally("primary_checks",sum(v["passed"]==v["denominator"] and int(v["failed"])==0 for v in p),61)

def modal():
    ref=obj(rev("modal_recheck.json"))
    rows_m=[r for r in rows("modal/states.csv") if r["member"]]
    low=[r for r in rows_m if float(r["MAC"])<.99]
    need(len(low)==1 and low[0]["key"]=="m2_d25" and low[0]["order"]=="6","MAC flag")
    m=low[0]
    tally("damaged_pairing",sum(float(v["MAC"])>=.5 and float(v["MAC_margin"])>.05
                                and float(v["oriented_dot"])>0 for v in rows_m),108)
    detail=ref["m2_d25_mode6_detail"]
    need(abs(float(m["MAC"])-detail["MAC"])<1e-12 and
         abs(float(m["MAC_margin"])-np.diff(sorted(detail["MAC_row_H6"])[-2:])[0])<1e-12,"MAC recheck")
    diag={r["key"]+"/"+r["order"]:r for r in rows("modal/diagnostic.csv")}
    deriv={r["key"]+"/"+r["order"]:r for r in rows("modal/derivatives.csv")}
    flags=rows("modal/relative_flags.csv")
    need(len(diag)==len(deriv)==162 and set(diag)==set(deriv),"direction keys")
    strict={(name,k) for name in ("df","proj","dy") for k,v in deriv.items() if v[name+"_strict"]=="0"}
    need(len(strict)==len(flags)==45 and strict=={(v["test"],v["key"]) for v in flags},"flag keys")
    tally("mixed_criteria",sum(v[name+"_pass"]=="1" for name in ("df","proj","dy") for v in deriv.values()),486)
    out=[]
    for v in flags:
        key=v["key"]
        r=diag[key]
        odd=float(r["odd_shape_error"])<1e-9 and float(r["abs_axial_extension"])<1e-12
        name="antisymmetry" if odd else "raw_frequency_cancellation"
        need(name==r["diagnosis"] and v["test"] in r["flags"].split("|"),key)
        need(odd or (v["test"]=="df" and deriv[key]["proj_strict"]=="1" and deriv[key]["dy_strict"]=="1"),key)
        out.append(dict(key=key,test=v["test"],member=r["member"],order=r["order"],
            original_prefix_label="rod102_antisymmetry" if key.startswith("m102_") else "other",
            diagnosis=name,misassigned=int(not odd and key.startswith("m102_")),
            scheme="right_2nd" if float(deriv[key]["d"])==0 else "central",
            odd_shape_error=r["odd_shape_error"],abs_axial_extension=r["abs_axial_extension"],
            rel_error_fine=v["rel_error_fine"],pass_with_floor=v["pass_with_floor"]))
    orig=Counter(v["original_prefix_label"]+"_"+v["test"] for v in out)
    need(orig==ref["t02a_relative_flags_breakdown"],"review key rule")
    counts=Counter(v["diagnosis"] for v in out)
    need(counts==dict(antisymmetry=27,raw_frequency_cancellation=18),"counts")
    table("modal_flags.csv",out)
    changes={}
    for who,p in [("execution","modal/compare.json"),("review",rev("modal_compare_replay_out.json"))]:
        rep=obj(p)
        diff=rep["confirmation"]["derivatives.csv"]["differing_keys"]
        need(all(not a for k,a in diff.items() if k!="df_strict"),"unexpected changed criteria")
        changes[who]={k.split("/")[0]+"/"+k.split("/")[-1] for k in diff["df_strict"]}
        need(len(strict ^ {("df",key) for key in changes[who]})==rep["run"]["relative_flags"],"rerun count")
    table("replay_keys.csv",[dict(key=k,first_flag=int(("df",k) in strict),
            execution_changed=int(k in changes["execution"]),review_changed=int(k in changes["review"]))
            for k in sorted(set.union(*changes.values()))])
    return dict(health_to_damage_MAC=float(m["MAC"]),MAC_margin=float(m["MAC_margin"]),
        max_MAC_difference_review_json=ref["max_mac_diff_vs_t02a"],corrected_flag_counts=dict(counts),
        reassigned=sum(v["misassigned"] for v in out),overlap=len(set.intersection(*changes.values())),
        union=len(set.union(*changes.values())),ANSYS_modal="not performed")

def main():
    sys.addaudithook(audit)
    np.eye(3)@np.eye(3)
    before=threadpoolctl.threadpool_info()
    tally("base_files",len(reviewed()),272)
    tests=["ansys/job/.ansys/example","ansys/job/.ANSYS/example","../extra","a//b",
           "a/__pycache__/x","sample.pyc","/absolute","F:/other"]
    tally("invalid_package_path",sum(reject(lambda:safe(k),"excluded or unsafe entry") for k in tests),len(tests))
    for name in SOURCES:
        raw(rev(name))
    stats=scaling()
    reconcile()
    stats.update(modal())
    table("checks.csv",checks)
    save("summary.json",(json.dumps(stats,indent=2)+"\n").encode())
    after=threadpoolctl.threadpool_info()
    need(before and after and all(p["num_threads"]==1 for p in before+after),"single thread")
    if record:
        table("access.csv",list(events))
        data=dict(start=started,end=now(),seconds=time.perf_counter()-start,python=sys.version,
                  numpy=np.__version__,scipy=scipy.__version__,cmd=[sys.executable,"-I","-B","feedback/check.py","--record"],
                  platform=platform.platform(),before=before,after=after,inputs=inputs,
                  scripts={p.name:digest(p.read_bytes()) for p in D.glob("*.py")})
        save("run.json",(json.dumps(data,indent=2)+"\n").encode())
    print("OK",len(checks),stats)
if __name__=="__main__":
    main()
