"""Publication matrix from 02 public QC, 04 cold receipts and committed LU outputs only."""
from pathlib import Path
import csv,json,numpy as np
from collections import defaultdict
O=Path(__file__).resolve().parent
B=O.parent/"02"
def read(p):
    with open(p,encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def save(name,rows):
    d=O/"tables";d.mkdir(exist_ok=True)
    with (d/(name+".csv")).open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader();w.writerows(rows)
def physical():
    data=[r for r in read(B/"states.csv") if r["scope"] in ("main","control")]
    H={r["tag"]:r for r in data if r["mode"]=="H"}
    mech=read(B/"mechanism.csv");table=[]
    for m in "HMAG":
        s=[r for r in data if r["mode"]==m]
        def change(key):return [float(i[key])-float(H[i["tag"]][key]) for i in s]
        dm=change("mass_kg");dw=change("weight_N")
        table.append(dict(mode=m,states=len(s),parents=len(H),E_ratio="1-d" if m=="M" else "1",
             area_ratio="1-d" if m in "AG" else "1",EA_ratio="1" if m=="H" else "1-d",
             mass_change="−d m_e" if m in "AG" else "0",force_change="−α d w_e" if m=="G" else "0",
             delta_mass_kg_min=min(dm),delta_mass_kg_max=max(dm),delta_weight_Z_N_min=min(dw),delta_weight_Z_N_max=max(dw)))
    save("2-1",table)
    controls=[]
    for c,k in [("MA","C06"),("MA","W+X"),("GA","W+X")]:
        s=[i for i in mech if i["check"]==c and i["load_id"]==k]
        controls.append(dict(pair=c,load=k,alpha=int(k=="C06"),passed=sum(i["passed"]=="True" for i in s),
                             channels=len(s),max_rel=max(float(i["rel"]) for i in s)))
    save("2-1_controls",controls)
    jobs=read(B/"apdl/jobs.csv");cold=read(O/"mapdl/means.csv");p=read(B/"parents.csv")
    assert len({r["parent"] for r in p})==len(p)==200
    lock=json.loads((O/"lock.json").read_bytes());a=[]
    for f in ["F1","C1","C2"]:
        for scale in ["S1","S2","S3","S4","S5"]:
            cell=[i for i in p if i["family"]==f and i["scale"]==scale];tags={i["seat_id"] for i in cell}
            j=[i for i in jobs if i["tag"] in tags];k=[i for i in cold if i["tag"] in tags]
            n=sum(int(i["steps"]) for i in j);h=sum(int(i["n"])*int(i["reps"]) for i in k)
            r=dict(family=f,scale=scale,parents=len(cell),**{z:sum(i["role"]==z for i in cell) for z in ("train","dev","test")})
            a.append(dict(**r,FE=len(cell),A_cases=30*r["test"],B_cases=30*r["test"] if scale>="S3" else 0,
                C_new=len(tags.intersection(lock["C"])),D_new=r["test"],E_bars=sum(int(i["bars"]) for i in cell if i["seat_id"] in lock["E"]),
                MAPDL02="|".join(sorted({i["tag"] for i in j})),static02=len(j),steps02=n,channels02=3*n,
                modes02=sum(i["modal"]=="True" for i in j),
                MAPDL04="|".join(sorted({i["tag"] for i in k})),starts04=sum(int(i["reps"]) for i in k),
                steps04=h,channels04=h*3,APDL_FE_unique=len({i["tag"] for i in j+k}),APDL_test=0,MST=0))
    save("2-2",a)
    assert sum(i["APDL_FE_unique"] for i in a)==12 and sum(i["E_bars"] for i in a)==26320
    new=read(B/"new_loads.csv")
    assert len(new)==49 and all(min(float(r["eta"]),float(r["eta_raw"]))>=.3 and r["independent_source"]=="True" for r in new)
    save("CD_loads",new)
    save("D_external",[dict(domain=t,verified_parents=0,proof="",E="",status="未覆盖") for t in ("F2","C3","MST")])
    print(table,controls)
def zeros():
    # Numerical zero and weak axial force are diagnostics only, never filters for E.
    values=[]
    for tag in json.loads((O/"lock.json").read_bytes())["test"]:
        with np.load(O/f"predictions/{tag}/H.npz") as p:
            i=list(p["models"]).index("LU");N=p["N"][i];keys=p["keys"]
        for j,k in enumerate(keys):
            if "reconstructed_combo" not in k and "basis" not in k:continue
            a=abs(N[j]);mx=max(a)
            values.append(dict(tag=tag,key=k,group="A" if "combo" in k else "basis",bars=len(a),
                      exact_zero=int((a==0).sum()),below_1e_6N=int((a<=1e-6).sum()),below_1e_3peak=int((a<=.001*mx).sum()),
                      min_abs_N=min(a),max_abs_N=mx))
    save("2-1_zero_force",values)
    for cat in ("A","basis"):
        print(cat,{k:sum(i[k] for i in values if i["group"]==cat) for k in ("bars","exact_zero","below_1e_6N","below_1e_3peak")})
if __name__=="__main__":physical();zeros()
