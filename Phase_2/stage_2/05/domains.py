"""Read only the archived *scalar* scores. Never load the 04 vectors or rescore."""
from records05 import *
from collections import defaultdict
from statistics import fmean
from itertools import product

LOCK=ROOT.parent/"04"
METHODS=("LU","0aP_130","0bP_130","1aP_130","1bP_130","Classic_T20","Arm2_T20","Classic_eps6","Arm2_eps6")
def method(r):
    m=r["model"]
    return m if m=="LU" else m.rsplit("_",1)[0]
def bucket(r):
    state=r["state"]
    group=r["group"]
    if group=="A":return "template","H","C01-C30"
    if group=="D":return "new_parent","H","point_Z"
    if group=="C":
        return "known_"+state,"H",r["key"].split("__",1)[1]
    if group=="E":
        return ("region" if state.startswith("region") else "single"),state.split("_")[-1][0],r["key"].split("__")[-1]
    return None
def mean(rows,k):
    v=[float(r[k]) for r in rows if r.get(k) not in (None,"")]
    return fmean(v) if v else None
def avg(rows,k):
    groups=defaultdict(list)
    for r in rows:groups[r["tag"]].append(r)
    valid=[x for group in groups.values() if (x:=mean(group,k)) is not None]
    return fmean(valid) if valid else None
def count(rows,k):
    return sum(int(r[k]) for r in rows)
def build():
    lock=json.loads((LOCK/"lock.json").read_bytes())
    out=[]; totals=defaultdict(list);pairs=defaultdict(list);bars=defaultdict(list)
    for tag in sorted(set(lock["test"])|set(lock["C"])):
        keys={}
        for r in read(LOCK/"cases"/(tag+".csv")):
            m=method(r);b=bucket(r)
            if m not in METHODS or b is None:continue
            k=m,r["family"],r["scale"],*b
            keys[(r["model"],r["key"])]=k
            need(r["valid"]=="1" and r["tag"]==tag,"unexpected scalar record")
            totals[k].append({i:r[i] for i in ("tag","u","N","R","pass2_u","pass2_N","pass2_R")})
        if tag in lock["test"]:
            for r in read(LOCK/"pairs"/(tag+".csv")):
                if method(r) not in METHODS:continue
                k=keys[(r["model"],r["key"])]
                pairs[k,r["q"]].append({i:r[i] for i in ("tag","strong","eligible","win","relative","absolute")})
    for tag in sorted(lock["E"]):
        for r in read(LOCK/"bars"/tag/"parents.csv"):
            if r["role"]=="all" and method(r) in METHODS:
                bars[method(r),r["family"],r["scale"],r["mode"],r["q"],r["d"]].append(r)
    def assessment(m,observed):
        if not observed:return "证据不足"
        if m=="LU":return "通过"
        return "受限通过" if m.endswith("eps6") else "未通过"
    for k,rows in sorted(totals.items()):
        m,fam,sc,source,mode,load=k
        for q in "uNR":
            group=pairs.get((k,q),[])
            need(len(group)==(len(rows) if mode!="H" else 0),"unpaired record")
            strong=[r for r in group if r["strong"]=="1"]
            valid=[r for r in strong if r["eligible"]=="1"]
            weak=[r for r in group if r["strong"]=="0"]
            out.append(dict(method=m,family=fam,scale=sc,scope=source,mechanism=mode,load=load,q=q,
                parents=len({r["tag"] for r in rows}),executions=len(rows),total_rel=avg(rows,q),
                pass2=count(rows,"pass2_"+q),total_policy=assessment(m,True),
                pairs=len(group),strong=len(strong),strong_valid=len(valid),weak=len(weak),wins=count(valid,"win"),
                delta_rel=avg(valid,"relative"),weak_abs=avg(weak,"absolute"),
                delta_policy=assessment(m,len(valid)),gradient_policy="证据不足"))
    for k,rows in sorted(bars.items()):
        m,fam,sc,mode,q,d=k
        valid=count(rows,"strong_valid");n=count(rows,"total");strong=count(rows,"strong")
        need(len({r["tag"] for r in rows})==1 and len(rows)==(1 if m in ("LU","Classic_T20") else 3),"full-bar cells")
        out.append(dict(method=m,family=fam,scale=sc,scope="all_rods",mechanism=mode,load="C06",q=q,
            parents=1,executions=n,total_policy="证据不足",d=d,strong=strong,strong_valid=valid,weak=n-strong,
            delta_policy=assessment(m,strong if float(d)==0 else False),
            delta_rel=avg(rows,"relative") if float(d)==0 else None,weak_abs=avg(rows,"weak_abs") if float(d)==0 else None,
            wins=count(rows,"wins") if float(d)==0 else None,negative=count(rows,"negative"),good90=count(rows,"good90"),
            cos=avg(rows,"cos"),ratio=avg(rows,"ratio"),gradient_policy=("受限通过" if m=="LU" and valid else assessment(m,valid))))
    need(len(bars)==7*15*2*3*2 and sum(r["executions"] for r in out if r["scope"]=="template")==1200*21*3,"domain coverage")
    # Match the published all-parent totals after undoing the stratification.
    for r in read(ROOT/"evidence/totals.csv"):
        if r["method"] in METHODS and r["panel"]=="A" and r["subset"]=="all":
            for q in "uNR":
                a=[z for z in out if z["q"]==q and z["method"]==r["method"] and z["scope"]=="template"]
                value=sum(z["total_rel"]*z["parents"] for z in a)/40
                need(abs(value-float(r[q]))<1e-12 and sum(z["pass2"] for z in a)==int(r["pass2_"+q]),"A control")
    return out
if __name__=="__main__":
    rows=build()
    write(OUT/"applicability.csv",rows)
    print(len(rows),"scope rows")
