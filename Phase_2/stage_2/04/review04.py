"""Regression tests for the two 04 review cases. No inference or test label reads."""
from importlib.util import module_from_spec,spec_from_file_location
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path

import exam,score,tables,evidence,paired_E
from exam import (Library,HD,H,Q,L,O,check,digest,file,groups,load,need,np,pc,rows,save,savecsv,unpack)
from scope04 import parent_records,validate_cases,validate_pairs


def original(name):
    path=O/"review/original"/(name+".py")
    need(digest(path)==load("review/before.json")["original"][path.name],"original "+name)
    spec=spec_from_file_location("original_"+name,path)
    module=module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def old_summary(old,tag,records):
    # Capture the single dev panel in memory, before the old overall population check.
    captured={}
    class Captured(Exception):pass
    def emit(name,data):
        captured[name]=data
        if name=="tables/paired.csv":raise Captured
    with patch.object(old,"L",dict(L,test=[tag],C=[])),patch.object(old,"rows",lambda p:records),patch.object(old,"savecsv",emit):
        try:old.publishing()
        except Captured:pass
    def get(panel,**tests):
        z,=[r for r in captured["tables/"+panel+".csv"] if r["panel"]=="A" and r["subset"]=="all"
            and all(r[k]==v for k,v in tests.items())]
        return z
    a=get("ABCD",method="0aH_130")
    return dict(H=get("by_seed",model="0aH_130_29")["E"],P=get("by_seed",model="0aP_130_29")["E"],
            P_minus_H_pp=100*get("paired",left="0aH_130",right="0aP_130",seed=29)["value"],
            reported_loads=a["loads"],reported_failures=a["failed"],executions=a["executions"])


def development():
    old_exam=original("exam");old_score=original("score");old_score.check=old_exam.check
    old_tables=original("tables")
    tag="dev_F1_S1_01";dev=Library("dev");x=dev.inputs(tag);truth=dev.targets(tag)
    saved={s:unpack("dev/check_"+s+".npz") for s in groups(tag)}
    data,pairs=score.one(tag,x,truth,saved)
    baseline,basepairs=old_score.one(tag,x,truth,saved)
    need(data==baseline and pairs==basepairs,"clean dev score changed")
    validate_pairs(tag,pairs,validate_cases(tag,data))
    hkey=next(i for i,r in enumerate(data) if r["model"]=="0aH_130_29" and r["key"]==H[31])
    need(data[hkey]["key"].endswith("C24"),"fixture")
    minus=data[:hkey]+data[hkey+1:]
    good=old_summary(old_tables,tag,data);bad=old_summary(old_tables,tag,minus)
    need(good["P_minus_H_pp"]<0<bad["P_minus_H_pp"] and bad["executions"]==89,"sign not reversed")
    rejected={}
    def rejects(name,action,fragment):
        try:action()
        except ValueError as exc:
            need(fragment in str(exc),str(exc));rejected[name]=str(exc)
        else:raise AssertionError("accepted "+name)
    rejects("missing_C24",lambda:validate_cases(tag,minus),"missing case")
    rejects("duplicate",lambda:validate_cases(tag,data+[data[hkey]]),"duplicate")
    for col,value,fragment in [("seed",47,"seed"),("key",H[30],"duplicate"),("state","M1","case"),
                               ("model","wrong_arm","case"),("tag","dev_C1_S1_02","parent"),("group","D","group")]:
        altered=data.copy();altered[hkey]=dict(data[hkey],**{col:value})
        rejects("wrong_"+col,lambda:validate_cases(tag,altered),fragment)
    rejects("missing_increment",lambda:validate_pairs(tag,pairs[:-1],validate_cases(tag,data)),"missing increment")
    # A failed C24 stays in the intended 30. Its counterpart is also left out of this contrast.
    def values(model):
        return {r["key"]:r["E"] for r in data if r["model"]==model and r["group"]=="A"}
    left=values("0aH_130_29");right=values("0aP_130_29")
    left[H[31]]=None
    diff,n=tables.common_difference(left,right)
    want=np.mean([right[k]-left[k] for k in left if left[k] is not None])
    need(n==29 and tables.load_count([left,right])==30 and abs(want-diff)<1e-14,"common loads")
    need(tables.common_difference(dict.fromkeys(left),right)==(None,0),"empty joint")
    rejects("mismatched_loads",lambda:tables.common_difference(dict(list(left.items())[:-1]),right),"mismatch")
    h=saved["H"];idx=list(h["models"]).index(pc("eps6",47));j=list(h["keys"]).index(HD)
    other=list(h["models"]).index(pc("T20",47))
    def trial(state,altered):
        test={**saved,state:altered}
        a,b=score.one(tag,x,truth,test)
        validate_pairs(tag,b,validate_cases(tag,a))
        row,=[r for r in a if not r["valid"]];failed=[r for r in b if not r["eligible"]]
        need(len(a)==1530 and len(b)==1080 and not any(r["win"] for r in failed),"failure count")
        return dict(state=state,model=row["model"],key=row["key"],stored=row["residual"],
            measured=row["equil"],reason=row["failure"],excluded_channels=len(failed))
    wrong={k:v.copy() for k,v in h.items()}
    for q in Q:wrong[q][idx,j]=h[q][other,j]
    old,inc=old_score.one(tag,x,truth,{**saved,"H":wrong})
    old_channels=[r for r in inc if r["model"]==pc("eps6",47) and r["case"]=="C06"]
    need(all(r["valid"] for r in old) and len(old_channels)==18 and all(r["eligible"] for r in old_channels),"old behavior")
    rejects("wrong_vector",lambda:check(tag,"H",x,wrong),"residual")
    cases=[trial("H",wrong)]
    need(cases[0]["excluded_channels"]==18 and .53<cases[0]["measured"]<.54,"wrong vector propagation")
    # Same decision, wrong residual. And a disagreement only in the declared success flag.
    off={**h,"res":h["res"].copy()};off["res"][idx,j]*=.5
    flag={**h,"ok":h["ok"].copy()};flag["ok"][idx,j]=False
    cases.extend([trial("H",off),trial("H",flag)])
    need(not exam.residual_match(1e-6,1.000001e-6) and exam.residual_match(1e-6,1e-6),"decision boundary")
    d=saved["M1"];di=list(d["models"]).index(pc("eps6",47));dj=list(d["keys"]).index("M1__direct_combo__C06")
    altered={**d,"u":d["u"].copy()};altered["u"][di,dj]=d["u"][list(d["models"]).index(pc("T20",47)),dj]
    cases.append(trial("M1",altered))
    need([r["excluded_channels"] for r in cases]==[18,18,18,3],"pair propagation")
    return dict(tag=tag,normal=len(data),increment=len(pairs),clean_unchanged=True,
        original=good,original_missing=bad,rejected=rejected,registered_failure=dict(total=30,common=n,delta_pp=100*diff),
        original_eligible=len(old_channels),original_wins=sum(r["win"] for r in old_channels),invalidated=cases)


def audit_scores():
    count=delta=total=cross=failures=0;peak=0.
    for t in L["test"]+L["C"]:
        scores,pairs=parent_records(t);count+=len(scores);delta+=len(pairs)
        for r in scores:
            failures+=1-int(r["valid"])
            if "_eps6_" not in r["model"]:continue
            total+=1
            a,b=float(r["residual"]),float(r["equil"])
            peak=max(peak,abs(a-b));cross+=int((a<=1e-6)!=(b<=1e-6))
    need((count,delta,total,cross,failures)==(78900,70200,9688,0,0),"formal scope")
    return dict(parents=len(L["test"]+L["C"]),responses=count,increments=delta,eps6=total,max_abs=peak,
                threshold_crossings=cross,formal_failures=failures)


def compare_tables():
    # Rebuild from already scored rows in a separate temporary directory.
    old=load("review/before.json")["files"];checked={}
    old["failures/A_tail.csv"]=digest("failures/A_tail.csv")
    with TemporaryDirectory(dir=O/"review") as folder:
        def emit(name,records):
            if name=="review/paired_scope.csv":
                need(all(r["expected"]==r["common"] for r in records),"common sample")
                savecsv(name,records);return
            path=Path(folder)/name;savecsv(path,records)
            need(digest(path)==old[name],name+" changed")
            checked[name]=digest(path)
        with patch.object(tables,"savecsv",emit),patch.object(evidence,"savecsv",emit),patch.object(paired_E,"savecsv",emit),patch.object(evidence,"save",lambda p,v:None):
            tables.publishing();tables.increments();evidence.responses();paired_E.main()
    return checked


if __name__=="__main__":
    access=digest("../02/access.jsonl")
    dev=development();print("dev",dev["original"],dev["original_missing"],flush=True)
    current=audit_scores();print(current,flush=True)
    checked=compare_tables()
    before=load("review/before.json")
    need(all(digest(p)==h for p,h in before["files"].items() if p!="../02/access.jsonl"),"prior results changed")
    need(access==digest("../02/access.jsonl"),"02 access changed during regression")
    save("review/regression.json",dict(development=dev,formal=current,identical=checked,originals_unchanged=True))
    print("Identical regenerated files:",len(checked))
