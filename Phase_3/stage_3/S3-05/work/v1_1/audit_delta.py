"""Read-only S3-05 1.1 checks. Only the plan, review aggregates and cited texts."""
import csv
import json
from hashlib import sha256
from pathlib import Path
from statistics import median
from math import isclose

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
PHASE = HERE.parents[3]
REVIEW = BASE.parent / "review"

def check(ok, why):
    if not ok:
        raise ValueError(why)

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

def obj(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def table(path, key):
    with path.open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    check(rows and all(None not in x and all(x.values()) for x in rows),str(path))
    bykey={x[key]:x for x in rows}
    check(len(rows)==len(bykey),"duplicate "+str(path))
    return bykey

def verify_inputs():
    manifest=obj(HERE/"delivery.json")
    for name,sha in manifest["sha256"].items():
        check(Path(name).name==name and digest(HERE/name)==sha,name)
    inputs=table(HERE/"access.csv","id")
    for key,rec in inputs.items():
        path=(PHASE/rec["relative_to_Phase_3"]).resolve()
        check(PHASE in path.parents and (path.suffix in {".md",".py",".json",".csv"} or
              (path==BASE/"frontier.svg" and rec["mode"]=="digest_only")),key)
        check(digest(path)==rec["sha256"],key+" changed")
    check("B06" in inputs["L01"]["scope"],"B06 access")
    base=obj(BASE/"delivery.json")
    for name,sha in base["sha256"].items():
        check(Path(name).name==name and digest(BASE/name)==sha,name+" base version")
    print("verified source records",len(inputs),"unchanged parent files",len(base["sha256"]))

def merged(name,key,replace):
    original=table(BASE/name,key)
    patch=table(HERE/name,key)
    check(original.keys() & patch.keys()==set(replace),"unplanned replacement "+name)
    check(list(next(iter(original.values())))==list(next(iter(patch.values()))),"header "+name)
    return {**original,**patch}

def check_delta():
    designs=merged("designs.csv","id",[])
    pairs=merged("paired.csv","pair_id",["N2_N1"])
    gaps=merged("failures.csv","id",["G06","G08","G12","G15","G16"])
    check((len(designs),len(pairs),len(gaps))==(33,52,16),"merged counts")
    check("B06" in gaps["G12"]["release_check"],"B06 coverage")
    check(designs["P_opt"]["account"]=="B2" and designs["P_opt"]["load_recipe"]=="C06+WX","WX")
    wanted={"main":("J","R"),"load_P":("J","P"),"opt_load":("J","P_opt"),
            "opt_station":("P_opt","R"),"order_condition":("P","P_opt")}
    for a in "RJ":
        for k in ("1","2","4"):
            log=a+"G"+k
            lin=a+"S"+k
            for field in ("account","order_recipe","mask_rule","load_recipe"):
                check(designs[log][field]==designs[lin][field],(log,field))
            check(designs[log]["account"]=="M"+k,log+" budget")
            wanted[a+"_log_"+k]=(log,a)
            wanted[a+"_rule_"+k]=(log,lin)
    for key,(a,b) in wanted.items():
        p=pairs[key]
        check((p["new"],p["ref"],p["scope"])==(a,b,"N0:clean"),key)
    for p in pairs.values():
        if p["operation"]=="difference":
            check({p["new"],p["ref"]}<=designs.keys(),p["pair_id"])
    check([p["pair_id"] for p in pairs.values() if "唯一确认" in p["decision"]]==["main"],"primary")
    print("effective registers",len(designs),len(pairs),len(gaps))

def tail(k,q):
    # Sum C(n,i)*(q-1)**(n-i) / q**n exactly for i=0..k.
    n=60000
    c=s=1
    for i in range(1,k+1):
        c=c*(n-i+1)//i
        s=s*(q-1)+c
    numerator=s*pow(q-1,n-k)
    denominator=pow(q,n)
    return 160*numerator<=denominator,numerator/denominator

def summaries():
    review=obj(REVIEW/"independent_plan_audit.json")
    first=review["part1_static_and_integrity"]
    cp=first["clopper_pearson_thresholds_60k"]
    check(cp["tail"]==1/160,"tail")
    f=cp["max_f_for_alpha_upper_le_5pct"]
    h=cp["min_hits_for_R3_lower_ge_80pct"]
    check((f,h)==(2866,48245),"reported boundaries")
    for k,q,ok in [(f,20,True),(f+1,20,False),(60000-h,5,True),(60001-h,5,False)]:
        test,p=tail(k,q)
        check(test==ok,(k,q))
        print("binomial",k,q,p,ok)
    by=first["subgroup_expected_counts_60k"]["by_graph"]
    check(set(by)=={"G"+str(i) for i in range(25,35)},"graphs")
    check(sum(r["n_blind99"] for r in by.values())==99 and
          [g for g in by if not by[g]["n_blind99"]]==["G32"],"weak role")
    for field,expected in [("n_blind99",399.07),("n_end_web",1378.88)]:
        x=sum(2000*r[field]/r["n_web"] for r in by.values())
        check(round(x,2)==expected,field)
        print("expected only",field,x)
    for graph,strong,allch in [("G26",74.6,71.9),("G34",81.2,73.6)]:
        s=review["part2_smallest_G26_and_largest_G34"][graph]["channel_S_scale_R_baseline"]
        raw=s["strain_top_4_self_rod_share"]
        m=100*median(raw)
        a=100*s["strain_median_self_rod_share"]
        check(len(raw)==4 and round(m,1)==strong and round(a,1)==allch,graph)
        print(graph,"top4 and all channel medians (%)",m,a)
    third=review["part3_four_counterexamples"]
    leaks=third["ce3_zonal_and_bias"]["different_opposite_per_load_2sigma_leaks"]
    check(isclose(leaks["N2_3col_norm"],14.530708408120548) and leaks["N2_6col_norm"]<1e-12,"opposite")
    ce=third["ce4_damage_collinear_and_retention"]
    trap=ce["float64_residue_trap"]
    check(trap["scorer_raw_s0"]>0 and trap["scorer_clean_s0"]==0,"residue")
    for prefix in ("raw","clean"):
        for key in ("leader","point"):
            check(trap["scorer_"+prefix+"_"+key] is None,"no observed false update")
    sweep=ce["angle_sweep"]
    print("eta max errors without/with zero",max(x["abs_err"] for x in sweep if x["theta_rad"]),max(x["abs_err"] for x in sweep))
    fourth=review["part4_bounds_retention_and_transitions"]
    old=fourth["retention_csv_10_graphs"]
    check(old["den_le_1e30_actual_count_across_18128"]==0 and old["min_den_across_18128"]>1e-30,"denominator")
    pil=table(BASE/"pilot.csv","layout")
    trans=fourth["member_by_member_transitions_d10"]
    check(len(trans)==4,"migration coverage")
    for key,t in trans.items():
        layout=key.split("_to_")[1]
        full=t["ALL_18128"]
        parts=[t[x] for x in ("end_web_500","inner_web_8564","upper_chord_4820","lower_chord_4244")]
        for field,val in full.items():
            check(sum(x[field] for x in parts)==val,(key,field))
        check(t["lower_chord_4244"]["rescued_gain"]==0,"pure displacement only")
        for x in t.values():
            gain=x["rescued_gain"]
            loss=x["newly_degraded_loss"]
            check(x["orig_low"]==gain+x["stay_low"] and x["new_low"]==loss+x["stay_low"]
                  and x["net_low_delta"]==loss-gain and x["n"]==x["stay_low"]+x["stay_high"]+gain+loss,key)
        check(full["new_low"]==int(pil[layout]["lowD_10"]) and
              t["blind_99"]["rescued_gain"]==int(pil[layout]["above_or_equal_from_weak"]),key)
        print("review aggregates",layout,full["rescued_gain"],full["newly_degraded_loss"],full["net_low_delta"])
    check(set(fourth["continuous_upper_bounds"]) & {"skew30","skew45","skew60","swap_WY","swap_AsymY"}
          =={"skew30","swap_WY","swap_AsymY"},"review bound coverage")

if __name__=="__main__":
    verify_inputs()
    check_delta()
    summaries()
    print("Static consistency only. No stream, model or case was run.")
