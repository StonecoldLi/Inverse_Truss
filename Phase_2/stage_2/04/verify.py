"""Read-only audit. Never unlock 02 files, start predictors, join responses or refit."""
from tables import *
def audit(full=False):
    lockcheck()
    times=[];tags=L["test"]+L["C"];meta=load("preregistered.json");s=load("scoring.json")
    p=load("predictions.json");end=load("complete.json")
    def hashes(h):
        for name,want in h.items():need(digest(name)==want,"digest "+name)
    need(digest("lock.json")==meta["lock"]==p["lock"]==load("dev/guards.json")["lock"],"lock")
    need(digest("decision.csv")==L["decision"] and digest("input_hashes.json")==p["inputs"],"lock files")
    need(s["receipt"]==digest("predictions.json") and end["receipt"]==digest("scoring.json"),"receipts")
    # Check the exact files used in December's frozen run, and the replacement
    # sources separately. Never rewrite the registration or scoring receipts.
    old=load("review/before.json")
    hashes({"review/original/"+f:h for f,h in old["original"].items()})
    for code in (meta["registration"]["code"],s["scorer"]):
        hashes({("review/original/"+f if f in ("exam.py","score.py") else f):h for f,h in code.items()})
    hashes({k:h for k,h in old["files"].items() if k!="../02/access.jsonl"})
    hashes(load("review/revision.json")["files"])
    for item in (L["locked"],meta["time"],p["time"],s["time"]):times.append(datetime.datetime.fromisoformat(item))
    need(times==sorted(times),"chronology")
    expect={r["path"]:r["sha256"] for r in rows(B2/"archives.csv") if r["protected"]=="True" and
            ((r["tag"] in L["C"] and r["kind"].startswith("table_C_")) or r["tag"] in L["test"])}
    access=[json.loads(i) for i in (B2/"access.jsonl").read_text(encoding="utf-8-sig").splitlines() if "final_score" in i]
    need(len(access)==len(expect)==288 and {r["path"]:r["hash"] for r in access}==expect,"archive access")
    for r in access:
        t=datetime.datetime.strptime(r["time"],"%Y-%m-%dT%H:%M:%S%z")
        need((times[1].replace(microsecond=0)<=t<times[2]) if "_x.npz" in r["path"] else t>=times[3].replace(microsecond=0),"archive timing")
    need(set(end["tags"])==set(p["tags"])==set(tags) and set(s["probe"])==set(L["E"]),"roster")
    n=inc=bad=archives=0
    hashes({"inputs/"+t+".npz":v for t,v in load("input_hashes.json").items()})
    for t in tags:
        f="score/"+t+".json";need(digest(f)==end["tags"][t],"score receipt")
        r=load(f);data,delta=parent_records(t)
        need((len(data),len(delta),sum(1-int(i["valid"]) for i in data))==
             (r["n"],r["delta"],r["invalid"]),"row counts "+t)
        n+=r["n"];inc+=r["delta"];bad+=r["invalid"]
        expected=sum(len(keys)*len(roster(t,k)[1]) for k,keys in groups(t).items())
        need(r["n"]==expected,"response coverage "+t)
        archives+=len(groups(t))
        need(len(p["tags"][t])==len(groups(t))+int(t in L["E"]),"number of states")
        if full:hashes(p["tags"][t])
        if t in L["E"]:
            probe="probe/"+t+"/manifest.json";direction="directions/"+t+"/manifest.json"
            need(s["probe"][t]==digest(probe) and digest(direction)==p["tags"][t][direction],"direction manifests")
            if full:
                hashes(load(probe)["files"]);hashes(load(direction)["files"])
    need((n,inc)==(78900,70200),"scores")
    print("Formal join checked",dict(prediction_states=archives,response_rows=n,delta_channels=inc,invalid=bad,archives=len(access),full=full),flush=True)
    revision=load("review/regression.json")
    need(revision["formal"]["responses"]==n and revision["formal"]["increments"]==inc and
         revision["formal"]["threshold_crossings"]==0 and revision["formal"]["eps6"]==9688,"review regression")
    hashes(revision["identical"])
    need(all(int(i["excluded"])==0 and i["expected"]==i["common"]
             for i in rows(O/"review/paired_scope.csv")),"pair counts")
def final():
    a=rows(O/"tables/ABCD.csv")
    for panel,cases in dict(A=1200,A24=960,A6=240,B=780,D=40,C_new=9,C_support=9,C_rise095_follow=6,C_rise095_fixed=6,C_rise105_follow=6,C_rise105_fixed=6).items():
        v=[r for r in a if r["panel"]==panel and r["subset"]=="all"]
        need(len(v)==(3 if panel=="B" else 12) and all(int(r["loads"])==cases for r in v),"panel "+panel)
    dur=rows(O/"tables/3-1.csv");need(len(dur)==88 and sum(int(i["reps"]) for i in dur)==1624,"timing")
    need(len(rows(O/"tables/2-2.csv"))==15,"matrix")
    for t in L["E"]:
        m=load(f"bars/{t}/done.json")
        need(m["fd"]==936 and m["total"]==1248,"count")
        for name,h in m["files"].items():need(digest(name)==h,name)
    direction=rows(O/"tables/3-2.csv")
    need(sum(int(r["total"]) for r in direction)==8211840 and len(direction)==120,"all bars")
    need(all(int(r["wins"])<=int(r["strong"])<=int(r["total"]) and int(r["negative"])<=int(r["strong_valid"])<=int(r["strong"]) for r in direction),"denominators")
    d=load("direction_report.json")
    need(d["n"]==105280 and d["FD"]==14040 and d["max_rank_residual"]<1.e-9,"directions")
    need(len(rows(O/"tables/paired_E.csv"))>0,"paired")
    fd=rows(O/"failures/FD.csv")
    index=rows(O/"failures/vector_index.csv")
    need(len(fd)==d["failed"]==sum(r["reason"]=="FD" for r in index),"FD vector count")
    for i in index:
        need(digest(i["file"])==i["hash"],"vector file")
        z=unpack(i["file"])
        need(all(v.shape==z["index"].shape and np.isfinite(v).all() for k,v in z.items() if k!="index"),"vector alignment")
    for suffix in "ABCDE":
        need(rows(O/f"tables/{suffix}.csv")==[r for r in a if r["panel"].startswith(suffix)],"table "+suffix)
    need(len(rows(O/"tables/A_load_P95.csv"))>0 and len(rows(O/"tables/E_breakdown.csv"))==2880,"tails")
    plan=load("lock.json")
    need(len(plan["selection"])==24 and plan["counts"]==[130,30,40] and not plan["expansion"],"selection")
    for name in ("3-1","B-C","E-M","E-G"):
        for ext in (".png",".pdf"):need((O/"figures"/(name+ext)).stat().st_size>5000,"figure")
    print("Tables and figures checked",d)
if __name__=="__main__":
    audit("--full" in sys.argv)
    if "--responses-only" not in sys.argv:final()
