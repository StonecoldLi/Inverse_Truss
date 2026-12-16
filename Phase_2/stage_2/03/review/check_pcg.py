"""Read-only 03.4 regression. Solve two dev groups, inject a single shortened run in memory."""
import sys, json, importlib.util
from pathlib import Path
from unittest.mock import patch
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ops import R,Q,HD,D,Library,cases,loads,target,rows,need,sha,read,np
import pcg, aggregate

OLD=R/"review/original"
def original(name):
    spec=importlib.util.spec_from_file_location("v0_"+name,OLD/("v0_"+name+".py"))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def revision():
    prev=OLD/"v0_seal.json";manifest=OLD/"v0_manifest.csv"
    need(sha(prev)=="b5b6c25e52a91b00dcf84d3e58595b3c97c9729c1d8b9cc295215525a2389287","previous seal")
    need(sha(manifest)==read(prev)["manifest_sha256"],"previous manifest")
    changed={}
    for r in rows(manifest):
        p=r["path"]
        h=sha(p)
        if h!=r["sha256"]:
            need(sha(OLD/("v0_"+p))==r["sha256"],"unarchived change "+p)
            changed[p]=[r["sha256"],h]
    need(set(changed)=={"pcg.py","metrics.py","aggregate.py","run.py"},"scope")
    return dict(previous_seal_sha256=sha(prev),previous_manifest_sha256=sha(manifest),
                unchanged=read(prev)["files"]-len(changed),changed=changed)

def csv_row(r):
    return {k:("" if v is None else str(v)) for k,v in r.items()}

def aggregate_memory(module,tag=None,records=None):
    # Run the actual aggregator. Its inputs and outputs stay in memory.
    result={}
    def source(p):
        if tag and p=="pcg/"+tag+".csv":return [dict(r) for r in records]
        return rows(p)
    def capture(p,data):
        result[p]=[csv_row(r) for r in data]
    with patch.object(module,"rows",source),patch.object(module,"table",capture):
        module.iterations()
    return result

def global_wins(result,seed,failed):
    picked=[r for r in result["iteration_delta.csv"] if r["group"]=="both" and
            (r["mode"],r["seed"],r["scale"])==("eps6",str(seed),"all")]
    need([r["q"] for r in picked]==list(Q),"channels")
    need([int(r["strong"]) for r in picked]==[93,249,88] and all(r["total"]=="360" for r in picked),"denominator")
    summary,=[r for r in result["iteration_summary.csv"] if
             (r["mode"],r["seed"],r["scale"])==("eps6",str(seed),"all")]
    need(int(summary["failed"])==failed and summary["n"]=="420","failure count")
    return [int(r["wins"]) for r in picked]

def test_case(lib,tag,seed,which,cap,expected_it,expected,local):
    keys=cases(tag);x=lib.inputs(tag);F=loads(x,keys);Y=target(lib.targets(tag),keys)
    W=pcg.weights("0bP_130_"+str(seed)) if seed else None
    records=rows("pcg/"+tag+".csv")
    lookup={r["key"]:r for r in records if r["seed"]==str(seed) and r["mode"]=="eps6"}
    predictions=[];cost=[]
    for i,key in enumerate(keys):
        p,c=pcg.solve(x,key.split("__")[0],F[i],W,1.e-6)
        need(c["status"]=="converged" and c["it"]==int(lookup[key]["it"]) and
             abs(c["residual"]-float(lookup[key]["residual"]))<1.e-12,"baseline "+key)
        predictions.append(p);cost.append(c)
    normal=pcg.paired_increment(keys,"eps6",cost,pcg.flat(predictions),Y)
    for i,item in normal.items():
        for q in Q:
            need(str(item["win_"+q])==lookup[keys[i]]["win_"+q],"2000-step baseline")
    key=which+"__direct_combo__C06";pos=keys.index(key)
    need(cost[pos]["it"]==expected_it,"iterations")
    # Change only the target solve. In the Classic group four other C06 states take 317 steps.
    solve0=pcg.pcg
    def shortened(*a):return solve0(*a,limit=cap)
    with patch.object(pcg,"pcg",shortened):
        p,c=pcg.solve(x,which,F[pos],W,1.e-6)
    need(c["status"]=="limit" and c["it"]==cap and c["residual"]>1.e-6,"injection")
    predictions[pos]=p;cost[pos]=c
    P=pcg.flat(predictions);hi=np.tile([0,1],6);di=np.arange(2,14)
    before=original("metrics").increment(pcg.take(P,hi),pcg.take(P,di),pcg.take(Y,hi),pcg.take(Y,di))
    after=pcg.paired_increment(keys,"eps6",cost,P,Y)
    # Materialize the old output with its stale wins. Its timing, errors and status are real.
    lookup[key].update(csv_row(c))
    lookup[key].update(csv_row({k:v[0] for k,v in pcg.metrics(x,pcg.state(x,which),F[pos:pos+1],
                                   pcg.take(Y,[pos]),pcg.take(P,[pos])).items()}))
    for j,i in enumerate(di):
        lookup[keys[i]].update(csv_row({k:v[j] for k,v in before.items()}))
    lost=[i for i in di if any(before["win_"+q][i-2]!=after[i]["win_"+q] for q in Q)]
    affected=[i for i in di if keys[i].endswith("__C06") and (which=="H" or i==pos)]
    need(set(lost)<=set(affected),"unrelated pair changed")
    strong=[sum(int(after[i]["strong_"+q]) for i in affected) for q in Q]
    old_wins=[sum(int(before["win_"+q][i-2]) for i in affected) for q in Q]
    new_wins=[sum(int(after[i]["win_"+q]) for i in affected) for q in Q]
    need(strong==old_wins==local and new_wins==[0]*3,"local wins")
    try:pcg.rescore_pairs(records,verify=True)
    except ValueError as exc:need("PCG win" in str(exc),"unexpected rejection")
    else:raise AssertionError("stale win accepted")
    old=aggregate_memory(original("aggregate"),tag,records)
    new=aggregate_memory(aggregate,tag,records)
    oldall=global_wins(old,seed,1);newall=global_wins(new,seed,1)
    need(oldall==[93,249,88] and newall==expected,"aggregate wins")
    need(old["iteration_summary.csv"]==new["iteration_summary.csv"] and
         old["net_time.csv"]==new["net_time.csv"],"timing or failure count changed")
    failure,=new["failures/nonconverged.csv"]
    need(failure["key"]==key and failure["total_s"]==str(c["total_s"]),"lost failure")
    # An independent CSV replay, in reverse order, must agree with the new raw-vector path.
    pcg.rescore_pairs(records[::-1]);pcg.rescore_pairs(records,verify=True)
    for i in di:
        for q in Q:
            need(lookup[keys[i]]["win_"+q]==str(after[i]["win_"+q]),"csv agreement")
    return dict(tag=tag,seed=seed,key=key,normal_steps=expected_it,limit=cap,residual=c["residual"],
                affected_pairs=len(affected),affected_strong=strong,prior_wins=old_wins,corrected_wins=new_wins,
                dev_prior=oldall,dev_corrected=newall,failed=1,failed_timing_retained=True,stale_rejected=True)

def main():
    rev=revision();lib=Library("dev")
    data=[r for t in lib.tags for r in rows("pcg/"+t+".csv")]
    counts=Counter(r["status"] for r in data)
    need(counts=={"fixed":8400,"converged":5040},"status")
    pcg.rescore_pairs(data,verify=True)
    need(all(float(r["residual"])<=10**-int(r["mode"][-1]) for r in data if r["mode"].startswith("eps")),"residual")
    base=aggregate_memory(aggregate)
    for p,rs in base.items():need(rs==rows(p),"production drift "+p)
    need(set(base)=={"iteration_summary.csv","iteration_delta.csv","net_time.csv","cost_summary.csv"},"tables")
    # An early fixed-step status is not a tolerance failure.
    sample=[r.copy() for r in data if r["tag"]==lib.tags[0] and r["seed"]=="0" and r["mode"]=="T20"]
    original_flags=[[r["win_"+q] for q in Q] for r in sample]
    sample[0]["status"]="early";pcg.rescore_pairs(sample)
    need([[r["win_"+q] for q in Q] for r in sample]==original_flags,"fixed step drift")
    rejected=[]
    for field,value in [("tag",lib.tags[1]),("method","Classic"),("seed","11"),
                        ("mode","eps4"),("key","H__basis__W+X")]:
        group=[r.copy() for r in data if r["tag"]==lib.tags[0] and r["mode"]=="eps6" and r["seed"]=="47"]
        next(r for r in group if r["key"]==HD)[field]=value
        try:pcg.rescore_pairs(group)
        except ValueError as exc:
            need(str(exc)=="PCG pair keys",field)
            rejected.append(field)
        else:raise AssertionError(field)
    tests=[test_case(lib,"dev_C1_S3_02",0,"G3",296,297,[92,248,87],[1,1,1]),
           test_case(lib,"dev_F1_S3_02",47,"H",343,344,[91,243,86],[2,6,2])]
    return dict(revision=rev,status_counts=dict(counts),misbound_anchor_rejected=rejected,
                unchanged_tables={p:len(v) for p,v in base.items()},
                original_limit=2000,baseline_resolves=28,channels=list(Q),strong_per_360=[93,249,88],tests=tests)
if __name__=="__main__":print(json.dumps(main(),indent=2,allow_nan=False))
