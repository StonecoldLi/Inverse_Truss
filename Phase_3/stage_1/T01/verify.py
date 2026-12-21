"""Read-only delivery check. No source library, labels in the worker, or writes."""
import csv, json, sys, subprocess, re
from collections import Counter, defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent
BASE=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else HERE
from probe import encode, sha, LOADS, Probe, result, require, APPROVED_PHYSICAL
import numpy as np
from check_sections import check, TAG

def read(name):
    with (BASE/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def obj(name):
    return json.loads((BASE/name).read_bytes())

def ids(name,key):
    data=read(name)
    lookup={r[key]:r for r in data}
    require(len(lookup)==len(data),name+" duplicates")
    return lookup

def verify():
    require(not read("failures.csv"),"reported failures")
    env=obj("verification/environment.json")
    require({"verify.py","probe.py","controls.py","build.py","adapter.py","plan.md",
             "config.json","check_sections.py"}==set(env["code"]),"code inventory")
    for name,h in env["code"].items():
        require(sha((HERE/name).read_bytes())==h,name+" changed")
    split=ids("split.csv","tag")
    nl=ids("nominal/index.csv","tag")
    require(len(split)==len(nl)==25 and set(split)==set(nl),"split/nominal")
    require(all(TAG.fullmatch(k) and r["role"]=="train" and r["parent"]==r["derived_group"]
                for k,r in split.items()) and len(set(r["parent"] for r in split.values()))==25,"parent")
    access=read("verification/access.csv")
    archive={"Phase_2/stage_2/02/learning/train/"+tag+"/main_"+q+".npz" for tag in split for q in "xy"}
    require(set(r["path"] for r in access)==archive|set(env["source_code"]),"source whitelist")
    require(all(r["allowed"]=="True" and r["mode"] in ("r","None","rb") and
                (r["path"] not in archive or r["time"]>=env["split_written"]) for r in access),"source log")
    require(all(env[k] and all(x["num_threads"]==1 for x in env[k])
                for k in ("threads_before","threads_after")),"threads")
    worker=env["worker_threads"]
    require(worker["pid"]!=env["pid"] and worker["batches"]==25 and worker["packets"]==175
            and worker["threadpoolctl"]==env["packages"]["threadpoolctl"] and
            all(worker[k] and all(v["num_threads"]==1 for v in worker[k])
                for k in ("before","after")),"worker thread evidence")
    prep=ids("verification/preparation.csv","tag")
    require(set(prep)==set(split) and all(set(row[k].split("|"))=={"1"}
            for row in prep.values() for k in ("threads_before","threads_after")),"per-parent threads")
    bars=check(BASE)
    require(all(bars[t]==int(nl[t]["members"]) for t in split),"section count")
    labels=ids("labels/states.csv","token")
    packets=ids("verification/packets.csv","token")
    require(set(labels)==set(packets) and len(labels)==175,"token pairing")
    obs_files={r.stem for r in (BASE/"visible/observations").glob("*.json")}
    model_files={r.stem for r in (BASE/"visible/models").glob("*.json")}
    require(obs_files==set(packets) and model_files=={r["model_sha256"] for r in nl.values()},"payload set")
    resp=ids("verification/responses.csv","key")
    leak=ids("verification/force_controls.csv","key")
    seats={(r["tag"],r["member"]):r for r in read("verification/positions.csv")}
    require(len(seats)==75 and len(leak)==150 and len(resp)==350,"row counts")
    layout=defaultdict(list)
    for row in read("verification/layout.csv"):
        layout[row["tag"],row["load"]].append(row)
    indexed=defaultdict(dict)
    for token,lab in labels.items():
        require(re.fullmatch("[0-9a-f]{32}",token) and lab["parent"]==split[lab["tag"]]["parent"],"token")
        indexed[lab["tag"]][lab["state"]]=token
    nonzero=Counter()
    checked=Counter()
    err=0.
    audit=ids("verification/layout_audit.csv","tag")
    aliases={v["tag"]:v for v in obj("verification/renumber.json")}
    require(set(audit)==set(split)==set(aliases) and
            {v["physical_ref"] for v in audit.values()}==APPROVED_PHYSICAL,"registered physical cohort")
    for tag,r in nl.items():
        h=r["model_sha256"]
        require(re.fullmatch("[0-9a-f]{64}",h),tag)
        m=obj("visible/models/"+h+".json")
        p=Probe(m,h)
        with np.load(BASE/("nominal/"+tag+".npz"),allow_pickle=False) as z:
            for k in z.files:
                if not k.endswith("_F"):
                    require(np.array_equal(m[k],z[k]),tag+" "+k)
            for load,k in zip(LOADS,("H__direct_combo__C06_F","H__basis__W+X_F")):
                require(np.array_equal(m["load_N"][load],z[k]),tag+" nominal "+load)
        # Verify the archived layout independently from coordinates and the free partition.
        xyz=np.array(m["xyz_m"])
        nodes=m["node_ids"]
        free=m["free"]
        pool=[d//3 for d in free if d%3==2]
        def pick(candidates,first):
            chosen=[first]
            exact=near=0
            while len(chosen)<(len(candidates)+9)//10:
                dist=((xyz[candidates,None,:]-xyz[chosen][None,:,:])**2).sum(axis=-1)
                d=dist.min(axis=1)
                gap=d.max()-d
                exact+=int((gap==0.).sum()>1)
                near+=int((gap<=1.e-12*max(1.,float(d.max()))).sum()>1)
                chosen.append(candidates[int(d.argmax())])
            return chosen,exact,near
        chosen,exact,near=pick(pool,pool[0])
        require([nodes[k] for k in chosen]==m["sensors"],"layout "+tag)
        v=audit[tag]
        moved=aliases[tag]["nodes_new_to_old"]
        require(sorted(moved)==list(range(len(nodes))),"node permutation")
        free_nodes=set(pool)
        reordered=[k for k in moved if k in free_nodes]
        again=pick(reordered,reordered[0])[0]
        same=pick(reordered,pool[0])[0]
        def serial(indices):
            return "|".join(nodes[k] for k in indices)
        require(v["physical_ref"]==p.physical and int(v["exact_ties"])==exact and
                int(v["near_including_exact"])==near and v["registered"]==v["mapped"]==serial(chosen)
                and v["rerun"]==serial(again) and v["same_first"]==serial(same)
                and int(v["rerun_replaced"])==len(set(chosen)-set(again))
                and int(v["same_first_replaced"])==len(set(chosen)-set(same))
                and int(v["same_first_order_changed"])==int(chosen!=same),"layout audit "+tag)
        require(set(indexed[tag])=={"H","M1","M2","M3","G1","G2","G3"},tag+" states")
        for state,token in indexed[tag].items():
            meta=labels[token]
            key=tag+"/"+state
            rec=packets[token]
            obs=obj("visible/observations/"+token+".json")
            require(rec["key"]==key and rec["model"]==h and rec["packet_sha256"]==sha(encode(obs)),key)
            got=result(*p.run(obs))
            require(got["vector_sha256"]==rec["vector_sha256"] and got["paired"]==2*len(chosen),key+" vector")
            if state!="H":
                seat=seats[tag,meta["members"]]
                require(seat[state[0]]==state and meta["d"]==seat["d"],key+" paired")
            for j,suf in enumerate(("direct_combo__C06","basis__W+X")):
                load=LOADS[j]
                rkey=key+"__"+suf
                src=resp[rkey]
                require(src["passed"]=="1" and src["state_id"]==meta["state_id"] and
                        src["source"]=="direct" and src["slot"]==state+"__"+suf and
                        src["baseline"]=="H__"+suf and src["load"]==load and
                        src["d"]==meta["d"] and src["member"]==meta["members"],rkey)
                checked[state[0],load]+=1
                row=obs["readings"][j]
                lr=layout[tag,load]
                require([v["node"] for v in lr]==m["sensors"] and [float(v["baseline_mm"]) for v in lr]==row["baseline"],rkey+" baseline")
                require(all(free[int(v["free_row0"])]==3*ix+2==int(v["dof0"]) and
                            max(.01,.005*float(v["rms_all_mm"]))==row["sigma_mm"] for ix,v in zip(chosen,lr)),rkey+" slot")
                if state=="H":
                    require(row["current"]==row["baseline"],rkey+" healthy")
                if not state.startswith("G"):
                    continue
                q=leak[rkey]
                i=m["member_ids"].index(meta["members"])
                ends={nodes[k] for k in m["connectivity"][i]}
                seen=set(q["delta_nodes"].split("|")) if q["delta_nodes"] else set()
                exp=(1-j)*float(meta["d"])*m["density_kg_m3"][i]*m["area_m2"][i]*m["length_m"][i]*9.81/2
                err=max(err,abs(exp-float(q["delta_z_i_N"])),abs(exp-float(q["delta_z_j_N"])))
                require(err<=1.e-8 and seen==(ends if j==0 else set()) and len(seen)==int(q["nz_count"]),rkey+" force")
                nonzero[load]+=int(bool(seen))
    require(all(checked[q,l]==n for l in LOADS for q,n in zip("HMG",(25,75,75))),"response denominators")
    require(nonzero["C06"]==75 and nonzero["W+X"]==0,"G negative")
    summary=ids("results.csv","check")
    cases=read("verification/controls.csv")
    table=Counter()
    seen=set()
    bykey={r["key"]:r for r in packets.values()}
    for row in cases:
        test,key=row["test"],row["key"]
        require(row["passed"]=="1" and (test,key) not in seen,key+" "+test)
        seen.add((test,key))
        table[test]+=1
        if test.startswith(("change.","delete.","worker.")):
            for field in ("packet_sha256","vector_sha256"):
                require(row[field]==bykey[key][field],test+" "+key)
        if test.startswith("visible."):
            require(row["vector_sha256"]!=bykey[key]["vector_sha256"],test+" "+key)
        if test.startswith("renumber."):
            require(row["vector_sha256"]==bykey[key]["vector_sha256"] and float(row["detail"])==0.,key)
    added=["CE%02d"%j for j in range(1,17)]+[
        "zero_length_m","zero_area_m2","zero_density_kg_m3","short_E","bool_mass",
        "rebound_force","rebound_layout","nonfinite_load","nonfinite_mass"]
    for case in added:
        test="reject."+case
        require(table[test]==25 and all((test,tag+"/M1") in seen for tag in split),test+" coverage")
    require(len(cases)==16000+25*len(added) and len(summary)==129+len(added) and
            all(int(summary[k]["passed"])==n for k,n in table.items()),"tests")
    require(all(v["passed"]==v["denominator"] and v["failed"]=="0" for v in summary.values()),"summary")
    sample=obj("verification/minimal_expected.json")
    token=sample.pop("token")
    payload=(BASE/"minimal.json").read_bytes()
    ref=nl[labels[token]["tag"]]["model_sha256"]
    expected=dict(registered=ref,nominal=obj("visible/models/"+ref+".json"),
                  observations=[obj("visible/observations/"+token+".json")])
    require(payload==encode(expected)+b"\n","minimal registration and packet")
    demo=subprocess.run([sys.executable,"-I","-B",str(HERE/"probe.py")],input=payload,stdout=subprocess.PIPE,check=True)
    require(json.loads(demo.stdout)==[sample],"worker replay")
    if (BASE/"verification/manifest.csv").exists():
        for v in read("verification/manifest.csv"):
            path=(BASE/v["relative"]).resolve()
            require(path.is_relative_to(BASE) and sha(path.read_bytes())==v["sha256"],str(path))
    print(json.dumps(dict(parents=len(split),sections=sum(bars.values()),positions=len(seats),
          damaged=sum(checked[q,l] for l in LOADS for q in "MG"),healthy=sum(checked["H",l] for l in LOADS),
          G_nonzero=nonzero,packets=len(packets),controls=len(cases),failed=0,
          review_cases=25*16,threads_child=[v["num_threads"] for v in worker["after"]],
          fps_near_ties=sum(int(r["near_including_exact"]) for r in audit.values()),
          minimal_vector=sample["vector_sha256"]),indent=2))

if __name__=="__main__":
    verify()
