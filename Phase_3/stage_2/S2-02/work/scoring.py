"""First evaluation of the fixed predictions. No estimator calls."""
def names(s):return set(s.split("|")) if s else set()
def score(v,t,graph):
    target={t[k]:float(t[d]) for k,d in (("member","d"),("member2","d2")) if t[k]}
    true=set(target)
    pre=names(v["pre"])
    issued=names(v["candidates"])
    alarm,refusal,valid=[int(v[k]) for k in ("alarm","refusal","applicable")]
    if valid:
        assert alarm==int(float(v["score"])>float(v["cut"]) and int(v["improved"]))
        assert alarm==int(float(v["p_mc"])<=.05 and int(v["improved"]))
    assert len(pre)<=3 and issued==(pre if alarm and not refusal else set())
    first=v["first"]
    assert bool(first)==bool(issued and int(v["group_n"])==1) and (not first or first in issued)
    estimate={first:float(v["estimate"])} if first else {}
    pub=int(bool(first))
    hit=int(pub and {first}==true)
    err=abs(estimate[first]-target[first]) if hit else ""
    zero=sum(target.values())
    l1=sum(abs(estimate.get(k,0.)-target.get(k,0.)) for k in sorted(true|set(estimate)))
    interval=json.loads(v["interval"])
    assert pub==int(interval is not None)
    if interval:assert 0<=interval[0]<=interval[1]<=.8
    covered=int(bool(hit and interval and interval[0]-1e-14<=target[first]<=interval[1]+1e-14))
    width=interval[1]-interval[0] if interval else ""
    return dict(g=int(v["g"]),j=int(v["j"]),rep=int(t["rep"]),case=t["case"],family=graph["family"],
              scale=graph["scale"],design=int(graph["design"]),branch=v["branch"],method=v["method"],scenario=v["scenario"],
              scope=t["scope"],role=t["role"],d=float(t["d"]) if len(true)==1 else "",
              min_kN=float(t["min_kN"]) if len(true)==1 else "",truth_n=len(true),
              pre_hit=int(bool(true and true<=pre)),alarm=alarm,no_alarm=1-alarm,refusal=refusal,failed=1-valid,
              over_budget=int(v["over_budget"]),any_wrong=int(bool(issued-true)),wrong_rods=len(issued-true),
              miss_list=int(bool(issued and true-issued)),sent=len(issued),recovered=len(issued&true),
              top_hit=int(bool(true and true<=issued)),unique_hit=hit,published=pub,missing=1-pub,error=err,l1=l1,
              zero_l1=zero,interval_valid=int(bool(interval)),empty_ci=int(interval==[]),covered=covered,
              width=width,width_correct=width if hit else "",failure=v["failure"])
def main():
    submit=obj(W/"submission.json")
    match(submit["files"])
    labels={(int(v["g"]),int(v["j"])):v for v in rows(W/"evaluation/labels.csv")}
    assert len(labels)==5220
    graphs={int(r["g"]):r for r in rows(W/"graphs.csv")}
    result=[]
    failed=[]
    hashes=defaultdict(set)
    keys=set()
    for v in rows(W/"submitted.csv"):
        g,j=int(v["g"]),int(v["j"])
        k=(g,j,v["method"],v["scenario"])
        assert k not in keys
        keys.add(k)
        if v["branch"]=="mix":hashes[g,j].add(v["input_sha"])
        rec=score(v,labels[g,j],graphs[g])
        result.append(rec)
        if rec["failed"] or rec["failure"]:failed.append({k:rec[k] for k in ("g","j","rep","case","method","scenario","failure")})
    assert len(keys)==submit["rows"] and len(hashes)==5220 and max(map(len,hashes.values()))==1
    table(W/"scored.csv",result)
    table(W/"failures.csv",failed,["g","j","rep","case","method","scenario","failure"])
    dump(W/"score_status.json",dict(at=now(),submission_sha=sha(W/"submission.json"),n=len(keys),failures=len(failed),
                failed=sum(v["failed"] for v in result),over_budget=sum(v["over_budget"] for v in result),
                refusals=sum(v["refusal"] for v in result),distinct_mix_cases=len(hashes),mismatched_inputs=0))
