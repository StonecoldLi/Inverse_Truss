"""Evaluation only. Called after submit_receipt and all submission digests are checked."""
def lookup():
    truth=rows(historical(OBS,"truth.csv"))
    tab={(int(r["g"]),int(r["row"])):r for r in truth}
    assert len(tab)==len(truth)==1200
    for g in G:
        part=[v for (k,_),v in tab.items() if k==g]
        assert Counter(r["scope"] for r in part)==dict(primary=12,strong=12,pair=4,healthy=12)
        assert all(r["scale"]==split[g]["scale"] and r["family"]==split[g]["family"] for r in part)
        x=registry(g)
        N,_=sources.validate(x,split[g])
        ids={a:j for j,a in enumerate(x["member_ids"])}
        sets=[]
        for name,ds in (("primary",(.1,.25)),("strong",(.5,.8))):
            sub=[r for r in part if r["scope"]==name]
            assert Counter((r["role"],float(r["d"])) for r in sub)=={
                (a,d):2 for a in ("upper_chord","lower_chord","web") for d in ds}
            sets.extend([{r["member"] for r in sub if float(r["d"])==d} for d in ds])
        assert len(sets[0])==6 and all(k==sets[0] for k in sets)
        for r in part:
            t={r[k]:float(r[d]) for k,d in (("member","d"),("member2","d2")) if r[k]}
            assert len(t)==dict(primary=1,strong=1,healthy=0,pair=2)[r["scope"]] and set(t)<=ids.keys()
            r.update(target=t,min_kN="",D0="",force_bin="",signal_bin="")
            if len(t)==1:
                i=ids[r["member"]]
                d=float(r["d"])
                assert x["member_role"][i]==r["role"]
                D0=np.linalg.norm(x["T"][i]*d/(1-d*x["rho"][i])/(np.sqrt(2)*x["sigma"]))
                force=min(abs(N[i]))/1000
                r.update(min_kN=force,D0=D0,force_bin="lt1kN" if force<1 else "ge1kN",
                         signal_bin="le1" if D0<=1 else "gt1")
    return tab

def names(s):return set(s.split("|")) if s else set()
def evaluate(v,r):
    target=r["target"]
    truth=set(target)
    raw,chosen=names(v["pre"]),names(v["candidates"])
    alarm,refusal,ok=[int(v[k]) for k in ("alarm","refusal","applicable")]
    first=v["first"]
    assert len(chosen)<=3 and len(raw)<=3 and chosen==(raw if alarm and not refusal else set())
    assert bool(first)==bool(chosen and int(v["group_n"])==1)
    assert not first or first in chosen
    pub=int(bool(first))
    prediction={first:float(v["estimate"])} if pub else {}
    hit=int(bool(pub and {first}==truth))
    error=abs(prediction[first]-target[first]) if hit else ""
    zero=sum(target.values())
    l1=sum(abs(prediction.get(k,0)-target.get(k,0)) for k in sorted(set(prediction)|truth))
    ci=json.loads(v["interval"])
    width=ci[1]-ci[0] if ci else ""
    cover=int(bool(hit and ci and ci[0]-1e-14<=target[first]<=ci[1]+1e-14))
    return dict(g=int(v["g"]),row=int(v["row"]),family=r["family"],scale=r["scale"],
       design=split[int(v["g"])]["design"],noise=v["noise"],projection=v["projection"],line=v["line"],
       scenario=v["scenario"],scope=r["scope"],role=r["role"] if len(target)==1 else "",
       d=r["d"] if len(target)==1 else "",min_kN=r["min_kN"],D0=r["D0"],force_bin=r["force_bin"],
       signal_bin=r["signal_bin"],truth_n=len(target),pre_hit=int(bool(truth and truth<=raw)),alarm=alarm,
       no_alarm=1-alarm,refusal=refusal,failed=1-ok,over_budget=int(v["over_budget"]),
       any_wrong=int(bool(chosen-truth)),wrong_rods=len(chosen-truth),miss_list=int(bool(chosen and truth-chosen)),
       sent=len(chosen),recovered=len(chosen&truth),top_hit=int(bool(truth and truth<=chosen)),unique_hit=hit,
       published=pub,missing=1-pub,error=error,l1=l1,zero_l1=zero,interval_valid=int(bool(ci)),
       empty_ci=int(ci==[]),covered=cover,width=width,width_correct=width if hit else "",
       failure=v["failure"])

def main():
    assert submitted
    tab=lookup()
    seenkeys=set()
    data=[]
    failed=[]
    for v in rows(W/"submitted.csv"):
        g,j=int(v["g"]),int(v["row"])
        k=(g,j,v["noise"],v["projection"],v["line"],v["scenario"])
        assert k not in seenkeys
        seenkeys.add(k)
        record=evaluate(v,tab[g,j])
        data.append(record)
        if record["failed"] or record["failure"]:
            failed.append({k:v[k] for k in ("g","row","noise","projection","line","scenario","failure")})
    assert len(data)==57600 and Counter((v["g"],v["row"]) for v in data)=={k:48 for k in tab}
    csvout(W/"scored.csv",data)
    csvout(W/"failures.csv",failed,["g","row","noise","projection","line","scenario","failure"])
    dump(W/"score_status.json",dict(at=now(),submission=sha(W/"submission.json"),n=len(data),
             original_cases=len(tab),failed=sum(v["failed"] for v in data),exceptions=len(failed),
             by_scope=dict(Counter(r["scope"] for r in tab.values()))))
