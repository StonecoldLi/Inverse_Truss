"""Post-submission identity, rank, pairing and accounting checks. No model selection."""
def validate_cuts():
    cal={(int(r["g"]),r["method"]):r for r in rows(W/"cuts.csv")}
    val={(int(r["g"]),r["method"]):r for r in rows(W/"null_check.csv")}
    assert cal.keys()==val.keys()
    assert not {r["stream"] for r in cal.values()}&{r["stream"] for r in val.values()}
    for key0,t in cal.items():
        v=val[key0]
        assert v["binding"]==t["binding"] and t["cut"]==v["cut"]
        g,m=key0
        for r,count in [(t,9999),(v,10000)]:
            p=W/r["evidence"]
            assert sha(p)==r["sha256"]
            ar=arrays(p)
            assert all(len(a)==count for a in ar.values())
            S=ar["score"]
            if count==9999:
                ref=np.sort(S)
                assert ref[9499]==float(t["cut"])
            al=(S>float(t["cut"])) & ar["improved"]
            assert np.array_equal(al,ar["alarm"])
            assert np.array_equal(al,((10000-np.searchsorted(ref,S,"left"))<=500)&ar["improved"])
            assert np.array_equal(al&(ar["first_n"]>3),ar["refusal"])
            assert int(al.sum())==int(r["alarms"])
    for g in G:
        assert len({cal[g,m]["stream"] for m in core.METHODS})==1
        assert len({cal[g,m]["binding"] for m in core.METHODS})==3
    return cal
def by_case(cal):
    labels={(r["g"],r["j"]):r for r in rows(W/"evaluation/labels.csv")}
    seen=set()
    stats=Counter()
    per=defaultdict(dict)
    hist=Counter()
    for a,r in itertools.zip_longest(rows(W/"submitted.csv"),rows(W/"scored.csv")):
        k=tuple(a[k] for k in ("g","j","method","scenario"))
        assert k not in seen and all(a[t]==r[t] for t in ("g","j","method","scenario","alarm","refusal"))
        seen.add(k)
        g,j,m,s=k
        assert a["cut"]==cal[int(g),m]["cut"]
        lab=labels[g,j]
        target={lab[n]:float(lab[d]) for n,d in (("member","d"),("member2","d2")) if lab[n]}
        send=set(a["candidates"].split("|")) if a["candidates"] else set()
        top=bool(target and set(target)<=send)
        assert len(send)<=3 and int(r["top_hit"])==int(top)
        assert int(r["wrong_rods"])==len(send-target.keys())
        value=sum(target.values())
        if a["first"]:
            value+=float(a["estimate"])-2*min(target.get(a["first"],0),float(a["estimate"]))
        assert abs(value-float(r["l1"]))<1e-12
        if a["first"] and m=="Class2":assert .1-1e-14<=float(a["estimate"])<=.25+1e-14
        per[g,j][m,s]=a
        hist[m,s,lab["scope"],lab["rep"]]+=1
    for (m,s,scope,rep),n in hist.items():
        assert n==dict(single=1260,pair=120,healthy=360)[scope]
    gate=obj(W/"gate.json")["pass"]
    # Reconstruct exactly what the isolated worker saw, independently of the adapter.
    # No invocation of a fitted estimator or change to any submission.
    inputs=[]
    for g in G:
        spec,_=pack(g)
        p=len(spec["paired"]["channels"])//2
        mu=spec["paired"]["directions"].sum(axis=1)
        obs=arrays(W/f"observations/g{g}.npz")
        pairs=defaultdict(list)
        matched=0
        for j in range(174):
            idx=(str(g),str(j))
            lab=labels[idx]
            if lab["scope"]=="single":
                pairs[lab["member"],lab["rep"]].append((float(lab["d"]),lab["mix_noise_id"]))
            xy={(m,"clean"):obs["mix_delta"][j] for m in core.METHODS}
            for sc,suffix in (("clean",""),("bias","_bias")):
                y0=obs["z0"+suffix][j]-mu
                y1=obs["z1"+suffix][j]-mu
                xy["nominal",sc]=y1
                xy["paired",sc]=y1-y0
                if gate:xy["joint",sc]=np.r_[y0,y1]
            assert set(xy)==set(per[idx])
            for k,u in xy.items():
                assert hashlib.sha256(u.astype("<f8").tobytes()).hexdigest()==per[idx][k]["input_sha"]
                matched+=1
        assert len(pairs)==18 and all(sorted(x[0] for x in a)==cfg["levels"] and
                    len({x[1] for x in a})==1 for a in pairs.values())
        for m in [*core.METHODS,*core.Z]:
            if m=="joint" and not gate:continue
            inputs.append(dict(g=g,method=m,sites=p,components_per_load=p,loads=2,
                healthy_frames=int(m!="nominal"),current_frames=1,
                measured_scalars=p*(2 if m=="nominal" else 4),submitted_scalars=p*(4 if m=="joint" else 2),
                inputs_checked=174 if m in core.METHODS else 348,field_hours="NA",currency_cost="NA"))
        assert matched==sum(v["inputs_checked"] for v in inputs if v["g"]==g)
    table(W/"measurement.csv",inputs)
    trace=[]
    details=[]
    for m in (["paired","joint"] if gate else ["paired"]):
        cnt=0
        gap=0.
        drift=0
        for (g,j),d in per.items():
            v=labels[g,j]
            a,b=d[m,"clean"],d[m,"bias"]
            cnt+=int(a["alarm"]!=b["alarm"])
            drift+=int(a["candidates"]!=b["candidates"])
            gap=max(gap,abs(float(a["score"])-float(b["score"])))
            raw=d["nominal","bias"]
            if m=="paired" and v["scope"]=="healthy" and raw["alarm"]=="1" and b["alarm"]=="0":
                trace.append(dict(g=g,j=j,rep=v["rep"],case=v["case"],nominal_clean=d["nominal","clean"]["score"],
                     nominal_bias=raw["score"],nominal_cut=raw["cut"],paired_bias=b["score"],paired_cut=b["cut"],
                     joint_bias=d["joint","bias"]["score"] if gate else "",joint_cut=d["joint","bias"]["cut"] if gate else ""))
        details.append(dict(method=m,n=len(per),bias_alarm_flips=cnt,bias_candidate_flips=drift,max_score_gap=gap))
    table(W/"cancellation.csv",details)
    table(W/"reversals.csv",trace,["g","j","rep","case","nominal_clean","nominal_bias","nominal_cut",
                                 "paired_bias","paired_cut","joint_bias","joint_cut"])
    return dict(rows=len(seen),matched_cases=len(per),reversals=len(trace),bias_controls=details,
                input_hashes_checked=sum(r["inputs_checked"] for r in inputs),paired_seven_levels=30*18)
def main():
    cal=validate_cuts()
    outcome=by_case(cal)
    selected=[]
    for filename in ["off_grid.csv","reference.csv"]:
        totals=defaultdict(dict)
        for r in rows(W/filename):
            if r["level"]=="all" and r["rep"]=="all":
                totals[r["method"],r["scenario"]][r["scope"],r["d"]]=r
                if r["scope"] in ("off_grid","primary","strong","healthy","grade","pair"):selected.append(r)
        for k,a in totals.items():
            assert int(a["healthy",""]["n"])==1080 and int(a["pair",""]["n"])==360
            for scope,levels in (("off_grid",[.15,.2,.35]),("primary",[.1,.25]),("strong",[.5,.8])):
                for field in ["alarm","top_hit","unique_hit","n","published","wrong_rods","covered"]:
                    assert int(a[scope,""][field])==sum(int(a["grade",str(v)][field]) for v in levels)
    table(W/"headline.csv",selected)
    docs=[F/"results.md",F/"severity/README.md",S1/"T03-A_Review_KR/v1.1/decision.md",S1/"T03-B_Review_KR/decision.md",
          S2/"astra_phase3_stage2_todo_v1.0_20261223.md",OLD.parent/"key/decision.md",OLD/"score.py",OLD/"summarize.py",
          F/"methods.md",F/"estimate.py",F/"evaluate.py"]+[F/f"axial/{v}.py" for v in ("design","infer","analysis","observed")]
    for p in docs:pin(p)
    for phase in order[:-1]:
        history=obj(W/(phase+"_receipt.json"))["history"]
        for k,h in history.items():
            p=ROOT/k
            assert p.is_relative_to(OLD) or p.is_relative_to(S1)
            pin(p,h)
    table(W/"sources.csv",[dict(path=key(p),sha256=h,reference=int(p in docs)) for p,h in sorted(up.items())])
    dump(W/"validation.json",dict(**outcome,cuts=len(cal),gate=obj(W/"gate.json")["pass"],
                 streams_cal=len({v["stream"] for v in cal.values()}),source_count=len(up),rank_mismatches=0,loss_mismatches=0))
    print(outcome)
