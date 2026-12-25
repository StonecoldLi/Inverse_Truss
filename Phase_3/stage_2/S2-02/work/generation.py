"""Generation role. Input truth is unavailable to the inference worker."""
def main():
    gen=module("generate",W/"generate.py")
    truth=defaultdict(list)
    for r in rows(src(A,"truth.csv")):
        truth[int(r["g"])].append({k:r[k] for k in ("g","row","scope","role","member","member2","d","d2")})
    assert sorted(truth)==G
    layout=defaultdict(list)
    for r in rows(W/"stations.csv"):layout[int(r["g"])].append(r)
    labs=[]
    stats=[]
    for g in G:
        budget()
        sp,roles=pack(g)
        data,labels,audit=gen.build(g,readx(g),sp["mix"],layout[g],truth[g])
        assert len(labels)==174 and all(t["j"]==j for j,t in enumerate(labels))
        archive(W/f"observations/g{g}.npz",data)
        labs.extend(labels)
        stats.append(audit)
        if g%5==4:print("generated through",g,round(time.perf_counter()-start,2),flush=True)
    assert len({(r["g"],r["rep"],r["case"]) for r in labs})==len(labs)==5220
    assert len({(r["g"],r["member"]) for r in labs if r["scope"]=="single"})==180
    assert len(set(r["z0_id"] for r in labs)|set(r["z1_id"] for r in labs))==10440
    table(W/"evaluation/labels.csv",labs)
    table(W/"generation.csv",stats)
    w=np.array([s["sigma_units_n"] for s in stats])
    moments={k:float(np.average([s[k] for s in stats],weights=w)) for k in
        ("e0_ms","e1_ms","diff_ms","joint_ms","joint_expected_ms","cross_e0_e1")}
    dump(W/"generation.json",dict(passed=all(s["gate"] for s in stats),states=1740,
       labels=5220,z_independent_noise=10440,dimensions=int(sum(w)),moments=moments,
       max_errors={k:max(r[k] for r in stats) for k in ("balance_max","base_err_mm","z_err_mm","mix_z_err_mm","mix_axial_err_ue","mix_pair_err","bias_cancel_mm","joint_bias_cancel_mm")}))
