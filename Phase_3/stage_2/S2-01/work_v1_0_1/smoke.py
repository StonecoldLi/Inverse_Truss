"""1.0.1 preflight and synthetic boundaries. No observation cache or labels."""
import itertools
import numpy as np
import threadpoolctl
import threshold as api
import reuse


def pools():
    # Materialize lazily loaded BLAS and OpenMP runtimes before either reading.
    np.eye(2) @ np.eye(2)
    view = threadpoolctl.threadpool_info()
    assert view and all(item["num_threads"] == 1 for item in view)
    return view


def synthetic(sources):
    # Compare exact and tolerance ties with a full, group-first reference.
    tol = 1e-7
    tests = np.array(list(itertools.product([0., .9*tol, 1.8*tol, 1.], repeat=6)))
    rank = np.array([4, 1, 5, 0, 3, 2])
    idx, lead, n, best = api.shortlist(tests, np.full(len(tests), tol), rank)
    for j, a in enumerate(tests):
        order = sorted(range(6), key=lambda i: (a[i], rank[i]))
        groups = []
        for i in order:
            if not groups or a[i] > a[groups[-1][0]] + tol:
                groups.append([])
            groups[-1].append(i)
        selected = []
        for group in groups:
            if len(selected) + len(group) > 3:
                break
            selected.extend(group)
        assert lead[j] == len(groups[0]) and best[j] == a[order[0]]
        assert idx[j, :n[j]].tolist() == selected
    # Physical labels in a deliberately different order from the template array.
    labels = ("z", "x", "b", "a", "y", "c")
    results = []
    for size in (1, 2, 3, 4, 5, 6):
        for perm in (np.arange(6), np.array([2, 4, 0, 5, 1, 3])):
            T = np.eye(6, dtype=np.float64)*10
            T[:size] = T[0]
            spec = dict(profile="declared",ids=tuple(labels[i] for i in perm),
                        channels=labels, T=T[perm],rho=np.full(6,.5),directions=np.eye(6,2),
                        cov=np.eye(6),support="fixture",loads=("C06","W+X"),family="C1",
                        linear_axial=True,reference="paired",validated=True)
            m = api.prepare(spec, "declared")
            cuts = api.table(m, np.zeros(api.B))
            y = np.array([10.,3.,2.,1.,0.,0.])
            v = api.infer(m,cuts,sources.one(m,y))
            assert v["alarm"] and v["group_n"] == size
            assert v["alarm_over_budget"] == v["refusal"] == (size>3)
            assert v["over_budget"] == v["pre_over_budget"] == (size>3)
            assert (v["first"] is not None) == (size==1)
            assert (v["failure"]=="TIE_OVERFLOW") == (size>3)
            if size<=3:
                assert v["pre_groups"][0] == sorted(labels[:size])
                assert v["candidates"] == v["pre"]
            else:
                assert v["candidates"] == v["pre"] == v["pre_groups"] == []
            results.append([size, v["pre_groups"], v["refusal"]])
        assert results[-2] == results[-1]
    c = np.arange(api.B, dtype=float)
    c[9498:9501] = c[9499]
    limits = api.table(m,c)
    fit = dict(score=np.array([9499.,np.nextafter(9499.,np.inf)]),improved=np.ones(2,bool),n=np.ones(2))
    al,_,num = api.decide(fit,limits,"mc")
    assert al.tolist() == [False,True] and num.tolist() == [502,499]
    # Tie for second is visible but never treated as two distinct ranks.
    T = np.eye(6)*10
    m = api.prepare(dict(spec,T=T,ids=labels),"declared")
    cuts = api.table(m,np.zeros(api.B))
    a = api.infer(m,cuts,sources.one(m,np.array([10.,3.,3.,1.,0.,0.])))
    assert a["pre_groups"] == [["z"],["b","x"]]
    b = api.infer(m,cuts,sources.one(m,np.array([10.,3.,3.,3.,0.,0.])))
    assert b["candidates"] == ["z"] and not b["refusal"]
    return dict(exhaustive_rows=len(tests),permutation_examples=results[::2],
                rank_numerators=num.tolist(),tie_second=a["pre_groups"],tie_across_third=b["pre_groups"])


def run(sources, registry):
    out = []
    for g,family in [(35,"C2"),(44,"C2"),(53,"F1")]:
        x = registry(g)
        for n,p in itertools.product(("main","fixed"),("raw","proj")):
            spec = sources.spec(x,family,n)
            m,c = reuse.load_calibration(spec,n,p)
            assert c["source_version"] == reuse.ARCHIVE_VERSION
            obs = sources.one(m,np.zeros(m["q"]))
            r = api.infer(m,c,obs)
            assert r["applicable"] and r["pre_over_budget"] and r["over_budget"]
            assert not (r["alarm"] or r["refusal"] or r["alarm_over_budget"])
            assert r["p_mc"]==1. and not r["failure"]
            for changes,reason in [({"reference":""},"REFERENCE"),({"support":"bad"},"SUPPORT"),
                                    ({"valid":~obs["valid"]},"MISSING"),({"extra":0},"FIELDS")]:
                fail=api.infer(m,c,dict(obs,**changes))
                assert fail["refusal"] and not fail["applicable"] and fail["failure"]==reason
                assert not fail["pre_over_budget"] and not fail["alarm_over_budget"]
            assert api.infer(m,dict(c,version=reuse.ARCHIVE_VERSION),obs)["failure"]=="CUT_MISMATCH"
            assert reuse.current_case(dict(spec,support="bad"),obs,n,p)["failure"]=="NO_MATCH"
            assert api.apply(dict(spec,validated=False),c,obs,n,p)["failure"]=="DOMAIN"
            v=np.sqrt(spec["cov"].diagonal())
            shifted=dict(spec,profile="declared",reference="shared",cov=spec["cov"]+.25*np.outer(v,v))
            other=api.prepare(shifted,"declared",p)
            err=np.max(abs(other["W"]@shifted["cov"]@other["W"].T-np.eye(other["dim"])))
            assert err < 1e-10 and api.infer(other,c,obs)["failure"]=="CUT_MISMATCH"
            out.append(dict(g=g,noise=n,projection=p,cut=c["mc"],dim=m["dim"],zero=r,
                            negative_checks=8,non_diagonal_err=err))
    return dict(boundaries=synthetic(sources),nominal=out)
