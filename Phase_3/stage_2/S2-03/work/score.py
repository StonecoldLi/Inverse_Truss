"""S2-03 evaluator. Call only after the prediction file has been fixed and verified."""
import json


def _names(field):
    values = field.split("|") if field else []
    assert len(values) <= 3 and len(set(values)) == len(values) and all(values)
    return set(values)


def score(v, t, graph):
    """Score one submitted CSV row against its original graph/observation label."""
    g, j = int(v["g"]), int(v["j"])
    assert (g, j) == (int(t["g"]), int(t["j"]))
    assert g == int(graph.get("g", g))
    target = {t[k]: float(t[d]) for k, d in (("member", "d"), ("member2", "d2")) if t[k]}
    truth = set(target)
    assert len(truth) == {"healthy": 0, "primary": 1, "strong": 1, "pair": 2}[t["scope"]]
    assert all(0. < d <= .8 for d in target.values())
    single = len(truth) == 1
    pre, issued = _names(v["pre"]), _names(v["candidates"])
    alarm, refusal, valid = (int(v[k]) for k in ("alarm", "refusal", "applicable"))
    assert all(i in (0, 1) for i in (alarm, refusal, valid))
    if valid:
        improved = int(v["improved"])
        assert alarm == int(float(v["score"]) > float(v["cut"]) and improved)
        assert alarm == int(float(v["p_mc"]) <= .05 and improved)
    # An alarm with a first tie too large to report still counts as an alarm.
    assert issued == (pre if alarm and not refusal else set())
    first = v["first"]
    assert bool(first) == bool(issued and int(v["group_n"]) == 1)
    assert not first or first in issued
    estimate = {first: float(v["estimate"])} if first else {}
    assert all(0. <= a <= .8 for a in estimate.values())
    published = int(bool(first))
    hit = int(published and {first} == truth)
    err = abs(estimate[first] - target[first]) if hit else ""
    zero = sum(target.values())
    # Keep unreported, partial-pair and wrong-rod cases in the same full-vector loss.
    l1 = sum(abs(estimate.get(k, 0.) - target.get(k, 0.)) for k in sorted(truth | set(estimate)))
    ci = json.loads(v["interval"] or "null")
    assert published == int(ci is not None)
    if ci:
        assert len(ci) == 2 and 0. <= ci[0] <= ci[1] <= .8
    covered = int(bool(hit and ci and ci[0] - 1e-14 <= target[first] <= ci[1] + 1e-14))
    width = ci[1] - ci[0] if ci else ""
    return dict(g=g, j=j, case=t["row"], family=graph["family"], scale=graph["scale"],
                design=int(graph["design"]), cfg=v["cfg"], rate=int(v["rate"]),
                noise=v["noise"], arm=v["arm"], scope=t["scope"],
                role=t["role"] if single else "", d=float(t["d"]) if single else "",
                min_kN=float(t["min_kN"]) if single else "", truth_n=len(truth),
                pre_hit=int(bool(truth and truth <= pre)), alarm=alarm, no_alarm=1-alarm,
                refusal=refusal, failed=1-valid, over_budget=int(v["over_budget"]),
                any_wrong=int(bool(issued-truth)), wrong_rods=len(issued-truth),
                miss_list=int(bool(issued and truth-issued)), sent=len(issued),
                recovered=len(issued & truth), top_hit=int(bool(truth and truth <= issued)),
                unique_hit=hit, published=published, missing=1-published, error=err,
                l1=l1, zero_l1=zero, interval_valid=int(bool(ci)), empty_ci=int(ci == []),
                covered=covered, width=width, width_correct=width if hit else "",
                failure=v["failure"])
