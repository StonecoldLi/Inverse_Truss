"""S2-02 evaluation-side summaries of locked submissions. No input, output or inference here.

Call summarize(data, save). save(filename, list_of_dicts) is supplied by the caller.
The single scope pools seven levels, anchor pools four, primary and strong each pool
two, off_grid pools three. grade has a numeric d. These are overlapping views.
rep=all pools paired repetitions. n counts observations, states counts (g,case),
parents counts contributing structures. The unit of resampling is always a parent.
"""
from collections import Counter, defaultdict
import numpy as np


_COUNTS = ("truth_n pre_hit alarm no_alarm refusal failed over_budget any_wrong wrong_rods "
           "miss_list sent recovered top_hit unique_hit published missing interval_valid "
           "empty_ci covered").split()
_NUM = ("error", "l1", "zero_l1", "width", "width_correct")
_MEAS = _COUNTS + list(_NUM) + ["correct_ci_n"]
_COL = {name: j for j, name in enumerate(_MEAS)}
_BOOT = ("alarm", "pre_hit", "top_hit", "unique_hit", "published", "l1", "l1_minus_zero")
_GRADE = (.10, .15, .20, .25, .35, .50, .80)
_PRIMARY = (.10, .25)
_STRONG = (.50, .80)
_REPS = (1, 2, 3)


def _ratio(x, n):
    return float(x/n) if n else ""


def _design(branch, arms):
    """Pairs are defined a priori. No comparison mixes modalities or noise streams."""
    methods = ("A0", "Class2", "Class4") if branch == "mix" else ("nominal", "paired", "joint")
    scenarios = ("clean",) if branch == "mix" else ("clean", "bias")
    order = [(m, s) for s in scenarios for m in methods if (m, s) in arms]
    assert set(order) == set(arms)
    assert all((m, s) in arms for s in scenarios for m in methods if m != "joint")
    indices = {v: i for i, v in enumerate(order)}
    pairs = []
    for s in scenarios:
        for a, b in ((methods[1], methods[0]), (methods[2], methods[0]), (methods[2], methods[1])):
            if (a, s) in indices and (b, s) in indices:
                pairs.append((indices[a, s], indices[b, s]))
    if branch == "z":
        for m in methods:
            if (m, "bias") in indices and (m, "clean") in indices:
                pairs.append((indices[m, "bias"], indices[m, "clean"]))
    return order, pairs


def _groups(meta):
    """One-way strata, each crossed with the grade or grade pool and repetition."""
    cells = defaultdict(list)
    for i, r in enumerate(meta):
        levels = [("all", "all"), ("family", r["family"]), ("scale", r["scale"]),
                  ("design", int(r["design"])), ("graph", int(r["g"]))]
        scope = r["scope"]
        subsets = [(scope, "")]
        if scope == "single":
            d = round(float(r["d"]), 8)
            assert d in _GRADE and r["role"] in ("upper_chord", "lower_chord", "web")
            levels.extend([("role", r["role"]),
                           ("force_bin", "lt1kN" if float(r["min_kN"]) < 1. else "ge1kN")])
            subsets.append(("grade", d))
            if d in _PRIMARY + _STRONG:
                subsets.extend([("anchor", ""), ("primary" if d in _PRIMARY else "strong", "")])
            else:
                subsets.append(("off_grid", ""))
        else:
            assert scope in ("healthy", "pair")
        for name, d in subsets:
            for level, value in levels:
                for rep in ("all", r["rep"]):
                    cells[name, d, level, value, rep].append(i)
    return cells


def _resamples(k, cache):
    # Same PCG64 stream and index matrix for every subset of k sorted parents.
    # Group members and all their noise repeats move together.
    if k not in cache:
        rng = np.random.Generator(np.random.PCG64(2026122404))
        draw = rng.integers(0, k, size=(10000, k))
        weight = np.zeros((10000, k), dtype=float)
        np.add.at(weight, (np.arange(10000)[:, None], draw), 1.)
        cache[k] = weight
    return cache[k]


def _limits(values, starts, pairs, cache):
    """Bootstrap the ratio of sums, even with unequal counts in weak-force cells."""
    parents = len(starts)
    if parents <= 2:
        return None, None
    weights = _resamples(parents, cache)
    sizes = np.diff(np.r_[starts, len(values)])
    totals = np.add.reduceat(values, starts, axis=0)
    draws = (weights @ totals.reshape(parents, -1)) / (weights @ sizes)[:, None]
    draws = draws.reshape((-1,) + values.shape[1:])
    first, second = zip(*pairs)
    diff = draws[:, first, :-1] - draws[:, second, :-1]
    return (np.quantile(draws, [.025, .975], axis=0),
            np.quantile(diff, [.025, .975], axis=0))


def _bounds(ci, i, j):
    return ("", "") if ci is None else (float(ci[0, i, j]), float(ci[1, i, j]))


def _pack(r):
    vals = [int(r[k]) for k in _COUNTS]
    vals += [float(r[k]) if r[k] != "" else 0. for k in _NUM]
    vals.append(int(r["width_correct"] != ""))
    return vals


def _arm_metrics(head, total, ci, i, arm, values):
    method, scenario = arm
    n, scope, d = head["n"], head["scope"], head["d"]
    single = scope not in ("pair", "healthy")
    damage = scope != "healthy"
    t = {k: int(total[_COL[k]]) for k in _COUNTS}
    assert t["published"] + t["missing"] == t["alarm"] + t["no_alarm"] == n
    assert t["unique_hit"] <= t["top_hit"] <= min(t["alarm"], t["pre_hit"])
    relation = ""
    if d != "":
        if method in ("Class2", "Class4"):
            support = _PRIMARY if method == "Class2" else _PRIMARY + _STRONG
            relation = ("support" if d in support else
                        "interpolation" if min(support) < d < max(support) else "extrapolation")
        else:
            relation = "continuous"
    row = dict(**head, method=method, scenario=scenario, grade_relation=relation, **t)
    row.update(pre_without_hit=t["pre_hit"]-t["top_hit"], alarm_rate=t["alarm"]/n,
               pre_rate=t["pre_hit"]/n if damage else "", top_rate=t["top_hit"]/n if damage else "",
               top_given_alarm=_ratio(t["top_hit"], t["alarm"]) if damage else "",
               unique_rate=t["unique_hit"]/n if single else "",
               rod_recall=_ratio(t["recovered"], t["truth_n"]),
               release_rate=t["published"]/n, wrong_rate=t["any_wrong"]/n,
               conditional_mae=_ratio(total[_COL["error"]], t["unique_hit"]),
               mean_l1=float(total[_COL["l1"]]/n), constant_zero=float(total[_COL["zero_l1"]]/n),
               l1_minus_zero=float(values[:, -1].mean()),
               l1_lower_n=int((values[:, -1]<0).sum()), l1_higher_n=int((values[:, -1]>0).sum()),
               l1_equal_n=int((values[:, -1]==0).sum()),
               ci_coverage_correct=_ratio(t["covered"], t["unique_hit"]),
               ci_coverage_all=t["covered"]/n if single else "",
               mean_width=_ratio(total[_COL["width"]], t["interval_valid"]),
               correct_ci_n=int(total[_COL["correct_ci_n"]]),
               mean_width_correct=_ratio(total[_COL["width_correct"]], total[_COL["correct_ci_n"]]),
               pair_misspecification=int(scope=="pair"))
    for j, k in enumerate(_BOOT):
        defined = (k!="unique_hit" or single) and (k not in ("pre_hit", "top_hit") or damage)
        row[k+"_lo"], row[k+"_hi"] = _bounds(ci,i,j) if defined else ("","")
    return row


def _paired_rows(head, order, pairs, values, interval, diff_ci, output):
    """A minus B. For binary outcomes, added and lost count flips to 1 and to 0.

    For top_hit only, split flips by whether both algorithms had pre-hit. A shared
    pre-hit with different decisions is a gate difference, not evidence of a
    better ranking. Thresholds remain method-specific. Lower L1 is better.
    """
    scope = head["scope"]
    for p, (a,b) in enumerate(pairs):
        left, right = order[a], order[b]
        change = values[:,a,:-1] - values[:,b,:-1]
        for j,k in enumerate(_BOOT[:-1]):
            if scope=="healthy" and k in ("pre_hit","top_hit","unique_hit"):
                continue
            if scope=="pair" and k=="unique_hit":
                continue
            x = change[:,j]
            add, lost = int((x>0).sum()), int((x<0).sum())
            same_add = same_lost = only_add = only_lost = ""
            if k=="top_hit":
                shared = (values[:,a,1] == 1) & (values[:,b,1] == 1)
                same_add = int(((x>0)&shared).sum())
                same_lost = int(((x<0)&shared).sum())
                only_add, only_lost = add-same_add, lost-same_lost
            lo,hi = _bounds(diff_ci,p,j)
            output.append(dict(**head,A=left[0],B=right[0],scenario_A=left[1],scenario_B=right[1],
                metric=k,added=add if k!="l1" else "",lost=lost if k!="l1" else "",
                lower_n=lost if k=="l1" else "",higher_n=add if k=="l1" else "",
                unchanged=int(len(x)-add-lost),A_minus_B=float(x.mean()),lo=lo,hi=hi,
                shared_pre_added=same_add,shared_pre_lost=same_lost,
                exclusive_pre_added=only_add,exclusive_pre_lost=only_lost))
    for i,(method,scenario) in enumerate(order):
        x = values[:,i,-1]
        lo,hi = _bounds(interval,i,-1)
        output.append(dict(**head,A=method,B="zero",scenario_A=scenario,scenario_B=scenario,
            metric="l1",added="",lost="",lower_n=int((x<0).sum()),higher_n=int((x>0).sum()),
            unchanged=int((x==0).sum()), A_minus_B=float(x.mean()),lo=lo,hi=hi,
            shared_pre_added="",shared_pre_lost="",exclusive_pre_added="",exclusive_pre_lost=""))


def summarize(data, save):
    """Write four tables using only the score side's in-memory, already locked records."""
    branches = defaultdict(lambda: defaultdict(dict))
    for r in data:
        sub = branches[r["branch"]][r["method"],r["scenario"]]
        key = (int(r["g"]),int(r["rep"]),r["case"])
        assert key not in sub
        sub[key] = r
    assert set(branches)=={"mix","z"}
    cache, quantitative, paired = {}, [], []
    sev_fields = ("branch method scenario rep scope d level value parents states n grade_relation "
                  "published missing release_rate unique_hit unique_rate conditional_mae "
                  "wrong_rods any_wrong failed refusal mean_l1 l1_lo l1_hi constant_zero "
                  "l1_minus_zero l1_minus_zero_lo l1_minus_zero_hi l1_lower_n l1_higher_n l1_equal_n "
                  "interval_valid empty_ci correct_ci_n covered ci_coverage_correct ci_coverage_all "
                  "mean_width mean_width_correct pair_misspecification").split()
    for branch, filename in (("mix","off_grid.csv"),("z","reference.csv")):
        arms = branches[branch]
        order, pairs = _design(branch,arms)
        keys = sorted(arms[order[0]])
        assert len(keys)==5220 and all(sorted(a)==keys for a in arms.values())
        meta = [arms[order[0]][k] for k in keys]
        groups = Counter((int(r["g"]),int(r["rep"]),r["scope"]) for r in meta)
        assert groups=={(g,rep,scope):n for g in range(25,55) for rep in _REPS
                        for scope,n in (("healthy",12),("single",42),("pair",4))}
        meta_check = ("family","scale","design","scope","role","d","min_kN","truth_n","zero_l1")
        for arm in order[1:]:
            for k,m in zip(keys,meta):
                assert all(arms[arm][k][f]==m[f] for f in meta_check), (arm,k)
        matrix = np.asarray([[_pack(arms[arm][key]) for arm in order] for key in keys],float)
        assert np.isfinite(matrix).all()
        sim = matrix[:,:,[ _COL[f] for f in _BOOT[:-1]] + [_COL["zero_l1"]]].copy()
        sim[:,:,-1] = sim[:,:,-2]-sim[:,:,-1]
        gs = np.asarray([k[0] for k in keys])
        results = []
        for (scope,d,level,value,rep), positions in _groups(meta).items():
            loc = np.asarray(positions,dtype=int)
            starts = np.r_[0, np.flatnonzero(np.diff(gs[loc]))+1]
            n = len(loc)
            repeats = 3 if rep=="all" else 1
            assert n%repeats==0 and len({(keys[i][0],keys[i][2]) for i in positions}) == n//repeats
            head = dict(branch=branch,rep=rep,scope=scope,d=d,level=level,value=value,
                        parents=len(starts),states=n//repeats,n=n)
            scores = sim[loc]
            interval, diff_ci = _limits(scores,starts,pairs,cache)
            totals = matrix[loc].sum(axis=0)
            for i,arm in enumerate(order):
                row = _arm_metrics(head,totals[i],interval,i,arm,scores[:,i])
                results.append(row)
                quantitative.append({k:row[k] for k in sev_fields})
            _paired_rows(head,order,pairs,scores,interval,diff_ci,paired)
        save(filename,results)
    save("severity.csv",quantitative)
    save("paired.csv",paired)
