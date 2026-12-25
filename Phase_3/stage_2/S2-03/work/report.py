"""S2-03. Aggregate frozen scores and graph-paired differences, without estimator access.

The caller supplies rows, ordered comparisons (A, B, contrast) and save(name, rows).
Every named configuration has all 1,200 evaluation keys, including failed cases.
The four grade views overlap primary or strong. Grouping never makes new trials.
"""
from collections import Counter, defaultdict
import numpy as np


_COUNTS = ("truth_n pre_hit alarm no_alarm refusal failed over_budget any_wrong wrong_rods "
           "miss_list sent recovered top_hit unique_hit published missing interval_valid "
           "empty_ci covered").split()
_FLOAT = ("error", "l1", "zero_l1", "width", "width_correct")
_POS = {k: j for j, k in enumerate(_COUNTS + list(_FLOAT) + ["correct_ci_n"])}
_BOOT = ("alarm", "pre_hit", "top_hit", "unique_hit", "published", "l1", "l1_minus_zero")
_PAIR = _BOOT[:-1]
_META = ("family", "scale", "design", "scope", "role", "d", "min_kN", "truth_n", "zero_l1")
_N = 10000
_SEED = 2026122504


def _ratio(x, n):
    return float(x / n) if n else ""


def _pack(r):
    a = [int(r[k]) for k in _COUNTS]
    a.extend(float(r[k]) if r[k] != "" else 0. for k in _FLOAT)
    a.append(int(r["width_correct"] != ""))
    return a


def _cells(meta):
    groups = defaultdict(list)
    for i, r in enumerate(meta):
        scope = r["scope"]
        looks = [(scope, "")]
        levels = [("all", "all"), ("family", r["family"]), ("scale", r["scale"]),
                  ("design", int(r["design"])), ("graph", int(r["g"]))]
        if scope in ("primary", "strong"):
            d = float(r["d"])
            assert d in ((.1, .25) if scope == "primary" else (.5, .8))
            assert r["role"] in ("upper_chord", "lower_chord", "web")
            looks.append(("grade", d))
            levels.extend([("role", r["role"]),
                           ("force_bin", "lt1kN" if float(r["min_kN"]) < 1. else "ge1kN")])
        else:
            assert scope in ("healthy", "pair")
        for sub, d in looks:
            for level, value in levels:
                groups[sub, d, level, value].append(i)
    return groups


def _weights(n, cache):
    """Each column draws n whole parents, indexed by ascending contributing g."""
    if n not in cache:
        rng = np.random.Generator(np.random.PCG64(_SEED))
        draws = rng.integers(n, size=(_N, n))
        w = np.zeros((_N, n))
        np.add.at(w, (np.arange(_N)[:, None], draws), 1.)
        assert np.all(w.sum(axis=1) == n)
        cache[n] = w.T.copy()
    return cache[n]


def _quantiles(columns, sizes, cache):
    """Bootstrap ratios of sums. Duplicate parent profiles share a calculation.

    A column in chunks @ w is one resample. Subgroups such as weak rods may
    contribute unequal numbers of rows per parent, so also resample sizes.
    Work in blocks of at most 96 profiles, independent of configuration count.
    """
    w = _weights(len(sizes), cache)
    denom = sizes @ w
    distinct, refs, kept = {}, [], []
    for values in columns:
        key = values.tobytes()
        if key not in distinct:
            distinct[key] = len(kept)
            kept.append(values)
        refs.append(distinct[key])
    out = np.empty((len(kept), 2))
    for start in range(0, len(kept), 96):
        samples = np.asarray(kept[start:start + 96]) @ w
        samples /= denom
        out[start:start + len(samples)] = np.quantile(
            samples, [.025, .975], axis=1, overwrite_input=True).T
    return out[refs]


def _intervals(parent_totals, sizes, left, right, cache):
    # Binary and L1 differences share a denominator on exactly aligned keys.
    deltas = parent_totals[:, left, :-1] - parent_totals[:, right, :-1]
    if len(sizes) <= 2:
        return None, None, deltas
    arms = parent_totals.reshape(len(sizes), -1)
    contrasts = deltas.reshape(len(sizes), -1)
    cols = np.ascontiguousarray(np.concatenate([arms, contrasts], axis=1).T)
    q = _quantiles(cols, sizes, cache)
    return (q[:arms.shape[1]].reshape(-1, len(_BOOT), 2),
            q[arms.shape[1]:].reshape(-1, len(_PAIR), 2), deltas)


def _bounds(ci, i, j):
    return ("", "") if ci is None else (float(ci[i, j, 0]), float(ci[i, j, 1]))


def _defined(scope, metric):
    if metric in ("pre_hit", "top_hit"):
        return scope != "healthy"
    if metric == "unique_hit":
        return scope not in ("healthy", "pair")
    return True


def _summary(head, desc, totals, values, ci, i):
    scope, n = head["scope"], head["n"]
    single = scope not in ("pair", "healthy")
    damaged = scope != "healthy"
    t = {k: int(totals[_POS[k]]) for k in _COUNTS}
    assert t["alarm"] + t["no_alarm"] == t["published"] + t["missing"] == n
    assert t["unique_hit"] <= t["top_hit"] <= min(t["pre_hit"], t["alarm"])
    assert t["sent"] == t["wrong_rods"] + t["recovered"]
    assert t["sent"] <= 3 * t["alarm"] and t["covered"] <= t["unique_hit"]
    gap = values[:, -1]
    valid_correct = int(totals[_POS["correct_ci_n"]])
    out = dict(**desc, **head, **t)
    out.update(pre_without_hit=t["pre_hit"] - t["top_hit"], alarm_rate=t["alarm"]/n,
               pre_rate=t["pre_hit"]/n if damaged else "",
               top_rate=t["top_hit"]/n if damaged else "",
               top_given_alarm=_ratio(t["top_hit"], t["alarm"]) if damaged else "",
               unique_rate=t["unique_hit"]/n if single else "",
               rod_recall=_ratio(t["recovered"], t["truth_n"]),
               release_rate=t["published"]/n, wrong_rate=t["any_wrong"]/n,
               wrong_first=t["published"] - t["unique_hit"] if single else "",
               conditional_mae=_ratio(totals[_POS["error"]], t["unique_hit"]),
               mean_l1=float(totals[_POS["l1"]]/n),
               constant_zero=float(totals[_POS["zero_l1"]]/n),
               l1_minus_zero=float(gap.mean()), l1_lower_n=int((gap < 0).sum()),
               l1_higher_n=int((gap > 0).sum()), l1_equal_n=int((gap == 0).sum()),
               ci_coverage_correct=_ratio(t["covered"], t["unique_hit"]),
               ci_coverage_all=t["covered"]/n if single else "",
               mean_width=_ratio(totals[_POS["width"]], t["interval_valid"]),
               correct_ci_n=valid_correct,
               mean_width_correct=_ratio(totals[_POS["width_correct"]], valid_correct),
               pair_misspecification=int(scope == "pair"))
    for j, metric in enumerate(_BOOT):
        bounds = _bounds(ci, i, j) if _defined(scope, metric) else ("", "")
        out[metric+"_lo"], out[metric+"_hi"] = bounds
    return out


def _pairs(head, comparisons, values, left, right, ci, deltas, out):
    # Aggregate on identical cases. Added = A only, lost = B only.
    # A shared pre-hit with different issued results is a release difference.
    diff = values[:, left, :-1] - values[:, right, :-1]
    up = (diff > 0).sum(axis=0)
    down = (diff < 0).sum(axis=0)
    mean = diff.mean(axis=0)
    both_pre = (values[:, left, 1] == 1) & (values[:, right, 1] == 1)
    same_a = ((diff[:, :, 2] > 0) & both_pre).sum(axis=0)
    same_b = ((diff[:, :, 2] < 0) & both_pre).sum(axis=0)
    more = (deltas > 0).sum(axis=0)
    less = (deltas < 0).sum(axis=0)
    for i, (a, b, code) in enumerate(comparisons):
        for j, metric in enumerate(_PAIR):
            if not _defined(head["scope"], metric):
                continue
            plus, minus = int(up[i, j]), int(down[i, j])
            loss = metric == "l1"
            sa = sb = ea = eb = ""
            if metric == "top_hit":
                sa, sb = int(same_a[i]), int(same_b[i])
                ea, eb = plus - sa, minus - sb
            lo, hi = _bounds(ci, i, j)
            out.append(dict(**head, A=a, B=b, contrast=code, metric=metric,
                added="" if loss else plus, lost="" if loss else minus,
                lower_n=minus if loss else "", higher_n=plus if loss else "",
                unchanged=head["n"] - plus - minus, A_minus_B=float(mean[i, j]),
                lo=lo, hi=hi, shared_pre_added=sa, shared_pre_lost=sb,
                exclusive_pre_added=ea, exclusive_pre_lost=eb,
                parents_higher=int(more[i, j]), parents_lower=int(less[i, j])))


def summarize(data, comparisons, save):
    """Export grid.csv and paired.csv once each. All labels stay on the scoring side."""
    by_cfg, desc = defaultdict(dict), {}
    for r in data:
        cfg = r["cfg"]
        key = (int(r["g"]), int(r["case"]))
        description = {f:r[f] for f in ("cfg", "rate", "noise", "arm")}
        assert desc.setdefault(cfg, description) == description
        assert key not in by_cfg[cfg], (cfg, key)
        by_cfg[cfg][key] = r
    order = list(by_cfg)
    index = {v:i for i, v in enumerate(order)}
    comparisons = list(comparisons)
    assert len(set(map(tuple, comparisons))) == len(comparisons)
    left = np.array([index[a] for a,b,c in comparisons], dtype=np.intp)
    right = np.array([index[b] for a,b,c in comparisons], dtype=np.intp)
    keys = sorted(by_cfg[order[0]])
    meta = [by_cfg[order[0]][key] for key in keys]
    assert len(keys) == 1200
    assert Counter((int(r["g"]), r["scope"]) for r in meta) == {
        (g, s):n for g in range(25, 55)
        for s,n in (("primary",12), ("strong",12), ("healthy",12), ("pair",4))}
    gs = np.asarray([g for g, case in keys])
    records = np.empty((len(keys), len(order), len(_POS)))
    for i, cfg in enumerate(order):
        cfg_data = by_cfg[cfg]
        assert sorted(cfg_data) == keys
        for j, key in enumerate(keys):
            r = cfg_data[key]
            assert all(r[k] == meta[j][k] for k in _META), (cfg, key)
            records[j, i] = _pack(r)
    assert np.isfinite(records).all()
    values = records[:, :, [_POS[f] for f in _PAIR] + [_POS["zero_l1"]]].copy()
    values[:, :, -1] = values[:, :, -2] - values[:, :, -1]
    cache, grid, paired = {}, [], []
    for (scope, d, level, value), positions in _cells(meta).items():
        take = np.asarray(positions, dtype=np.intp)
        starts = np.r_[0, np.flatnonzero(np.diff(gs[take])) + 1]
        sizes = np.diff(np.r_[starts, len(take)])
        head = dict(scope=scope, d=d, level=level, value=value, parents=len(sizes), n=len(take))
        scores = values[take]
        totals = records[take].sum(axis=0)
        grouped = np.add.reduceat(scores, starts, axis=0)
        ci, diff_ci, deltas = _intervals(grouped, sizes, left, right, cache)
        for i, cfg in enumerate(order):
            grid.append(_summary(head, desc[cfg], totals[i], scores[:, i], ci, i))
        _pairs(head, comparisons, scores, left, right, diff_ci, deltas, paired)
    save("grid.csv", grid)
    save("paired.csv", paired)
