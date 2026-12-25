"""Supplementary comparisons in S2-03/1.1.0. Evaluation after submission only."""
from collections import Counter


def _contrasts():
    pairs = []

    def add(prefix, a, b, contrast):
        pairs.append((prefix + "_" + a, prefix + "_" + b, contrast))

    add("main10", "pool", "pool_tri", "pool_free_vs_tri")
    add("main10", "one", "one_tri", "one_free_vs_tri")
    add("main10", "pool_tri", "z", "pool_tri_vs_z")
    add("main10", "one_tri", "axis", "one_tri_vs_axis")
    for prefix in ("equal10", "mid10", "fixed10"):
        for arm in ("axis", "pool", "z"):
            add(prefix, arm + "_reopt", arm, arm + "_reopt_vs_frozen")
        add(prefix, "axis_reopt", "site", "same_sites_reopt_vs_z")
        add(prefix, "pool_reopt", "z", "pool_reopt_vs_frozen_z")
        add(prefix, "axis_reopt", "z_reopt", "old_sites_axis_vs_reopt_z")
        add(prefix, "pool_reopt", "z_reopt", "pool_reopt_vs_reopt_z")
        add(prefix, "axis_reseat", "z_reopt", "new_sites_axis_vs_reopt_z")
        add(prefix, "axis_reseat", "axis_reopt", "new_vs_old_sites_axis")
    for prefix in ("main10", "equal10", "mid10", "fixed10", "main1", "main25", "main100"):
        add(prefix, "xyz", "z_rep3", "xyz_vs_repeated_z")
        if prefix != "main100":
            add(prefix, "z_rep3", "z3", "repeated_vs_distinct_z")
        add(prefix, "z_rep3", "site", "repeated_vs_single_z")
    assert len(pairs) == len({(a, b) for a, b, _ in pairs}) == 51
    return pairs


def _overview(cfg, new, cells):
    p, h, s, two = (cells[cfg, scope, ""] for scope in ("primary", "healthy", "strong", "pair"))
    upper = cells[cfg, "grade", .8]
    assert [r["n"] for r in (p, h, s, two, upper)] == [360, 360, 360, 120, 180]
    assert all(r["parents"] == 30 for r in (p, h, s, two, upper))
    out = dict(cfg=cfg, new=int(cfg in new), rate=p["rate"], arm=p["arm"], noise=p["noise"],
               graphs=p["parents"], primary_n=p["n"], pre=p["pre_hit"], alarm=p["alarm"],
               top=p["top_hit"], top_lo=p["top_hit_lo"], top_hi=p["top_hit_hi"],
               unique=p["unique_hit"], issued=p["published"], release_rate=p["release_rate"],
               missing=p["missing"], wrong_first=p["wrong_first"], wrong_list=p["any_wrong"],
               miss_list=p["miss_list"], refusal=p["refusal"], failed=p["failed"],
               over_budget=p["over_budget"], mae=p["conditional_mae"], L1=p["mean_l1"],
               zero=p["constant_zero"], L1_minus_zero=p["l1_minus_zero"],
               healthy_fp=h["alarm"], healthy_n=h["n"], healthy_fp_rate=h["alarm_rate"],
               strong_top=s["top_hit"], strong_n=s["n"], strong_unique=s["unique_hit"],
               strong_L1=s["mean_l1"], strong_zero=s["constant_zero"],
               pair_top=two["top_hit"], pair_n=two["n"], pair_recovered=two["recovered"],
               pair_rods=two["truth_n"], pair_L1=two["mean_l1"], pair_zero=two["constant_zero"],
               d80_n=upper["n"], d80_unique=upper["unique_hit"])
    # Coverage denominators retain every correct unique decision, including empty intervals.
    for prefix, row in (("primary", p), ("strong", s), ("d80", upper)):
        empty_correct = row["unique_hit"] - row["correct_ci_n"]
        assert 0 <= empty_correct <= row["empty_ci"]
        assert 0 <= row["covered"] <= row["correct_ci_n"]
        out[prefix + "_empty_ci"] = row["empty_ci"]
        out[prefix + "_empty_correct"] = empty_correct
        out[prefix + "_covered"] = row["covered"]
        out[prefix + "_coverage_correct"] = row["ci_coverage_correct"]
        out[prefix + "_coverage_all"] = row["ci_coverage_all"]
    return out


def _primary(a, b, contrast, summary, paired):
    x, y = summary[a], summary[b]
    r = paired[a, b, "top_hit"]
    assert r["n"] == x["primary_n"] == y["primary_n"] and r["parents"] == 30
    assert r["contrast"] == contrast
    assert r["added"] - r["lost"] == x["top"] - y["top"]
    assert r["added"] + r["lost"] + r["unchanged"] == r["n"]
    out = dict(contrast=contrast, A=a, B=b, parents=r["parents"], n=r["n"],
               A_top=x["top"], B_top=y["top"], added=r["added"], lost=r["lost"],
               delta_pp=round(100 * r["A_minus_B"], 5), lo_pp=round(100 * r["lo"], 5),
               hi_pp=round(100 * r["hi"], 5), A_pre=x["pre"], B_pre=y["pre"],
               A_healthy_fp=x["healthy_fp"], B_healthy_fp=y["healthy_fp"],
               A_L1=x["L1"], B_L1=y["L1"])
    for metric, column in (("pre_hit", "pre"), ("alarm", "alarm"), ("unique_hit", "unique"),
                           ("published", "issued")):
        pair = paired[a, b, metric]
        assert pair["added"] - pair["lost"] == x[column] - y[column]
        out[column + "_added"] = pair["added"]
        out[column + "_lost"] = pair["lost"]
    for col in ("unique", "alarm", "wrong_first", "wrong_list", "issued", "mae", "zero",
                "healthy_n", "strong_top", "strong_n", "pair_top", "pair_n"):
        out["A_" + col], out["B_" + col] = x[col], y[col]
    loss = paired[a, b, "l1"]
    assert abs(loss["A_minus_B"] - (x["L1"] - y["L1"])) < 1e-12
    out.update(L1_diff=loss["A_minus_B"], L1_lo=loss["lo"], L1_hi=loss["hi"])
    return out


def make(data, report, save):
    """Aggregate only these comparisons using the frozen S2-03/1.0.0 report module."""
    comparisons = _contrasts()
    order = list(dict.fromkeys(cfg for a, b, _ in comparisons for cfg in (a, b)))
    selected = set(order)
    new = {cfg for cfg in selected if cfg.endswith(("_tri", "_reopt", "_reseat", "_rep3"))}
    assert len(new) == 21 and len(order) == 54
    assert all(a in new or b in new for a, b, _ in comparisons)
    subset = [r for r in data if r["cfg"] in selected]
    assert Counter(r["cfg"] for r in subset) == {cfg: 1200 for cfg in selected}
    assert all(r["cfg"] == f'{r["noise"]}{r["rate"]}_{r["arm"]}' for r in subset)
    assert report._N == 10000 and report._SEED == 2026122504
    tables = {}

    def collect(name, rows):
        assert name in ("grid.csv", "paired.csv") and name not in tables
        tables[name] = rows

    report.summarize(subset, comparisons, collect)
    cells = {(r["cfg"], r["scope"], r["d"]): r for r in tables["grid.csv"] if r["level"] == "all"}
    assert len(cells) == 8 * len(selected)
    summary = {cfg: _overview(cfg, new, cells) for cfg in order}
    paired = {(r["A"], r["B"], r["metric"]): r for r in tables["paired.csv"]
              if r["scope"] == "primary" and r["level"] == "all"}
    assert len(paired) == 6 * len(comparisons)
    primary = [_primary(a, b, tag, summary, paired) for a, b, tag in comparisons]
    save("comparisons.csv", [dict(A=a, B=b, contrast=tag) for a, b, tag in comparisons])
    save("grid.csv", tables["grid.csv"])
    save("paired.csv", tables["paired.csv"])
    save("primary_pairs.csv", primary)
    save("overview.csv", list(summary.values()))
