"""Paired E contrasts from saved scores only. Run python -B paired_E.py after bars finish.

Each value is right minus left on common strong, valid items within parent and
seed. For seed=mean retain parents with a defined contrast in all three seeds.
Counts ending in _runs include seed repeats. The independent unit is a parent.
"""
from collections import defaultdict
from tables import L, O, Q, SEEDS, ci, need, np, parent_records, savecsv

CONTRASTS = (
    ("0aP_130", "0bP_130"), ("0bP_130", "1aP_130"), ("0bP_130", "1bP_130"),
    ("Classic_T20", "Arm2_T20"), ("0aH_130", "0aP_130"), ("0aP_130", "recover"),
)
ROLES = ("upper_chord", "lower_chord", "web")


def models(left, right, seed):
    # The deterministic cold start has just one stored execution.
    return f"{left}_{0 if left == 'Classic_T20' else seed}", f"{right}_{seed}"


def collect(out, tag, key, seed, strong, valid, metrics):
    mask = strong & valid
    counts = len(strong), int(strong.sum()), int(mask.sum())
    for name, (x, y) in metrics.items():
        dst = out[(*key, name)][seed]
        need(tag not in dst, "duplicate paired E parent")
        if counts[2]:
            a, b = float(x[mask].mean()), float(y[mask].mean())
            need(np.isfinite([a, b]).all(), "nonfinite common scores")
        else:
            a = b = None
        dst[tag] = (*counts, a, b)


def draws(out):
    for tag in L["test"]:
        data = defaultdict(dict)
        for r in parent_records(tag)[1]:
            k = (r["key"], r["q"])
            bucket = data[r["model"]]
            need(r["tag"] == tag and k not in bucket, "wrong or duplicate draw key")
            bucket[k] = r
        groups = defaultdict(list)
        ref = data["LU"]
        need(len(ref) == (22 if tag in L["E"] else 18) * len(Q), "draw count")
        for k, r in ref.items():
            mode, case, q = r["mechanism"], r["case"], r["q"]
            panel = "region" if r["role"] == "region" else ("A" if mode == "A" else "MG")
            groups[panel, mode, case, q].append(k)
            groups[panel, "all", "all", q].append(k)
        meta = ("members", "d", "role", "case", "mechanism", "strong", "norm_true", "tau")
        for left, right in CONTRASTS:
            for seed in SEEDS:
                a, b = (data[m] for m in models(left, right, seed))
                need(a.keys() == b.keys() == ref.keys(), "draw key coverage")
                need(all(a[k][f] == b[k][f] == ref[k][f] for k in ref for f in meta), "draw mismatch")
                for (panel, mode, case, q), keys in groups.items():
                    strong = np.array([ref[k]["strong"] == "1" for k in keys])
                    valid = np.array([a[k]["eligible"] == b[k]["eligible"] == "1" for k in keys])
                    metrics = {v: tuple(np.array([float(s[k][v] or "nan") for k in keys])
                                        for s in (a, b)) for v in ("relative", "win")}
                    key = ("draw_" + panel, mode, case, "draw", q, "all", left, right)
                    collect(out, tag, key, seed, strong, valid, metrics)


def bars(out, tags):
    for tag in tags:
        for mode in ("M", "G"):
            names = {m for l, r in CONTRASTS for seed in SEEDS for m in models(l, r, seed)}
            data = {}
            for name in sorted(names):
                with np.load(O / "bars" / tag / f"{mode}_{name}.npz", allow_pickle=False) as z:
                    data[name] = {k: z[k] for k in z if k in ("member", "role", "den", "strong", "error")
                                  or k[:-1] in ("cos", "ratio", "scaled", "valid")}
            ref = next(iter(data.values()))
            roles = ref["role"]
            need(len(set(ref["member"])) == len(roles) and set(roles) == set(ROLES), "bar roster")
            for s in data.values():
                need(all(np.array_equal(s[k], ref[k]) for k in ("member", "role", "den", "strong")),
                     "bar alignment")
                need(np.isfinite(s["error"]).all(), "missing increment")
            for left, right in CONTRASTS:
                for seed in SEEDS:
                    a, b = (data[m] for m in models(left, right, seed))
                    for j, q in enumerate(Q):
                        for role in ("all", *ROLES):
                            ix = slice(None) if role == "all" else roles == role
                            strong = ref["strong"][j, ix]
                            den = ref["den"][j, ix]
                            err = tuple(s["error"][j, ix] for s in (a, b))
                            # One finite increment per member, shared by both derivative points.
                            metrics = dict(relative=tuple(e / np.where(strong, den, 1.) for e in err),
                                           win=tuple(e < den for e in err))
                            key = ("bars_increment", mode, "C06", "0->0.10", q, role, left, right)
                            collect(out, tag, key, seed, strong, np.ones_like(strong), metrics)
                            for i, d in (("0", "0"), ("1", "0.10")):
                                valid = a["valid" + i][j, ix] & b["valid" + i][j, ix]
                                metrics = {k: tuple(s[k + i][j, ix] for s in (a, b))
                                           for k in ("cos", "ratio", "scaled")}
                                metrics["negative"] = tuple(x < 0 for x in metrics["cos"])
                                key = ("bars_direction", mode, "C06", d, q, role, left, right)
                                collect(out, tag, key, seed, strong, valid, metrics)


def summarize(out):
    columns = ("panel", "mode", "case", "d", "q", "role", "left", "right", "metric")
    for key, by_seed in sorted(out.items()):
        by_family = key[0] not in ("draw_MG", "draw_A")
        tags = L["E"] if by_family else L["test"]
        need(all(set(by_seed[s]) == set(tags) for s in SEEDS), "parent roster")
        for seed in (*SEEDS, "mean"):
            seeds = SEEDS if seed == "mean" else (seed,)
            selected = {}
            points = strong = common = used = 0
            for t in tags:
                vals = [by_seed[s][t] for s in seeds]
                need(len({v[:2] for v in vals}) == 1, "different seed targets")
                points += vals[0][0]
                strong += vals[0][1]
                n = sum(v[2] for v in vals)
                common += n
                if all(v[2] for v in vals):
                    selected[t] = sum(v[4] - v[3] for v in vals) / len(vals)
                    used += n
            result = ci(selected, by_family)
            yield dict(**dict(zip(columns, key)), seed=seed, parents=len(tags), points_per_seed=points,
                       strong_per_seed=strong, common_runs=common, used_runs=used,
                       strata="family" if by_family else "family_scale", **result)


def main():
    need(len(L["test"]) == 40 and len(L["E"]) == 15, "roster")
    out = defaultdict(lambda: defaultdict(dict))
    draws(out)
    bars(out, L["E"])
    results = list(summarize(out))
    counts = dict(draw_MG=480, draw_A=240, draw_region=60, bars_increment=26320, bars_direction=26320)
    need(len(results) == len(CONTRASTS) * (len(SEEDS)+1) * len(Q) * (13*2 + 2*4*(2+2*4)), "strata")
    for r in results:
        if r["role"] == "all" and (r["mode"] == "all" or r["panel"].startswith("bars_")):
            need(r["points_per_seed"] == counts[r["panel"]], "scope")
    savecsv("tables/paired_E.csv", results)
    print("paired_E", len(results), counts)


if __name__ == "__main__":
    main()
