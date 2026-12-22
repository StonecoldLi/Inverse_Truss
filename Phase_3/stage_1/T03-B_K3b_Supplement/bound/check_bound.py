"""Independent diagnostic of the T03-B single-rod Gaussian upper bounds.

Offline only. No training, no prediction, no import of project modules.
Usage: python -I -B check_bound.py [new_output_subdirectory_name]
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import csv
import datetime
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback
from collections import Counter, defaultdict
from itertools import product

import numpy as np
import scipy
from scipy.optimize import brentq
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.special import ndtr, ndtri
from threadpoolctl import threadpool_info, threadpool_limits

HERE = Path(__file__).resolve().parent
STAGE = HERE.parents[1]
A = STAGE / "T03-A"
S = STAGE / "T03-B_Revision" / "sensitivity"
DEV = tuple(map(str, range(25, 55)))
LEVELS = {"primary": (.1, .25), "strong": (.5, .8)}
NOISE = ("main", "fixed")
POPS = ("all_by_class", "six_drawn")
GROUPS = tuple(product(POPS, NOISE, LEVELS))
ALPHAS = (.01, .05, .1, 1.)
ROLES = {"upper_chord", "lower_chord", "web"}
FILES = ([Path(__file__).resolve(), A / "split.csv", A / "private/cases.csv"]
         + [A / "registry" / (g + ".npz") for g in DEV]
         + [S / f for f in ("upper.csv", "upper_graph.csv", "shared_event.csv")])
TOL = {"len_m": 1e-11, "base_mm": 1e-7, "sigma_mm": 1e-9, "T_mm": 1e-7,
       "rho": 1e-8, "eq_rel": 1e-8, "relaxed": 1e-8, "weak": 1e-10,
       "power": 1e-8, "shared": 1e-8, "gap": 1e-9, "cost": 1e-7}
LOG = {"passed": [], "failed": [], "tolerances": TOL}


def require(key, ok, info=""):
    if not ok:
        raise ValueError(f"{key} {info}")


def check(key, ok, info=""):
    if ok:
        LOG["passed"].append(key)
    else:
        LOG["failed"].append({"key": key, "details": str(info)})


def hashes(files):
    return {p.relative_to(STAGE).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files}


def rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def table(out, name, records):
    with (out / name).open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def unique(path, key, expected):
    items = rows(path)
    lookup = {key(r): r for r in items}
    require(path.name, len(lookup) == len(items) and set(lookup) == set(expected))
    return lookup


def rebuild(g, spec, cases):
    """Direct sparse truss assembly, using archived target arrays only at the end."""
    with np.load(A / "registry" / (g + ".npz"), allow_pickle=False) as z:
        xyz, edge = z["xyz_m"], z["connectivity"]
        members, roles = z["member_ids"], z["member_role"]
        m = len(members)
        require(g + "/geometry", m == len(set(members)) == int(spec["members"])
                and set(roles) == ROLES and np.all((edge >= 0) & (edge < len(xyz))))
        delta = xyz[edge[:, 1]] - xyz[edge[:, 0]]
        length = np.sqrt(np.einsum("ij,ij->i", delta, delta))
        require(g + "/physical", np.min(length) > 0 and np.min(z["E_Pa"]) > 0
                and np.min(z["area_m2"]) > 0)
        b = delta * np.sqrt(z["E_Pa"] * z["area_m2"] / length**3)[:, None]
        ix = (3 * edge[:, :, None] + np.arange(3)).ravel()
        full = coo_matrix((np.c_[-b, b].ravel(), (ix, np.repeat(np.arange(m), 6))),
                          shape=(xyz.size, m)).tocsc()
        free = np.setdiff1d(np.arange(xyz.size), z["fixed"])
        pick = 3 * z["pick"] + 2
        require(g + "/constraints", np.array_equal(free, np.sort(z["free"]))
                and np.all(np.isin(pick, free)) and len(set(pick)) == len(pick) == int(spec["p"])
                and np.sum(free % 3 == 2) == int(spec["free_z"]))
        sensors = np.searchsorted(free, pick)
        H = full[free]
        K = (H @ H.T).tocsc()
        factor = splu(K, permc_spec="MMD_AT_PLUS_A")
        force = z["force"].reshape(2, -1).T[free]
        u = factor.solve(force)
        shift = H.T @ u
        sigma = np.maximum(.01, 5 * np.sqrt(np.mean(u[free % 3 == 2]**2, axis=0)))
        rho = np.empty(m)
        T = np.empty((m, len(pick), 2))
        for j in range(0, m, 64):
            window = slice(j, j + 64)
            rhs = H[:, window].toarray()
            D = factor.solve(rhs)
            rho[window] = np.einsum("ij,ij->j", rhs, D)
            T[window] = (1e3 * D[sensors].T[:, :, None]) * shift[window, None, :]
        require(g + "/solution", np.all(np.isfinite(T)) and np.min(rho) >= -1e-9
                and np.max(rho) <= 1 + 1e-8 and np.all(np.isfinite(sigma)))
        err = dict(len_m=np.max(abs(length - z["length_m"])),
                   base_mm=np.max(abs(1e3 * u[sensors] - z["base"])),
                   sigma_mm=max(np.max(abs(sigma - z["sigma"])),
                                np.max(abs(sigma - [float(spec["sigma_C06"]), float(spec["sigma_WX"])]))),
                   T_mm=np.max(abs(T - z["T"])), rho=np.max(abs(rho - z["rho"])),
                   eq_rel=np.max(abs(K @ u - force)) / np.max(abs(force)))
        check(g + "/FE", all(v <= TOL[k] for k, v in err.items()), err)
    take = sorted({int(r["i"]) for r in cases})
    labels = Counter((int(r["i"]), r["noise"], float(r["d"])) for r in cases)
    expected = Counter(product(take, NOISE, (.1, .25, .5, .8)))
    require(g + "/draw", len(take) == 6 and labels == expected and min(take) >= 0
            and max(take) < m and Counter(roles[take]) == Counter({r: 2 for r in ROLES}))
    require(g + "/id", all(r["member"] == members[int(r["i"])]
            and r["role"] == roles[int(r["i"])] and r["parent"] == spec["parent"]
            and r["unit"] == "mm" and r["loads"] == spec["loads"] == "C06|W+X"
            and r["effect"] == "none" for r in cases))
    counts = Counter(roles)
    w_all = np.array([1. / (3 * counts[c]) for c in roles])
    require(g + "/mass", abs(w_all.sum() - 1) < 1e-12)
    bank = {}
    for noise, sd in (("main", sigma), ("fixed", [.01, .01])):
        dist = np.sqrt(np.sum((T / sd)**2, axis=(1, 2)) / 2)
        for scope, levels in LEVELS.items():
            d = np.array(levels)
            signal = dist[:, None] * d / (1 - rho[:, None] * d)
            bank["all_by_class", noise, scope] = (signal, w_all)
            bank["six_drawn", noise, scope] = (signal[take], np.full(6, 1 / 6))
    return bank, dict(g=g, scale=spec["scale"], rods=m, sensors=len(pick), singles=len(cases),
                      drawn="|".join(members[take]), sigma_C06=sigma[0], sigma_WX=sigma[1], **err)


def relaxed(D, w, G, alpha):
    """Solve for the null allocation directly by monotone budget inversion."""
    cost = 3 * alpha
    a = np.log(w[:, None])
    safe = np.maximum(D, 1e-14)

    def q(t):
        return (a - t) / safe - D / 2

    def residual(t):
        return ndtr(q(t)).sum() / (2 * G) - cost

    t = brentq(residual, -80., 40., xtol=1e-14)
    x = q(t)
    lam = np.exp(t)
    contribution = np.maximum(0, w[:, None] * ndtr(x + D) - lam * ndtr(x))
    return lam, min(1., cost * lam + contribution.sum() / (2 * G)), abs(residual(t))


def same_event(D, w, lam, G, alpha):
    """Concavity in q gives a global supporting-line error bound.

    Solve log(average likelihood ratio)-log(lambda/w)=0 in x=-Phi^-1(q).
    This function is increasing, convex. Start Newton on its right side.
    Cap x at 10 even if the maximizer lies in an extreme tail. No dependence
    on convergence for the bound since the supporting line covers all q.
    """
    require("same_event/multiplier", lam > np.max(w) and np.min(D) >= 0)
    b = np.log(2 * lam / w)
    x = np.minimum(10., np.min(.5 * D + b[:, None] / np.maximum(D, 1e-30), axis=1))
    for _ in range(12):
        a, c = (D * (x[:, None] - D / 2)).T
        r = np.logaddexp(a, c)
        slope = np.exp(a - r) * D[:, 0] + np.exp(c - r) * D[:, 1]
        x -= np.maximum(0., r - b) / np.maximum(slope, 1e-30)
    q = ndtr(-x)
    a, c = (D * (x[:, None] - D / 2)).T
    deriv = lam * np.expm1(np.logaddexp(a, c) - b)
    f = w * ndtr(D - x[:, None]).mean(1) - lam * q
    low = np.maximum(f, 0)
    high = np.maximum(low, f + np.maximum(-q * deriv, (1 - q) * deriv))
    return 3 * alpha * lam + high.sum() / G, (high - low).sum() / G


def summary_data(D, w, G):
    return ((w[:, None] * (D <= 1)).sum() / (2 * G),
            (w[:, None] * ndtr(D + ndtri(.05))).sum() / (2 * G))


def run(out):
    specs = [r for r in rows(A / "split.csv") if r["role"] == "dev"]
    require("dev", len(specs) == len({r["parent"] for r in specs}) == 30
            and set(r["g"] for r in specs) == set(DEV))
    draws = defaultdict(list)
    for row in rows(A / "private/cases.csv"):
        if row["pool"] == "dev" and row["kind"] == "single":
            draws[row["g"]].append(row)
    require("dev/draws", set(draws) == set(DEV))
    data, fe = {}, []
    for spec in specs:
        g = spec["g"]
        data[g], report = rebuild(g, spec, draws[g])
        fe.append(report)
        print(g, report["rods"], "rods, T residual", report["T_mm"], flush=True)
    require("denominator", sum(r["rods"] for r in fe) == 53488
            and sum(r["singles"] for r in fe) == 1440)
    table(out, "fe.csv", fe)
    for value in (0., 1e-16, .1, 1., 10., 100.):
        D = np.full((10, 2), value)
        w = np.full(10, .1)
        upper, gap = same_event(D, w, .2, 1, .05)
        z = -np.log(2.) / value - .5 * value if value else -np.inf
        target = .03 + ndtr(z + value) - 2 * ndtr(z)
        check("equal/" + str(value), abs(upper - target) < 1e-12 and gap < 1e-12,
              (upper, target, gap))
    def group(r):
        return r["population"], r["noise"], r["scope"]
    graph = unique(S / "upper_graph.csv", lambda r: (r["g"], group(r)), product(DEV, GROUPS))
    whole = unique(S / "upper.csv", lambda r: (group(r), float(r["alpha"])), product(GROUPS, ALPHAS))
    shared = unique(S / "shared_event.csv", group, GROUPS)
    by_graph, combined, together = [], [], []
    for key in GROUPS:
        ids = dict(zip(("population", "noise", "scope"), key))
        name = "/".join(key)
        individual = []
        for g in DEV:
            D, w = data[g][key]
            lam, val, cost = relaxed(D, w, 1, .05)
            weak, power = summary_data(D, w, 1)
            ref = graph[g, key]
            err = abs(val - float(ref["upper"]))
            we = abs(weak - float(ref["weight_D0_le_one"]))
            pe = abs(power - float(ref["known_direction_power"]))
            by_graph.append(dict(g=g, **ids, m=len(w), multiplier=lam, upper=val,
                                 ref=ref["upper"], delta=err, weak_delta=we,
                                 power_delta=pe, budget_error=cost))
            check(f"per_graph/{g}/{name}", len(w) == int(ref["m"]) and err <= TOL["relaxed"]
                  and we <= TOL["weak"] and pe <= TOL["power"] and cost <= TOL["cost"], by_graph[-1])
            individual.append(val)
        D, w = (np.concatenate(v) for v in zip(*(data[g][key] for g in DEV)))
        G = len(DEV)
        weak, power = summary_data(D, w, G)
        for alpha in ALPHAS:
            lam, val, cost = relaxed(D, w, G, alpha)
            ref = whole[key, alpha]
            err = abs(val - float(ref["upper"]))
            we = abs(weak - float(ref["weight_D0_le_one"]))
            pe = abs(power - float(ref["known_direction_power_at_05"]))
            me = abs(np.mean(individual) - float(ref["mean_per_graph_bound_05"]))
            combined.append(dict(**ids, alpha=alpha, states=D.size, multiplier=lam, upper=val,
                                 ref=ref["upper"], delta=err, weak_delta=we, power_delta=pe,
                                 mean_graph_delta=me, budget_error=cost))
            check(f"relaxed/{name}/{alpha}", D.size == int(ref["state_count"]) and G == int(ref["n_graph"])
                  and max(err, me) <= TOL["relaxed"] and we <= TOL["weak"]
                  and pe <= TOL["power"] and cost <= TOL["cost"], combined[-1])
            if alpha != .05:
                continue
            # The reported shared objective uses a specified multiplier, not the minimizer
            # of the shared dual. Evaluate at that exact multiplier, also at our own.
            fixed = float(ref["lambda_star"])
            upper, gap = same_event(D, w, fixed, G, alpha)
            own, gap_own = same_event(D, w, lam, G, alpha)
            target = shared[key]
            near = int((D.min(1) < 1.e-10).sum())
            diff = abs(upper - float(target["same_healthy_event_upper"]))
            together.append(dict(**ids, alpha=alpha, graphs=G, rods=len(w), states=D.size,
                                 weak=weak, near_zero=near, relaxed=val, given_lambda=fixed,
                                 checked=upper, reference=target["same_healthy_event_upper"],
                                 delta=diff, tangent_gap=gap, independent_lambda=lam,
                                 upper_at_independent_lambda=own, own_gap=gap_own))
            check("shared/" + name, near == int(target["near_zero"])
                  and D.size == int(target["n"]) and G == int(target["graphs"])
                  and alpha == float(target["alpha"]) and abs(weak - float(target["weak"])) < TOL["weak"]
                  and abs(val - float(target["relaxed"])) < TOL["relaxed"]
                  and max(gap, gap_own) < TOL["gap"] and diff < TOL["shared"]
                  and max(upper, own) <= val + TOL["relaxed"], together[-1])
    table(out, "by_graph.csv", by_graph)
    table(out, "combined.csv", combined)
    table(out, "shared.csv", together)
    for k, items, cols in (("fe", fe, tuple(TOL)[:6]), ("by_graph", by_graph, ("delta", "budget_error")),
                           ("combined", combined, ("delta", "budget_error")),
                           ("shared", together, ("delta", "tangent_gap"))):
        LOG[k] = {c: float(max(item[c] for item in items)) for c in cols}


if __name__ == "__main__":
    start = time.monotonic()
    label = sys.argv[1] if len(sys.argv) > 1 else datetime.datetime.now().strftime("check_%Y%m%d_%H%M%S")
    require("target", len(sys.argv) <= 2 and label.replace("_", "").isalnum())
    out = HERE / label
    out.mkdir(exist_ok=False)
    LOG.update(started=datetime.datetime.now().astimezone().isoformat(), python=sys.version,
               executable=sys.executable, command=sys.argv, isolated=sys.flags.isolated,
               numpy=np.__version__, scipy=scipy.__version__)
    try:
        LOG["inputs"] = hashes(FILES)
        with threadpool_limits(limits=1):
            LOG["threads"] = threadpool_info()
            require("threads", all(x["num_threads"] == 1 for x in LOG["threads"]))
            run(out)
    except Exception:
        LOG["failed"].append({"key": "exception", "details": traceback.format_exc()})
    finally:
        try:
            check("inputs_unchanged", hashes(FILES) == LOG["inputs"])
        except Exception:
            LOG["failed"].append({"key": "inputs", "details": traceback.format_exc()})
        LOG["seconds"] = time.monotonic() - start
        LOG["outputs"] = hashes(sorted(out.glob("*.csv")))
        LOG["pass_count"], LOG["fail_count"] = len(LOG["passed"]), len(LOG["failed"])
        (out / "run.json").write_text(json.dumps(LOG, indent=2, ensure_ascii=False), encoding="utf-8")
        print(out, LOG["pass_count"], "passed", LOG["fail_count"], "failed", LOG["failed"][:3])
    sys.exit(1 if LOG["failed"] else 0)

