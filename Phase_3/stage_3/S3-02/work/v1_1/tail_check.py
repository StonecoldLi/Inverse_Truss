"""S3-02 R4. Check the three frozen 256-bin summaries. No simulation."""
import argparse
import csv
import hashlib
import importlib.util
import io
import math
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
for name in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
             "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp, ndtr

HERE = Path(__file__).resolve().parent
W = HERE.parent
BASELINE = "01a4798e2f1bb7a8b9a0eb690c22371787c051220133414716eb4522e2a64835"
LAYOUTS = {"z_55": "fixed_v1", "xyz_35": "grid_v2", "xyz_all": "grid_v2"}
M = 256


def require(ok, why):
    if not ok:
        raise ValueError(why)


def inputs():
    manifest = (W / "delivery.sha256").read_bytes()
    require(hashlib.sha256(manifest).hexdigest() == BASELINE, "1.0 manifest")
    hashes = dict(line.split("  ", 1)[::-1] for line in manifest.decode().splitlines())
    paths = ["bound.py", "upper.csv", "bounds/necessary.csv"]
    paths += [f"bounds/{layout}_256.npz" for layout in LAYOUTS]
    for key in paths:
        require(hashlib.sha256((W / key).read_bytes()).hexdigest() == hashes[key], key)
    # Reuse only the numerical CDF and original margins, never call main/assemble.
    spec = importlib.util.spec_from_file_location("bound_v10", W / "bound.py")
    b = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(b)
    b.TABLE, _ = b.cdf_table()
    return b


def rows(name):
    with (W / name).open(encoding="utf-8-sig", newline="") as f:
        return list(enumerate(csv.DictReader(f), 2))


def classify(s, rho, w, price, tail, pad):
    """Check membership at 25 for each rod and bound the power at its root."""
    d = .10 + .15 * np.arange(1, M + 1) / M
    log_target = np.log(M * price / w)
    # Cross-check against stored flags for nominal, deflated and inflated D.
    for j in range(0, len(s), 1024):
        ix = slice(j, j + 1024)
        D = s[ix, None] * d / (1. - rho[ix, None] * d)
        for scale in (1., 1. - pad, 1. + pad):
            x = D * scale
            sign = logsumexp(x * (25. - x / 2), axis=1) - log_target[ix]
            require(np.all(np.abs(sign) > 1.e-7) and np.array_equal(sign < 0, tail[ix]),
                    "uncertain z > 25")
    first = s * d[0] / (1. - rho * d[0])
    low = first * (1. - pad)
    high = s * .25 / (1. - rho * .25) * (1. + pad)
    # First exponential <= sum of all exponentials, so z* <= D1/2 + log_target/D1.
    # Hence D1-z* >= gap, and the power is at least Phi(gap).
    gap = low / 2. - log_target / low
    strong = tail & (gap > 0.)
    weak = tail & (high < 25.)
    require(np.array_equal(strong | weak, tail) and not np.any(strong & weak),
            "power at 0.5 not separated")
    require(gap[strong].min() > 24.56 and high[weak].max() < .288, "branch margins")
    i = np.flatnonzero(strong)[np.argmin(first[strong])]
    D = s[i] * d / (1. - rho[i] * d)
    z = brentq(lambda y: logsumexp(D * (y - .5 * D)) - log_target[i], 25., 51.)
    require(first[i] < 50. and z > 25., "example")
    return strong, weak, gap, first, i, z


def budget_and_left(b, z, s, rho, w, full):
    """One fixed vector per layout. Only xyz_all is budget feasible."""
    q = b.cdf(-z)
    require(np.max(abs(q - ndtr(-z))) < b.CDF_EPS, "q cdf")
    q_high = math.ceil((math.fsum(q + b.CDF_EPS) + b.ARITH) * 1.e8) / 1.e8
    values = dict(q_ndtr=f"{math.fsum(ndtr(-z)):.9f}", q_guard_upper=f"{q_high:.8f}",
                  feasible=int(q_high <= b.BUDGET), relaxed_left_lower="")
    if not full:
        require(math.fsum(q - b.CDF_EPS) - b.ARITH > b.BUDGET, "sparse q")
        return values
    require(q_high <= b.BUDGET, "full XYZ q")
    power = np.zeros_like(z)
    for j in range(M):
        d = .1 + .15 * j / M
        dist = s * d / (1. - rho * d) * (1. - b.RHO_UP)
        p = b.cdf(dist - z)
        require(np.max(abs(p - ndtr(dist - z))) < b.CDF_EPS, "power cdf")
        power += np.maximum(p - b.CDF_EPS, 0.)
    value = math.fsum(w * (power / M)) - b.ARITH
    values["relaxed_left_lower"] = f"{math.floor(value * 1.e8) / 1.e8:.8f}"
    return values


def check(layout, rule, allrows, upper, b):
    data = [(n, r) for n, r in allrows if r["layout"] == layout]
    selected = [(n, r) for n, r in upper if r["layout"] == layout and r["grid"] == "256"]
    line, u = min(selected, key=lambda t: float(t[1]["upper_outward"]))
    require(len(selected) == 2 and u["price_rule"] == rule, "price")
    require([float(u[k]) for k in ("d_input_rel_pad", "cdf_abs_pad", "sum_pad",
                                    "sum_q_budget")] == [b.RHO_UP, b.CDF_EPS, b.ARITH,
                                                         b.BUDGET], "margins")
    with np.load(W / "bounds" / f"{layout}_256.npz", allow_pickle=False) as a:
        tail, z = a[rule + "_gt25"], a[rule + "_z_lo"]
        den = a["weight_den"]
        keys = list(zip(a["g"], a["rod"]))
    require(len(data) == len(set(keys)) == 18128 and
            keys == [(int(r["g"]), int(r["rod"])) for n, r in data], "member keys")
    require(tail.sum() == int(u["tail_gt25"]) and np.isfinite(z).all()
            and np.array_equal(z == 25., tail), "tail")
    s, rho, w, d10 = [np.array([float(r[k]) for n, r in data]) for k in ("s", "rho", "w", "D10")]
    require(np.array_equal(w, 1. / den) and abs(math.fsum(w) - 1.) < 1.e-14, "prior")
    require(np.all((rho >= 0) & (rho <= 1.000001)) and np.all(s > 0)
            and np.allclose(d10, s * .10 / (1. - .10 * rho), rtol=1.e-14, atol=0.), "D10")
    strong, weak, gap, first, i, root = classify(s, rho, w, float(u["price"]), tail, b.RHO_UP)
    for v in (first, d10):
        require(np.all(abs(v[tail] - 50) > 1.e-6), "uncertain distance classification")
    result = dict(layout=layout, grid=M, price_rule=rule, upper_line=line, n_rod=len(data),
                  gt25=int(tail.sum()), weak=int(weak.sum()), strong=int(strong.sum()),
                  strong_share=f"{strong.sum() / tail.sum():.8f}",
                  strong_weight=f"{math.fsum(w[strong]):.8f}",
                  min_strong_gap=f"{gap[strong].min():.6f}",
                  max_weak_D25=f"{np.max(.25*s[weak]/(1.-.25*rho[weak])):.6f}",
                  gt25_Dfirst_gt50=int((tail & (first > 50)).sum()),
                  gt25_D10_gt50=int((tail & (d10 > 50)).sum()),
                  example_necessary_line=data[i][0], example_g=keys[i][0], example_rod=keys[i][1],
                  example_D10=f"{d10[i]:.6f}", example_Dfirst=f"{first[i]:.6f}",
                  example_z=f"{root:.6f}", relaxed_upper=u["upper_outward"])
    result.update(budget_and_left(b, z, s, rho, w, layout == "xyz_all"))
    if layout == "xyz_all":
        require(.80 < float(result["relaxed_left_lower"]) <= float(u["upper_outward"]),
                "relaxation check")
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", action="store_true", help="create tail.csv exactly once")
    args = p.parse_args()
    b = inputs()
    b.pools()
    data, upper = rows("bounds/necessary.csv"), rows("upper.csv")
    require(len(data) == 54384 and len(upper) == 18, "coverage")
    out = [check(name, rule, data, upper, b) for name, rule in LAYOUTS.items()]
    b.pools()
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=out[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(out)
    raw = buf.getvalue().encode("utf-8-sig")
    dest = HERE / "tail.csv"
    if args.build:
        with dest.open("xb") as f:
            f.write(raw)
    require(dest.read_bytes() == raw, "tail.csv mismatch")
    print("PASS R4 54384 rods; full XYZ q upper", out[-1]["q_guard_upper"],
          "relaxation left lower", out[-1]["relaxed_left_lower"])


if __name__ == "__main__":
    main()
