"""K3-02 L130. Check only the three fixed z_lo vectors. No historical code runs."""
import argparse
import csv
import hashlib
import io
import math
import os
from pathlib import Path

for env in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[env] = "1"

import numpy as np
from scipy.special import ndtr
import threadpoolctl

HERE = Path(__file__).resolve().parent
W = HERE.parent
V = W / "v1_1"
KEYS = {"z_55": "fixed_v1", "xyz_35": "grid_v2", "xyz_all": "grid_v2"}
SCALE = 10**8


def require(ok, why):
    if not ok:
        raise ValueError(why)


def pin(folder, digest, names):
    data = (folder / "delivery.sha256").read_bytes()
    require(hashlib.sha256(data).hexdigest() == digest, "version " + folder.name)
    hashes = dict(row.split("  ", 1)[::-1] for row in data.decode().splitlines())
    for name in names:
        require(hashlib.sha256((folder / name).read_bytes()).hexdigest() == hashes[name], name)


def pools():
    entries = threadpoolctl.threadpool_info()
    require(entries and all(p["num_threads"] == 1 for p in entries), "single thread")
    return sorted((p["filepath"], p["internal_api"]) for p in entries)


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def table_tail():
    # Reconstruct bound.py L127–154 numerics. Keep operation order, grid, clipping
    # and trapezoid accumulation, without importing any generation program.
    grid = 2**15
    t = np.arange(10 * grid + 1, dtype=np.float64) / grid
    x = (-.5 * t * t) / 1024.
    e = 1. + x / 16.
    for n in range(15, 0, -1):
        e = 1. + (e * x) / n
    for _ in range(10):
        e *= e
    f = e * .39894228040143267794
    cdf = np.empty_like(t)
    cdf[0] = .5
    cdf[1:] = .5 + np.cumsum(f[1:] + f[:-1]) / (2 * grid)

    def tail(z):
        u = np.minimum(z, 10.) * grid
        i = np.minimum(u.astype(np.int32), 10 * grid - 1)
        return 1. - (cdf[i] + (u - i) * (cdf[i + 1] - cdf[i]))

    return tail


def check():
    pin(W, "01a4798e2f1bb7a8b9a0eb690c22371787c051220133414716eb4522e2a64835",
        ["upper.csv", "bound.py"] + [f"bounds/{k}_256.npz" for k in KEYS])
    pin(V, "c4f5783158719cc237acebef2ab6f3b06d2f65c9fcb6a5c346fcf2bdd1be3568",
        ["tail.csv", "tail_check.py"])
    original, old = table(W / "upper.csv"), table(V / "tail.csv")
    require(len(original) == 18 and [r["layout"] for r in old] == list(KEYS), "coverage")
    lookup = table_tail()
    for line, row in enumerate(old, 2):
        name = row["layout"]
        source = original[int(row["upper_line"]) - 2]
        require(name == source["layout"] and source["price_rule"] == row["price_rule"] == KEYS[name]
                and source["grid"] == row["grid"] == "256", "layout/price key")
        eps, pad, budget = (float(source[k]) for k in ("cdf_abs_pad", "sum_pad", "sum_q_budget"))
        require((eps, pad, budget) == (2e-9, 1e-8, 1.5), "margins")
        key = KEYS[name] + "_z_lo"
        with np.load(W / f"bounds/{name}_256.npz", allow_pickle=False) as f:
            z = f[key]
        require(z.shape == (18128,) and z.dtype == np.float64 and np.isfinite(z).all()
                and (z > 0).all() and len(z) == int(row["n_rod"]) == int(source["n_rod"]), "z_lo")
        direct, tab = ndtr(-z), lookup(z)
        require(np.max(abs(direct - tab)) < eps, "per-term CDF margin")
        out = dict(layout=name, grid=256, upper_line=row["upper_line"], tail_line=line,
                   vector=key, n=len(z), cdf_abs_pad=eps, sum_pad=pad, budget=budget)
        ceilings = []
        for method, values in (("ndtr", direct), ("table", tab)):
            total = math.fsum(values)
            adjusted = math.fsum(values + eps) + pad
            ticks = math.ceil(adjusted * SCALE)
            ceilings.append(ticks)
            # Report 13 decimals for inspection; round directly from the unformatted sum.
            out[method + "_sum"] = f"{total:.13f}"
            out[method + "_padded"] = f"{adjusted:.13f}"
            out[method + "_ceil"] = f"{ticks / SCALE:.8f}"
            if name != "xyz_all":
                require(math.fsum(values - eps) - pad > budget, "sparse lower check")
        out["table_minus_ndtr_ticks"] = ceilings[1] - ceilings[0]
        out["feasible"] = int(ceilings[1] <= budget * SCALE)
        require(out["table_minus_ndtr_ticks"] == int(name == "z_55"), "rounding discrepancy")
        require(f"{math.fsum(direct):.9f}" == row["q_ndtr"]
                and out["table_ceil"] == row["q_guard_upper"]
                and out["feasible"] == int(row["feasible"]) == int(name == "xyz_all")
                and out["feasible"] == int(ceilings[0] <= budget * SCALE), "1.1 budget")
        yield out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    # Trigger deferred numerical-library loading before taking the first snapshot.
    pools()  # First MKL query can load its OpenMP runtime.
    warm = np.eye(3) @ np.ones(3)
    require(np.max(abs(ndtr(-warm) - table_tail()(warm))) < 2e-9, "warmup")
    start = pools()
    rows = list(check())
    require(start == pools(), "changed numerical pool")
    fp = io.StringIO(newline="")
    writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    raw = fp.getvalue().encode("utf-8-sig")
    dest = HERE / "rounding.csv"
    if args.build:
        with dest.open("xb") as f:
            f.write(raw)
    require(dest.read_bytes() == raw, "rounding.csv differs")
    print("PASS rounding, start/end single-thread", [t[1] for t in start],
          [(r["layout"], r["ndtr_ceil"], r["table_ceil"]) for r in rows])
