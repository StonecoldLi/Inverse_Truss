"""Frozen B11-S candidate displacements. Section replacement under fixed forces.

Run from T02-B with python -I -B proxy11.py C2 or F1.
No historical dataset loaders, reference responses, or optimizer are imported.
"""
import ast
import csv
import datetime
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import sys
import time
import traceback
from types import SimpleNamespace

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"
BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[2]
S = ROOT / "Phase_2/stage_3"
OUT = BASE / "proxy11"
REGISTER = BASE / "pin.json"
OPS = S.parent / "stage_2/03/ops.py"
MODEL = S / "03/model03.py"
WEIGHTS = S / "03/runs/B11_11.npz"
INDEX = S / "07/models.csv"
PINS = {
    OPS: "e29efbf885ed2f3f05d42b5057af22f7747ecefa0576a3288ec0371dd29b31a7",
    MODEL: "e34333d07bd9efcb38145401f56c052c561e82bfb39042c721ffc4e93f0a3e77",
    WEIGHTS: "f2177bfb05e8345a5d53e680b7121648c834d6d2bcdf9292f79f96d0326394a9",
    INDEX: "a4e7e91cc79712d716dfd0f0697deb0b41e95b5f7879f273f218581ff28a5a87",
}


def check(ok, why):
    if not ok:
        raise ValueError(str(why))


def now():
    return datetime.datetime.now().astimezone().isoformat(timespec="milliseconds")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def definitions(src, data, names, **deps):
    # Retain exact historical function bodies and skip the top-level data readers.
    tree = ast.parse(data, filename=str(src))
    names = names.split()
    tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in names]
    check(sorted(f.name for f in tree.body) == sorted(names), "function allowlist")
    exec(compile(tree, str(src), "exec"), deps)
    return SimpleNamespace(**{n: deps[n] for n in names})


def build(group, registry, log):
    import numpy as np
    import scipy
    import scipy.sparse as sp
    import psutil
    import threadpoolctl

    def pools():
        np.eye(3) @ np.eye(3)
        p = threadpoolctl.threadpool_info()
        check(p and all(t["num_threads"] == 1 for t in p), "single-thread CPU")
        return p

    start = time.perf_counter()
    log.update(before=pools(), numpy=np.__version__, scipy=scipy.__version__,
               psutil=psutil.__version__, threadpoolctl=threadpoolctl.__version__)
    sources = {p: p.read_bytes() for p in [*PINS, REGISTER, registry, Path(__file__).resolve()]}
    log["inputs"] = {p.relative_to(ROOT).as_posix(): digest(v) for p, v in sources.items()}
    for path, pin in PINS.items():
        check(digest(sources[path]) == pin, path)
    check(digest(sources[registry]) == json.loads(sources[REGISTER])[group], "nominal pin")
    rows = csv.DictReader(io.StringIO(sources[INDEX].decode("utf-8-sig")))
    record, = [r for r in rows if r["arm"] == "B11" and r["seed"] == "11" and r["mode"] == "fixed"]
    check(record["step"] == "20000" and record["distribution"] == "S"
          and S / record["source"] == WEIGHTS and record["sha"] == PINS[WEIGHTS], "model")
    log["model"] = record["id"]
    with np.load(io.BytesIO(sources[WEIGHTS]), allow_pickle=False) as z:
        check(z["step"].item() == 20000, "step")
        W = [z[f"w{i}"][199].copy() for i in range(9)]
    check(all(w.dtype == np.float64 and np.isfinite(w).all() for w in W), "weights")
    ops = definitions(OPS, sources[OPS], "need state geom block graph code encode",
                      np=np, norm=np.linalg.norm)
    model = definitions(MODEL, sources[MODEL], "graph gate features prediction",
                        np=np, sp=sp, o=ops, K=16, H=4)
    fields = "xyz_m connectivity member_role free fixed area_m2 E_Pa length_m node_ids member_ids".split()
    with np.load(io.BytesIO(sources[registry]), allow_pickle=False) as z:
        x = {k: z[k] for k in fields}
        F = np.ascontiguousarray(z["force"][:2].reshape(2, -1), dtype=np.float64)
    n, m = len(x["xyz_m"]), len(x["area_m2"])
    check(m == {"C2": 336, "F1": 432}[group] and F.shape == (2, n*3), "registry")
    check(len(set(x["node_ids"])) == n and len(set(x["member_ids"])) == m, "IDs")
    check(np.isfinite(F).all() and np.all(x["area_m2"] > 0), "inputs")
    pick = np.flatnonzero(x["free"] % 3 == 2)
    nodes = x["free"][pick] // 3
    check(len(nodes) == {"C2": 72, "F1": 120}[group], "free Z")
    F.flags.writeable = False
    times = []

    def predict(i, d, explicit=False, material=False):
        t0 = time.perf_counter()
        field = "E_Pa" if material else "area_m2"
        changed = x[field].copy()
        changed[i] *= 1. - d
        # graph() sets H__A = area_m2 and H__E = E_Pa in the replaced graph.
        a = dict(x, **{field: changed})
        G = model.graph(a)
        u = model.prediction(a, G, F, W, explicit=explicit)[0]
        yz = np.zeros((n, 2))
        yz[nodes] = u[:, pick].T * 1e3
        check(np.isfinite(yz).all(), ("non-finite", i, d))
        times.append((time.perf_counter() - t0) * 1e3)
        return yz

    log["load_setup_sec"] = time.perf_counter() - start
    reference = predict(0, 0.)
    log["healthy_ms"] = times[-1]
    grid = np.arange(9, dtype=np.float64) / 10
    delta = np.zeros((len(grid), m, n, 2))
    grad = np.zeros_like(delta[0])
    # Numerical equivalence checks of the frozen model, no labels or FE inputs.
    checks = []
    for i, rate in ((0, 0.), (0, .8), (m//2, .8), (m-1, .8)):
        u = predict(i, rate)
        factored = float(np.max(np.abs(predict(i, rate, explicit=True) - u)))
        ea = float(np.max(np.abs(predict(i, rate, material=True) - u)))
        checks.append(dict(index=i, d=rate, explicit_mm=factored, equal_EA_mm=ea))
        check(max(factored, ea) < 1e-9, checks[-1])
    log.update(controls=checks, control_calls=12, controls_ms=sum(times[1:]))
    t0 = time.perf_counter()
    times.clear()
    fd = []
    for i in range(m):
        for j, rate in enumerate(grid[1:], 1):
            delta[j, i] = predict(i, rate) - reference

        def central(h):
            return (predict(i, .05+h) - predict(i, .05-h)) / (2*h)

        g0 = central(1e-4)
        grad[i] = central(5e-5)
        diff = np.linalg.norm(grad[i] - g0, axis=0)
        norm = np.linalg.norm(grad[i], axis=0)
        fd.append(np.stack([diff, norm], axis=-1))
        check(np.all(diff <= 1e-8 + 1e-5 * norm), ("step mismatch", i, diff, norm))
        if i % 100 == 0:
            print(group, i+1, "/", m, round(time.perf_counter()-t0, 3), flush=True)
    fd = np.asarray(fd)
    log.update(candidate_sec=time.perf_counter()-t0, candidate_calls=len(times),
               loads_per_call=2, grid_calls=m*8, derivative_calls=m*4,
               p50_p95_per_call_ms=np.percentile(times, [50, 95]).tolist(),
               FD_pass=int(fd.shape[0]*fd.shape[1]), FD_max_l2_mm_per_d=fd[:, :, 0].max(0).tolist(),
               FD_max_limit_ratio=float((fd[:, :, 0]/(1e-8+1e-5*fd[:, :, 1])).max()),
               FD_step=5e-5, FD_check_step=1e-4, FD_at=.05)
    check(len(times) == 12*m and not np.any(delta[0]), "grid")
    log["after"] = pools()
    store_start = time.perf_counter()
    b = io.BytesIO()
    np.savez_compressed(b, d=grid, delta=delta, grad=grad, node_ids=x["node_ids"],
                        member_ids=x["member_ids"])
    raw = b.getvalue()
    output = OUT/f"{group}.npz"
    if output.exists():
        check(output.read_bytes() == raw, "existing proxy disagrees")
    else:
        with output.open("xb") as f:
            f.write(raw)
    check(output.read_bytes() == raw, "roundtrip")
    fdfile = OUT / f"{group}_fd.csv"
    tab = io.StringIO(newline="")
    writer = csv.writer(tab)
    writer.writerow(["member", "load", "diff_l2_mm_per_d", "grad_l2_mm_per_d", "limit_mm_per_d"])
    for i, member in enumerate(x["member_ids"]):
        for j, load in enumerate(("C06", "W+X")):
            err, denom = fd[i, j]
            writer.writerow([member, load, err, denom, 1e-8+1e-5*denom])
    fdbytes = tab.getvalue().encode("utf-8-sig")
    if not fdfile.exists():
        with fdfile.open("xb") as f:
            f.write(fdbytes)
    check(fdfile.read_bytes() == fdbytes, "FD archive")
    check(all(p.read_bytes() == v for p, v in sources.items()), "input changed")
    log.update(archive_sec=time.perf_counter()-store_start, output_sha256=digest(raw),
               FD_sha256=digest(fdbytes), size=len(raw),
               peak_bytes=psutil.Process().memory_info().peak_wset)


def main():
    start = time.perf_counter()
    check(Path.cwd() == BASE and sys.flags.isolated and sys.dont_write_bytecode, "use -I -B in T02-B")
    check(len(sys.argv) == 2 and sys.argv[1] in ("C2", "F1"), "choose C2 or F1")
    group = sys.argv[1]
    registry = BASE / "registry" / f"{group}.npz"
    OUT.mkdir(exist_ok=True)
    stem = group + "_" + datetime.datetime.now().strftime("%H%M%S_%f")
    result, access = OUT/(stem+".json"), OUT/(stem+".csv")
    files = {*PINS, REGISTER, registry, Path(__file__).resolve()}
    generated = {OUT/f"{group}.npz", OUT/f"{group}_fd.csv", result, access}
    events = []

    def guard(event, args):
        if event not in ("open", "os.listdir", "os.scandir") or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        p = Path(os.path.abspath(os.fsdecode(args[0])))
        if p.is_relative_to(ROOT):
            w = event == "open" and bool(args[2] & (os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC))
            ok = event == "open" and (p in generated or p in files and not w)
            events.append((now(), p.relative_to(ROOT).as_posix(), int(w), event, int(ok)))
            if not ok:
                raise PermissionError(p)

    sys.addaudithook(guard)
    log = dict(group=group, started=now(), cmd=[sys.executable, "-I", "-B", *sys.argv],
               processor=platform.processor(), python=sys.version, ok=False)
    try:
        build(group, registry, log)
        log.update(ok=True)
    except BaseException:
        log.update(error=traceback.format_exc())
        raise
    finally:
        log.update(finished=now(), wall_sec=time.perf_counter()-start)
        with result.open("x", encoding="utf-8") as f:
            json.dump(log, f, ensure_ascii=False, allow_nan=False, indent=2)
        with access.open("x", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["time", "path", "write", "event", "allowed"])
            w.writerows(events)
        print("B11-S", group, log["ok"], log["wall_sec"], flush=True)


if __name__ == "__main__":
    main()
