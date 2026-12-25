"""Independent numerical cross-check. No historical code is executed. Invoke with -I -B."""
import os, sys, time, csv, io, json, hashlib, traceback, collections, itertools, math, datetime
from pathlib import Path

assert __debug__ and sys.flags.isolated and sys.dont_write_bytecode and len(sys.argv) == 1
for key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[key] = "1"
R = Path(__file__).resolve().parent
P = R.parents[1]
A = P / "revision"
KR = P.parent / "T05a_Review_KR"
workspace = P.parents[2]
assert R == P / "local_check/parallel" and P.name == "T05a"
clock = time.perf_counter
t0 = clock()
log = R / "logs" / datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
assert log.resolve() == log
log.mkdir(exist_ok=False, parents=True)
permit = set()
events = []


def guard(event, args):
    if event != "open" or not isinstance(args[0], (bytes, str, os.PathLike)):
        return
    p = Path(os.path.abspath(os.fsdecode(args[0])))
    if not p.is_relative_to(workspace):
        return
    w = bool(args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
    local = p.is_relative_to(R)
    ok = local or (not w and p in permit)
    events.append(dict(path=p.relative_to(workspace).as_posix(), mode="w" if w else "r", allowed=int(ok)))
    if not ok:
        raise PermissionError(p)


sys.addaudithook(guard)
import numpy as np, scipy, threadpoolctl, psutil
from scipy.integrate import quad


def pools():
    np.eye(2) @ np.eye(2)
    libs = threadpoolctl.threadpool_info()
    assert libs and all(v["num_threads"] == 1 for v in libs)
    return libs


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dumpcsv(data, keys=None):
    stream = io.StringIO(newline="")
    w = csv.DictWriter(stream, fieldnames=keys or list(data[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(data)
    return stream.getvalue().encode()


def dumpjson(data):
    return (json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


files = []


def save(name, b):
    p = R / name
    assert p.parent == R and p.resolve() == p
    if p.exists():
        assert p.read_bytes() == b, ("output differs", name)
    else:
        with p.open("xb") as z:
            z.write(b)
    files.append(p)


def csvpath(f):
    return list(csv.DictReader(f.open(encoding="utf-8-sig", newline="")))


def read(f):
    return csvpath(P / (f + ".csv"))


def rd(f):
    return read("revision/" + f)


inputs = []
stats = {}


def log_file(p, role, expected=None, n=None):
    assert p.resolve() == p and p.is_relative_to(P.parent) and not p.is_relative_to(P / "local_check")
    permit.add(p)
    digest = sha(p)
    if expected:
        assert expected == digest, (p, digest)
    if n is not None:
        assert n == p.stat().st_size
    inputs.append(
        dict(
            path_from_stage1=p.relative_to(P.parent).as_posix(),
            kind=role,
            bytes=p.stat().st_size,
            sha256=digest,
        )
    )


def verify_index():
    for base, expect, n in [
        (P, "20140c5174d394bf1f7b345062522ad479420a953db9edd716b63dd52b2b5e94", 448),
        (A, "265e8cb7b44fd9a69a6e1b995cf1c222de6d432963e2de092681eb108f244c7b", 312),
    ]:
        manifest = base / "manifest.csv"
        log_file(manifest, "manifest", expect)
        rows = csvpath(manifest)
        assert len(rows) == len({v["path"] for v in rows}) == n
        for v in rows:
            p = base / v["path"]
            assert p.is_relative_to(base)
            log_file(p, "listed", v["sha256"], int(v["bytes"]))
    for name, digest in [
        ("checks.txt", "78b16626706027252f111748515f5aabc84d35ceda13e06e318b0d8bf0aa6d8e"),
        ("evidence.md", "71bacc283060b46cfa17d713b48e3775933405738bc047ed5e35d9e345b47539"),
    ]:
        log_file(KR / name, "scope", digest)
    rows = """analyse_20261223_160448_560915 analyse_20261223_160457_852956 audit_20261223_160305_125637
    audit_20261223_160317_864478 check_20261223_161139_432229 check_20261223_171638_890041 check_20261223_174257_622294
    commercial_20261223_160001_146011 explain_20261223_160721_805717 explain_20261223_160735_951204
    explain_20261223_160748_778626 explain_20261223_160850_578656 seal_20261223_161138_589872 solve_20261223_160324_901227
    verify_20261223_160901_873063 verify_20261223_171613_627469 verify_20261223_174230_465617""".split()
    sessions = []
    counts = collections.Counter()
    for tag in rows:
        p = A / "logs" / tag
        log_file(p / "session.json", "revision_log")
        s = json.loads((p / "session.json").read_bytes())
        log_file(p / "access.csv", "revision_log", s["access_sha"])
        old = csvpath(p / "access.csv")
        for v in old:
            counts[v["mode"]] += 1
            assert v["allowed"] == "1" and (
                v["mode"] == "r" or v["path"].startswith("Phase_3/stage_1/T05a/revision/")
            )
        for k in ["threads_start", "threads_end"]:
            assert all(r["num_threads"] == 1 for r in s[k])
        sessions.append(
            dict(
                tag=tag,
                ok=int(s["ok"]),
                access=len(old),
                seconds=s["seconds"],
                peak_bytes=s["peak"],
                reason=s.get("error", "").strip().split("\n")[-1],
            )
        )
    save("history.csv", dumpcsv(sessions))
    assert len(sessions) == 17 and sum(v["ok"] for v in sessions) == 13 and counts == dict(r=28508, w=90)
    stats["history"] = dict(
        first_files=448, revision_files=312, revision_sessions=17, success=13, events=counts
    )


def reconstruct():
    a = read("source/members")
    xyz = read("source/endpoints")
    place = {v["node"]: i for i, v in enumerate(xyz)}
    fixed = np.array([[ch in v["fixed"] for ch in "XYZ"] for v in xyz]).ravel()
    coords = np.array([[float(v[ch]) for ch in "xyz"] for v in xyz])
    B = np.zeros((len(a), len(xyz) * 3))
    K = np.zeros(len(a))
    for j, v in enumerate(a):
        ix, iy = place[v["node1"]], place[v["node2"]]
        d = coords[iy] - coords[ix]
        L = np.linalg.norm(d)
        D, t, E = [float(v[i]) for i in ("D", "t", "E")]
        A = np.pi * t * (D - t)
        I = np.pi * (D**4 - (D - 2 * t) ** 4) / 64
        K[j] = E * A / L
        assert all(
            abs(item / float(v[k]) - 1) < 1e-12
            for k, item in [("A", A), ("I", I), ("L", L), ("Pcr", np.pi**2 * E * I / L**2)]
        )
        B[j, ix * 3 : ix * 3 + 3] = -d / L
        B[j, iy * 3 : iy * 3 + 3] = d / L
    B = B[:, ~fixed]
    C = (B.T * K) @ B
    N = np.array([[float(v["N_" + h]) for h in ("C06", "C11", "WX", "WmX")] for v in a])
    implied = B.T @ N
    resid = np.max(abs(N - K[:, None] * (B @ np.linalg.solve(C, implied))))
    print("shape,cond,residual", C.shape, np.linalg.cond(C), resid)
    for i, j in [(0, 1), (2, 3), (0, 2)]:
        print("rev", i, j, np.sum((np.min(abs(N[:, [i, j]]), axis=1) >= 1000) & (N[:, i] * N[:, j] < 0)))
    V = np.linalg.solve(C, B.T)
    geom = {v["member"]: v for v in read("source/specimens")}
    out = []
    for name in geom:
        j = next(k for k, u in enumerate(a) if u["member"] == name)
        h = K[j] * B[j] @ V[:, j]
        print(
            name,
            "h",
            h,
            "force transfer (M10%,M25%)",
            (0.9 / (1 - 0.1 * h)),
            (0.75 / (1 - 0.25 * h)),
            "disp multipliers",
            (1 / (1 - 0.1 * h), 1 / (1 - 0.25 * h)),
        )
        for d in [0.1, 0.25]:
            E = K.copy()
            E[j] *= 1 - d
            r = E[j] * (B[j] @ np.linalg.solve((B.T * E) @ B, implied))
            assert np.max(abs(r - N[j] * (1 - d) / (1 - d * h))) < 1e-8

            out.append(
                dict(
                    member=name,
                    d=d,
                    h=h,
                    N_ratio=(1 - d) / (1 - h * d),
                    extension_ratio=1 / (1 - h * d),
                    K_rest_N_m=(1 / h - 1) * K[j],
                    max_force_reassembly_gap_N=float(np.max(abs(r - N[j] * (1 - d) / (1 - d * h)))),
                    N_C06=r[0],
                    N_C11=r[1],
                    N_WX=r[2],
                    N_WmX=r[3],
                )
            )
    save("straight_transfer.csv", dumpcsv(out))
    assert C.shape == (260, 260) and resid < 1.0e-8
    rev = [
        int(np.sum((np.min(abs(N[:, [i, j]]), axis=1) >= 1000) & (N[:, i] * N[:, j] < 0)))
        for i, j in [(0, 1), (2, 3), (0, 2)]
    ]
    assert rev == [4, 64, 252]
    for row in read("actual"):
        assert float(row["N"]) == float(geom[row["member"]]["N_" + row["load"]])
    stats["reconstruction"] = dict(
        members=len(a),
        cases=len(a) * 4,
        dofs=len(C),
        K_cond=float(np.linalg.cond(C)),
        compat_N=float(resid),
        reversals=rev,
    )


def gages():
    m = {v["member"]: v for v in read("source/specimens")}
    g = read("gauges")
    errors = []
    for r in g:
        a = m[r["member"]]
        x, y = [np.array([float(a[z + t]) for z in "xyz"]) for t in ["1", "2"]]
        axis = (y - x) / np.linalg.norm(y - x)
        u = np.eye(3)[2] - axis * axis[-1]
        u /= np.linalg.norm(u)
        directions = {"u": u, "v": np.cross(axis, u)}
        plane = directions[r["plane"]]
        diameter = directions[r["diameter"]]
        sign = float(r["side"])
        L, D, ratio = map(float, [a["L"], a["D"], r["ratio"]])
        lo, hi = L / 2 - 0.05, L / 2 + 0.05
        slope = lambda s: np.pi * ratio * np.cos(np.pi * s / L)
        S = quad(lambda s: math.hypot(1.0, slope(s)), lo, hi, epsabs=1e-14)[0]
        rot = lambda s: math.atan(slope(s))
        fibre = (S - sign * D / 2 * np.dot(plane, diameter) * (rot(hi) - rot(lo))) * 1000
        errxy = []
        for s, b in [(lo, "g1"), (hi, "g2"), (L / 2, "gc")]:
            d = rot(s)
            normal = diameter + np.dot(plane, diameter) * ((math.cos(d) - 1) * plane - math.sin(d) * axis)
            point = x + axis * s + plane * L * ratio * math.sin(math.pi * s / L) + normal * sign * D / 2
            expected = np.array([float(r[b + "_" + ch]) for ch in "xyz"])
            errxy.append(max(abs(expected - point)))
        errors.append([abs(float(r["length_mm"]) - fibre), max(errxy)])
    print("n,gauge error mm,geometry m", len(errors), np.max(errors, axis=0))
    for k in ("review", "section", "cowper"):
        a = rd(k + "_states")
        print(
            k,
            len(a),
            collections.Counter(v["kappa"] for v in a),
            collections.Counter(x["ok"] for x in rd(k + "_convergence")),
        )

    errors = np.max(errors, axis=0)
    assert len(g) == 352 and np.max(errors) < 1e-10
    stats["gauges"] = dict(count=len(g), max_length_gap_mm=errors[0], max_position_gap_m=errors[1])


def prepare():
    global vals, channels, sds, states, stateset, labels, key, by, bydict, contrast
    vals = rd("section_states")
    channels = ["dx_mm", "dy_mm", "mid_mm", "plus_ue", "minus_ue", "mean_ue", "diff_ue"]
    sds = np.array([0.02, 0.05, 0.05, 5.0, 5.0, 5 / math.sqrt(2), 5 * math.sqrt(2)]) * 4
    sds[[0, 1, 3, 4, 5, 6]] *= math.sqrt(2)

    def key(v):
        return v["member"], v["load"], float(v["d"]), float(v["ratio"])

    states = {key(v): v for v in vals}
    assert len(states) == 1320
    stateset = [
        (d, r)
        for d in [0.0, 0.1, 0.25]
        for r in [0, 0.001, -0.001, 0.002, -0.002, 0.005, -0.005, 0.01, -0.01, 0.02, -0.02]
    ]
    labels = np.array([int(bool(d)) + 2 * int(bool(r)) for d, r in stateset])

    def by(m, load):
        lds = load.split("|")
        s = [[states[m, ld, d, r] for ld in lds] for d, r in stateset]
        ok = np.array([all(int(v["inside"]) for v in t) for t in s])
        y = np.array([[[float(v[c]) for c in channels] for v in seq] for seq in s])
        err = np.array([[[float(v["grid_" + c]) for c in channels] for v in seq] for seq in s])
        return y, err, ok

    def bydict(f):
        return {(v["member"], v["loads"], float(v["d"]), float(v["ratio"])): v for v in rd(f)}

    def contrast(y):
        return y[:, None] - y[None, :]


def recalculate():
    runs = []

    def solve(n):
        base = read("actual") + read("controlled")
        whole = [(method, row) for method in ["original", "review", "section", "cowper"] for row in base]
        materials = {v["member"]: v for v in read("source/specimens")}

        def p(a, k):
            return float(materials[a["member"]][k])

        def kappa(method, x):
            D, t, nu = (p(x, k) for k in ("D", "t", "nu"))
            m = 1 - 2 * t / D
            return {
                "original": 1e100,
                "review": 0.5011,
                "section": 0.5011 if D < 0.15 else 0.50128,
                "cowper": 6
                * (1 + nu)
                * (1 + m * m) ** 2
                / ((7 + 6 * nu) * (1 + m * m) ** 2 + (20 + 12 * nu) * m * m),
            }[method]

        L, E, I, A, R, nu, K, N, r = np.array(
            [
                [
                    p(x, "L"),
                    p(x, "E") * (1 - float(x["d"])),
                    p(x, "I"),
                    p(x, "A"),
                    p(x, "D") / 2,
                    p(x, "nu"),
                    kappa(m, x),
                    float(x["N"]),
                    float(x["ratio"]),
                ]
                for m, x in whole
            ]
        ).T
        EA = E * A
        EI = E * I
        a = N / EA
        b = 2 * (1 + nu) * a / K
        c = N / EI
        starts = r * np.pi
        end = L / 2 - 0.05
        nn = max(3, n // 20)
        scale = np.array([end / n] * n + [np.full_like(end, 0.05 / nn)] * nn)
        pos = np.cumsum(scale, axis=0)
        pos = np.vstack([np.zeros_like(end), pos])
        xn = np.concatenate([pos[:-1], 0.5 * (pos[:-1] + pos[1:]), pos[1:]], axis=0).reshape(3, n + nn, -1)
        slope = starts * np.cos(np.pi * xn / L)
        ds = np.sqrt(1 + slope * slope)
        theta0 = np.arctan(slope)

        def F(x, i):
            tr = x[0] + theta0[i]
            s = np.sin(tr)
            co = np.cos(tr)
            dY = s * (1 + (a - b) * co)
            return (
                np.array([x[1], c * dY, co + a * co**2 + b * s**2, dY, co * a, np.ones_like(tr)]) * ds[i]
            )

        def fire(startangle):
            x = np.zeros((6, len(E)))
            x[0] = startangle
            for i, h in enumerate(scale):
                if i == n:
                    u = x.copy()
                k1 = F(x, (0, i))
                k2 = F(x + 0.5 * h * k1, (1, i))
                k3 = F(x + 0.5 * h * k2, (1, i))
                k4 = F(x + h * k3, (2, i))
                x = x + h * (k1 + 2 * (k2 + k3) + k4) / 6
            return x, u

        v0 = np.zeros_like(r)
        x, _ = fire(v0)
        y0 = x[0]
        v1 = -y0
        for j in range(7):
            x, u = fire(v1)
            y1 = x[0]
            if max(abs(y1)) < 1e-14:
                break
            dv = y1 * (v1 - v0) / np.where(abs(y1 - y0) > 1.0e-25, y1 - y0, 1)
            v0, y0, v1 = v1, y1, v1 - dv
        assert max(abs(y1)) < 1e-13, (n, max(abs(y1)))
        h = x[4] - u[4]
        S = x[5] - u[5]
        k = theta0[0, n]
        dtheta = u[0] - x[0]
        p = 1.0e6 * (h + R * dtheta) / (S + R * k)
        m = 1.0e6 * (h - R * dtheta) / (S - R * k)
        out = np.array([(2 * x[2] - L) * 1000, (x[3] - r * L) * 1000, x[3] * 1000, p, m, (p + m) / 2, p - m])
        for method in ["original", "review", "section", "cowper"]:
            s0 = {key(v): v for v in (base if method == "original" else rd(method + "_states"))}
            idx = [j for j, (model, w) in enumerate(whole) if model == method]
            B = np.array([[float(s0[key(whole[j][1])][c]) for j in idx] for c in channels])
            maxerr = np.max(abs(out[:, idx] - B), axis=1)
            runs.append(
                dict(
                    steps_to_station=n,
                    steps_in_station=nn,
                    model=method,
                    n_states=len(idx),
                    residual=float(max(abs(y1))),
                    **dict(zip(channels, maxerr))
                )
            )
            print(n, method, "dx/dy/mid [mm], gages/mean/diff [ue]", maxerr)
        return out

    x = solve(256)
    z = solve(512)
    print("indep resolution error", np.max(abs(x - z), axis=1))

    fine = np.max(abs(x - z), axis=1)
    assert max(fine[:3]) < 1e-8 and max(fine[3:]) < 1e-6
    assert all(
        max(t[c] for c in channels[:3]) < 2.0e-7 and max(t[c] for c in channels[3:]) < 3.0e-5 for t in runs
    )
    save("shooting.csv", dumpcsv(runs))
    stats["shooting"] = dict(records=4 * 1320, coarse_fine_max_gap=dict(zip(channels, fine)))


def mapdl():
    from scipy.integrate import quad

    def read_raw(pre, num):
        return np.loadtxt((A / "mapdl") / (pre + num + ".txt"))

    raw = {}
    err = rxerr = 0.0
    for row in rd("mapdl_fields"):
        num = row["case"]
        L = float(row["L"])
        r = float(row["ratio"])
        D = float(row["D"])
        N = float(row["N"])
        _, _, rx, ry, by = read_raw("end", num)
        rxerr = max(rxerr, abs(N + rx), abs(ry), abs(by))
        field = read_raw("field", num)
        meas = read_raw("meas", num)
        assert abs(N + rx) < max(abs(N) * 1e-6, 0.001)
        assert len(meas) + 1 == len(field) == int(row["segments"]) + 1
        S, delta = 0, 0
        for i in range(len(meas)):
            x0, y0 = field[i, 1:3]
            x1, y1 = field[i + 1, 1:3]
            lo = max(L / 2 - 0.05, x0)
            hi = min(L / 2 + 0.05, x1)
            if hi <= lo:
                continue
            elem_len = math.hypot(x1 - x0, y1 - y0) * (hi - lo) / (x1 - x0)
            S += elem_len * np.mean(np.interp([lo, hi], [x0, x1], meas[i, 1:3]))
            delta += elem_len * np.mean(np.interp([lo, hi], [x0, x1], meas[i, 3:5]))

        def gauge(z):
            length = quad(
                lambda x: math.hypot(1, np.pi * r * math.cos(np.pi * x / L))
                + z
                * r
                * np.pi**2
                / L
                * math.sin(np.pi * x / L)
                / (1 + (np.pi * r * math.cos(np.pi * x / L)) ** 2),
                L / 2 - 0.05,
                L / 2 + 0.05,
            )[0]
            return (S - z * delta) * 1e6 / length

        p = gauge(D / 2)
        m = gauge(-D / 2)
        x = field[-1, 3] * 1000
        y = field[len(field) // 2, 4] * 1000
        raw[num] = np.array([x, y, y + 1000 * r * L, p, m, (p + m) / 2, p - m])
        for i, k in enumerate(channels):
            if i != 2:
                err = max(err, abs(float(row[k]) - raw[num][i]))
    assert len(raw) == 60 and err < 1.0e-8 and rxerr < 0.001
    checks = []
    stats["MAPDL"] = dict(runs=60, raw_gap=float(err), reaction_max_N=rxerr)
    print("raw", len(raw), "rx", rxerr, "max gap", err)
    err = 0
    fields = rd("mapdl_fields")
    for row in rd("mapdl_channel_margins"):
        j = (int(row["group"]) - 1) * 12
        k = channels.index(row["channel"])
        meta = [
            next(v for v in fields[j + 8 : j + 12] if v["mechanism"] == m) for m in row["pair"].split("_")
        ]
        points = [raw[v["case"]][k] for v in meta]
        gap = abs(points[0] - points[1])
        margin = sds[k]
        if row["rule"] != "measurement":
            margin += sum(abs(raw[str(int(v["case"]) - 4).zfill(2)][k] - p) for v, p in zip(meta, points))
        if row["rule"] == "include_model_gap":
            margin += sum(abs(float(states[key(v)][channels[k]]) - p) for v, p in zip(meta, points))
        err = max(err, abs(gap - float(row["native_gap"])), abs(margin - float(row["bound"])))
        assert bool(int(row["hit"])) == (gap > margin)
        checks.append(
            dict(
                group=row["group"],
                member=row["member"],
                load=row["load"],
                pair=row["pair"],
                rule=row["rule"],
                channel=row["channel"],
                gap=gap,
                bound=margin,
                slack=gap - margin,
                hit=int(gap > margin),
            )
        )
        if row["rule"] == "include_model_gap" and (row["group"], row["pair"], row["channel"]) in [
            ("1", "H_B", "dy_mm"),
            ("5", "M_B", "plus_ue"),
        ]:
            print("boundary", gap, margin, gap - margin)
    print("630 point max gap", err)

    assert len(checks) == 630 and err < 1.0e-8
    stats["MAPDL"].update(channel_margins=len(checks), margin_max_gap=float(err))
    save("mapdl.csv", dumpcsv(checks))


def across():
    a = bydict("across_amplitudes")
    n = errmax = 0
    for m, load in sorted(set(k[:2] for k in a)):
        y, e, ok = by(m, load)
        scores = np.max((abs(contrast(y)) - e[:, None] - e[None, :]) / sds, axis=2)
        for j, (d, r) in enumerate(stateset):
            v = a[m, load, d, r]
            elig = ok & (labels != labels[j])
            assert int(v["inside"]) == int(ok[j]) and int(v["alt_eligible"]) == elig.sum()
            for name, idx in [
                ("increments", [0, 1, 3, 4, 5, 6]),
                ("with_direct", range(7)),
                ("opposed", [3, 4, 5, 6]),
                ("end_only", [0]),
            ]:
                val = np.min(np.max(scores[j, elig][:, idx], axis=1))
                if ok[j]:
                    errmax = max(errmax, abs(float(v[name + "_limit"]) - val))
                assert bool(int(v[name])) == (ok[j] and val > 1)
                n += 1
    assert n == 6336 and errmax < 1.0e-10
    stats["competitors"] = dict(count=n, max_gap=float(errmax))
    print("across", n, errmax)
    z = {
        (v["member"], v["loads"], v["baseline"], int(v["direct"]), float(v["d"]), float(v["ratio"])): v
        for v in rd("joint_distances")
    }
    seen = dev = 0
    for m, l, b, h in sorted(set(k[:4] for k in z)):
        y, e, ok = by(m, l)
        n = len(l.split("|"))
        idx = [0, 3, 4] if h else [0, 1, 3, 4]
        dy = contrast(y[:, :, idx]) / ([0.02, 5, 5] if h else [0.02, 0.05, 5.0, 5.0])
        D2 = (dy**2).sum(axis=(2, 3))
        if b == "shared":
            D2 -= ((dy.sum(axis=2)) ** 2).sum(axis=2) / (n + 1)
        else:
            D2 *= 0.5
        if h:
            loaded = contrast(y[:, :, 2])
            init = contrast(y[:, :, 2] - y[:, :, 1])
            D2 += np.sum((loaded / 0.05) ** 2, axis=2) + np.sum((init / 0.05) ** 2, axis=2) / (
                n if b == "shared" else 1
            )
        D = np.sqrt(D2)
        D[labels[:, None] == labels[None, :]] = np.inf
        for j, (d, r) in enumerate(stateset):
            v = z[m, l, b, h, d, r]
            mD = float(np.min(D[j]))
            assert bool(int(v["simple_pair_over4"])) == (mD > 4)
            dev = max(dev, abs(mD - float(v["nearest_D"])))
            seen += 1
    assert seen == 2112 and dev < 1.0e-10
    stats["joint"] = dict(count=seen, max_nearest_gap=float(dev))
    print("joint", seen, dev)
    err = 0
    for v in rd("force_tolerance"):
        d = float(v["d"])
        y, e, ok = by(v["member"], v["loads"])
        eff = (y[stateset.index((d, 0))] - y[0])[:, [0, 1, 3, 4]] / [0.02, 0.05, 5, 5]
        q = len(eff)
        E = np.eye(q)
        S = E + (np.ones((q, q)) if v["baseline"] == "shared" else E)
        D = np.sqrt((np.linalg.solve(S, eff) * eff).sum())
        eta = d / (2 - d)
        err = max(
            err,
            abs(float(v["nominal_D"]) - D),
            abs(float(v["exact_overlap_at"]) - eta),
            abs(float(v["eta_limit_for_D_gt_4"]) - max(0, (1 - 4 / D) * eta)),
        )
    assert err < 1e-10 and len(rd("force_tolerance")) == 64
    stats["joint"].update(force_conditions=64, force_max_gap=float(err))
    print("force tolerances", err)


def angle():
    a = rd("alignment")
    rvals = {
        (v["member"], v["load"], float(v["d"]), float(v["ratio"]), int(v["angle_deg"]), int(v["axes"])): v
        for v in a
    }

    def project(v, t):
        w = float(v["ref_fibre_offset"])
        # Using unequal-length weighting, reconstruct off-axis gauges from the actual aligned gauges.
        P0 = float(v["plus_ue"])
        M0 = float(v["minus_ue"])
        np_ = float(v["grid_plus_ue"])
        nm = float(v["grid_minus_ue"])
        P = lambda c: (1 + c) * (1 - w) / (2 * (1 - c * w))
        p = P(t) * P0 + (1 - P(t)) * M0
        m = P(-t) * P0 + (1 - P(-t)) * M0
        ep = P(t) * np_ + (1 - P(t)) * nm
        em = P(-t) * np_ + (1 - P(-t)) * nm
        y = np.array(
            [float(v["dx_mm"]), t * float(v["dy_mm"]), t * float(v["mid_mm"]), p, m, (p + m) / 2, p - m]
        )
        e = np.array(
            [
                float(v["grid_dx_mm"]),
                abs(t) * float(v["grid_dy_mm"]),
                abs(t) * float(v["grid_mid_mm"]),
                ep,
                em,
                (ep + em) / 2,
                ep + em,
            ]
        )
        return y, e

    def limit(vectors, cols=[0, 1, 3, 4, 5, 6]):
        y, e = np.stack(vectors).transpose(2, 0, 1, 3)
        delta = abs(contrast(y)) - e[:, None] - e[None, :]
        arr = np.max((delta / sds)[:, :, :, cols], axis=(2, 3))
        return min(arr[i, j] for i, j in itertools.combinations(range(4), 2))

    n = errmax = 0
    act = []
    for m, l, d, r in sorted(set(k[:4] for k in rvals)):
        ss = [states[m, l, dd, rr] for dd in (0, d) for rr in (0, r)]
        if not all(int(q["inside"]) for q in ss):
            continue
        by_angle = []
        for angle in range(0, 91, 15):
            t = math.radians(angle)
            vectors = [[project(v, p) for p in (math.cos(t), math.sin(t))] for v in ss]
            for count in (1, 2):
                v = rvals[m, l, d, r, angle, count]
                for name, idx in [
                    ("increments", [0, 1, 3, 4, 5, 6]),
                    ("with_direct", range(7)),
                    ("opposed_only", [3, 4, 5, 6]),
                    ("axial_end_and_transverse", [0, 1]),
                ]:
                    val = limit([q[:count] for q in vectors], idx)
                    errmax = max(errmax, abs(float(v[name + "_sd_limit"]) - val))
                    n += 1
                    if count == 2 and name == "increments" and v["family"] == "actual":
                        by_angle.append(val)
        if by_angle:
            act.append((m, l, d, r, min(by_angle)))
    print("alignment", n, errmax, [sum(r[-1] > cut for r in act) for cut in [0.5, 1, 2]])
    print("priority min", min(r[-1] for r in act if r[-1] > 2))
    print(
        "selected",
        [(l, r, v) for m, l, d, r, v in act if m == "322" and d == 0.25 and r > 0 and l in ["C06", "C11"]],
    )

    assert n == 42448 and errmax < 1e-10 and len(act) == 320
    cuts = [sum(map(int, [r[-1] > cut for r in act])) for cut in [0.5, 1, 2]]
    assert cuts == [64, 30, 12]
    save(
        "angles.csv",
        dumpcsv(
            [dict(member=m, load=l, d=d, ratio=r, minimum_across_seven_angles=v) for m, l, d, r, v in act]
        ),
    )
    stats["directions"] = dict(
        n_limits=n,
        max_error=float(errmax),
        seven_angle_pass=cuts,
        minimum_at_2x=float(min(q[-1] for q in act if q[-1] > 2)),
    )


def fixed():
    # Reconstruct same-amplitude decisions independently, from paired state response columns.
    hist = read("contrasts")
    fixed_pair = {(v["model"], *key(v), v["pair"]): v for v in rd("mechanism_pairs")}
    assert len(fixed_pair) == 19200
    oldpair = {(*key(v), v["pair"]): v for v in hist}
    assert len(oldpair) == 4800
    grids = collections.defaultdict(lambda: collections.Counter())
    counts = collections.Counter()
    for v in read("pilot_convergence") + read("expanded_convergence"):
        counts[v["contrast"]] += int(v["ok"])
        if "8_16" in v["contrast"]:
            for c in channels:
                grids[key(v)][c] += abs(float(v[c + "_end"]))
    assert len(counts) == 4 and all(v == 1320 for v in counts.values())
    deltas = []
    baseline = {}
    for model in ["original", "review", "section", "cowper"]:
        data = read("actual") + read("controlled") if model == "original" else rd(model + "_states")
        s = {key(v): v for v in data}
        if model != "original":
            changes = rd(model + "_convergence")
            assert len(changes) == 2640 and sum(int(v["ok"]) for v in changes) == 2640
        count = collections.Counter()
        for v in read("quartets"):
            m, l, d, r = key(v)
            pack = {"H": s[m, l, 0.0, 0.0], "M": s[m, l, d, 0.0], "B": s[m, l, 0.0, r], "BM": s[m, l, d, r]}

            def ok(x):
                return (x["domain"] == "inside") if model == "original" else bool(int(x["inside"]))

            good = all(map(ok, pack.values()))
            values = []
            for a, b in itertools.combinations(pack, 2):
                pair = a + "_" + b
                u, t = pack[a], pack[b]
                report = fixed_pair[model, m, l, d, r, pair]
                assert int(report["valid"]) == int(ok(u) and ok(t))
                if not (ok(u) and ok(t)):
                    continue
                count["valid_pairs"] += 1

                def margin(x, c):
                    return grids[key(x)][c] if model == "original" else float(x["grid_" + c])

                flags = []
                for j, c in enumerate(channels):
                    threshold = sds[j] + sum(margin(x, c) for x in [u, t])
                    hit = abs(float(u[c]) - float(t[c])) > threshold
                    flags.append(hit)
                    assert int(hit) == int(report[c]), (model, key(v), pair, c)
                    if model == "original":
                        assert int(hit) == int(oldpair[m, l, d, r, pair][c])
                        baseline[m, l, d, r, pair, c] = hit
                    elif hit != baseline[m, l, d, r, pair, c]:
                        count["channel_flips"] += 1
                        if good:
                            count["flips_in_quartets"] += 1
                values.append(any(flags[:2] + flags[3:]))
            assert good == bool(int(v["valid"]))
            if good:
                count["valid_quartets"] += 1
                assert all(values) == bool(int(v["increments"]))
                count["actual" if v["family"] == "actual" else "controlled"] += int(all(values))
        assert (
            count["valid_pairs"] == 4626
            and count["valid_quartets"] == 758
            and count["actual"] == 34
            and count["controlled"] == 340
        )
        assert count["channel_flips"] == (0 if model == "original" else 24)
        deltas.append(
            dict(
                model=model,
                valid_pairs=count["valid_pairs"],
                valid_quartets=count["valid_quartets"],
                actual=count["actual"],
                controlled=count["controlled"],
                channel_flips=count["channel_flips"],
                flips_in_quartets=count["flips_in_quartets"],
            )
        )
    stats["groups"] = deltas
    save("eligibility.csv", dumpcsv(deltas))
    # Deduplicate physical contrasts at the original 1 micro-newton comparison tolerance.
    comp = collections.defaultdict(set)
    for v in read("quartets"):
        if v["family"] == "actual":
            comp[v["member"], round(float(v["N"]), 6), float(v["d"]), abs(float(v["ratio"]))].add(
                (int(v["increments"]), int(v["with_direct"]))
            )
    assert len(comp) == 140 and all(len(v) == 1 for v in comp.values())
    assert tuple(sum(next(iter(v))[k] for v in comp.values()) for k in [0, 1]) == (14, 20)
    stats["force_unsigned"] = dict(n=140, increments=14, with_direct=20)
    # Exact identity at matched N/E, limited to prescribed forces and this material model.
    equal = rd("load_scale_overlap")
    assert len(equal) == 352
    for q in equal:
        d = float(q["d"])
        assert abs(float(q["eta"]) - d / (2 - d)) < 1.0e-13
        assert abs(float(q["low_N"]) / (1 - d) - float(q["high_N"])) < 1e-8
        assert all(abs(float(x)) < 2e-11 for k, x in q.items() if k.endswith("_abs"))
    stats["matched_ratio"] = 352


def sensitivity():
    # Same fixed external load vector up to a single scalar, only one straight truss member changed.
    lookup = {(v["member"], v["d"]): v for v in csvpath(R / "straight_transfer.csv")}
    out = []
    for v in rd("force_tolerance"):
        d = float(v["d"])
        h = float(lookup[v["member"], v["d"]]["h"])
        D = float(v["nominal_D"]) * h * (1 - d) / (1 - h * d)
        assert 0 < h < 1 and D > 0
        eta = h * d / (2 - h * d)
        out.append(
            dict(
                member=v["member"],
                d=d,
                loads=v["loads"],
                baseline=v["baseline"],
                D_prescribed=v["nominal_D"],
                D_truss=D,
                drift_overlap=eta,
                drift_limit_if_D_gt4=eta * (1 - 4 / D) if D > 4 else "",
                D_at_1pct=D * max(0, 1 - 0.01 / eta),
            )
        )
    save("straight_D.csv", dumpcsv(out))


def main():
    metadata = dict(
        python=sys.version,
        command=[sys.executable, "-I", "-B", "verify.py"],
        at=datetime.datetime.now().astimezone().isoformat(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        threads_start=pools(),
        elapsed={},
    )
    try:
        for op in [
            verify_index,
            reconstruct,
            gages,
            prepare,
            recalculate,
            mapdl,
            fixed,
            across,
            angle,
            sensitivity,
        ]:
            ht = clock()
            op()
            metadata["elapsed"][op.__name__] = clock() - ht
        use = collections.Counter(v["path"] for v in events)
        for q in inputs:
            item = (P.parent / q["path_from_stage1"]).relative_to(workspace).as_posix()
            q["reads_after_hash"] = use[item] - 1
        save("inputs.csv", dumpcsv(inputs))
        save("results.json", dumpjson(stats))
        save("failures.csv", dumpcsv([], ["phase", "key", "reason"]))
        archive = sorted(files + [R / "verify.py", R / "README.md"])
        save(
            "manifest.csv",
            dumpcsv([dict(path=p.name, bytes=p.stat().st_size, sha256=sha(p)) for p in archive]),
        )
        metadata.update(manifest=sha(R / "manifest.csv"), ok=True)
    except BaseException:
        metadata.update(ok=False, error=traceback.format_exc())
        raise
    finally:
        metadata.update(
            threads_end=pools(),
            peak_bytes=psutil.Process().memory_info().peak_wset,
            seconds=clock() - t0,
            denied=sum(1 - v["allowed"] for v in events),
        )
        blob = dumpcsv(events)
        metadata["access_sha256"] = hashlib.sha256(blob).hexdigest()
        (log / "access.csv").write_bytes(blob)
        (log / "session.json").write_bytes(dumpjson(metadata))
        print(
            log.name,
            metadata["ok"],
            round(metadata["seconds"], 2),
            "s",
            round(metadata["peak_bytes"] / 2**20, 2),
            "MiB",
        )


if __name__ == "__main__":
    main()
