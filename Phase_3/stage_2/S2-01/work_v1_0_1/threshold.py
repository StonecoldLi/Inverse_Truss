"""S2-01. Pure nominal calibration and single-case A0. No file or dataset access."""
import hashlib
import json
import numpy as np
from scipy.special import ndtri

VERSION = "S2-01/A0/1.0.1"
B, RANK, CHECK, BATCH = 9999, 9500, 10000, 128
SPEC = {"profile", "ids", "channels", "T", "rho", "directions", "cov",
        "support", "loads", "family", "linear_axial", "reference", "validated"}
OBS = {"channels", "loads", "support", "reference", "delta", "valid", "model_id"}


class Invalid(ValueError):
    pass


def require(test, code):
    if not test:
        raise Invalid(code)


def reject(code):
    return dict(applicable=False, alarm=False, refusal=True, candidates=[], score=None,
                first=None, estimate=None, interval=None, p_mc=None, failure=code,
                pre=[], pre_groups=[], group_n=0, improved=False, over_budget=False,
                pre_over_budget=False, alarm_over_budget=False)


def fingerprint(spec, noise):
    h = hashlib.sha256()
    for key in sorted(spec):
        val = spec[key]
        h.update(key.encode() + b"\0")
        if isinstance(val, np.ndarray):
            h.update(str(val.shape).encode() + b"\0")
            h.update(np.ascontiguousarray(val, dtype="<f8").tobytes())
        else:
            h.update(json.dumps(val, ensure_ascii=False, separators=(",", ":")).encode())
        h.update(b"\0")
    h.update(noise.encode())
    return h.hexdigest()


def prepare(spec, noise="main", projection="raw"):
    """T shape m by q, directions q by 2. cov is the full q by q covariance of delta."""
    require(isinstance(spec, dict) and spec.keys() == SPEC, "SPEC")
    require(noise in ("main", "fixed", "declared") and projection in ("raw", "proj"), "MODE")
    require(spec["profile"] in ("geo10", "declared") and
            spec["family"] in ("C1", "C2", "F1") and spec["linear_axial"] is True
            and spec["validated"] is True, "DOMAIN")
    require(spec["loads"] == ("C06", "W+X"), "LOADS")
    require(isinstance(spec["support"], str) and len(spec["support"]) > 0, "SUPPORT")
    geo = spec["profile"] == "geo10"
    require(geo == (noise != "declared"), "PROFILE")
    require(spec["reference"] in (("paired",) if geo else ("paired", "nominal", "shared")), "REFERENCE")
    ids, channels = spec["ids"], spec["channels"]
    for keys in (ids, channels):
        require(isinstance(keys, tuple) and all(isinstance(k, str) and k and "|" not in k for k in keys)
                and len(set(keys)) == len(keys), "INDEX")
    m, q = len(ids), len(channels)
    require(m >= 4 and q > 2, "DIM")
    for key, shape in (("T", (m, q)), ("directions", (q, 2)), ("rho", (m,)), ("cov", (q, q))):
        v = spec[key]
        require(isinstance(v, np.ndarray) and v.dtype == np.float64 and v.shape == shape
                and np.isfinite(v).all(), "INVALID_" + key.upper())
    rho, cov, D = spec["rho"].copy(), spec["cov"], spec["directions"]
    require(np.min(rho) > 0 and np.max(rho) <= 1 + 1e-10, "RHO")
    require(np.array_equal(cov, cov.T) and np.linalg.cond(cov) <= 1e12, "COV")
    if geo:
        require(q % 2 == 0 and (D[::2, 1] == 0).all() and (D[1::2, 0] == 0).all(), "ORDER")
        v = cov.diagonal()
        require(np.array_equal(cov, np.diag(v)) and np.array_equal(v, np.tile(v[:2], q//2))
                and np.min(v) >= 2e-4 - 1e-16 and
                (noise != "fixed" or np.allclose(v, 2e-4, atol=1e-16, rtol=0)), "NOISE")
    try:
        L = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        raise Invalid("COV")
    W = np.linalg.solve(L, np.eye(q))
    if projection == "proj":
        A = W @ D
        require(np.linalg.matrix_rank(A) == 2, "DIRECTION_RANK")
        Q = np.linalg.qr(A, mode="complete")[0]
        W = Q[:, 2:].T @ W
    U = np.ascontiguousarray(spec["T"] @ W.T)
    a = np.einsum("ij,ij->i", U, U)
    cap = .8 / (1 - .8*rho)
    ok = a * cap**2 > 1e-14
    require(np.isfinite(a).all() and ok.any(), "NO_TEMPLATE")
    fp = fingerprint(spec, noise)
    # ID order is used only to serialize identical residuals in complete groups.
    display_rank = np.empty(m, dtype=np.intp)
    display_rank[sorted(range(m), key=ids.__getitem__)] = np.arange(m)
    return dict(version=VERSION, model_id=fp, noise=noise, projection=projection,
                ids=ids, display_rank=display_rank, channels=channels, loads=spec["loads"], support=spec["support"],
                reference=spec["reference"], q=q, m=m, dim=len(W), L=L, W=W, U=U, rho=rho,
                a=a, cap=cap, ok=ok, union=float(ndtri(1-.05/m)**2))


def seed(model, stream):
    require(stream in (1, 2, 3), "STREAM")
    return [2026122301, stream, ("main", "fixed", "declared").index(model["noise"]),
            ("raw", "proj").index(model["projection"]),
            *map(int, np.frombuffer(bytes.fromhex(model["model_id"][:32]), dtype="<u4"))]


def shortlist(r, tol, display_rank=None):
    # The fourth residual detects every tie that could straddle slot three.
    # When the first group overflows, count its entire size over m.
    ix = np.argpartition(r, 3, axis=1)[:, :4]
    vals = np.take_along_axis(r, ix, axis=1)
    order = np.lexsort((ix if display_rank is None else display_rank[ix], vals), axis=1)
    ix = np.take_along_axis(ix, order, axis=1)
    vals = np.take_along_axis(vals, order, axis=1)
    end = vals[:, 0] + tol
    first = (vals <= end[:, None]).sum(axis=1)
    overflow = first == 4
    if overflow.any():
        first[overflow] = (r[overflow] <= end[overflow, None]).sum(axis=1)
    # Track the start of the group containing rank 4 (zero-based).
    start = np.zeros(len(r), dtype=np.int8)
    for j in (1, 2, 3):
        new = vals[:, j] > end
        start[new] = j
        end = np.where(new, vals[:, j]+tol, end)
    return ix[:, :3], first, start, vals[:, 0]


def _fit(model, delta):
    y = delta @ model["W"].T
    z = np.linalg.norm(y, axis=1)
    dot = y @ model["U"].T
    a = model["a"]
    c = np.divide(dot, a, out=np.zeros_like(dot), where=model["ok"])
    np.clip(c, 0., model["cap"], out=c)
    gain = (2*dot - c*a)*c
    r = np.sqrt(np.maximum(0., z[:, None]**2 - gain))
    tol = 1e-7 + 1e-10*z
    idx, first, count, best = shortlist(r, tol, model["display_rank"])
    score = np.maximum(0., z*z-best*best)
    require(np.isfinite(score).all() and np.isfinite(r).all(), "NUMERIC")
    return dict(score=score, improved=z-best > tol, first_n=first.astype(np.int32),
                n=count, idx=idx, c=c, dot=dot, tol=tol,
                top_r=np.take_along_axis(r, idx, axis=1))


def draw(model, stream, pilot_n=128):
    require(0 < pilot_n <= 256, "PILOT_N")
    n = {1:B, 2:CHECK, 3:pilot_n}[stream]
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed(model, stream))))
    out = {k:[] for k in ("score", "improved", "first_n", "n")}
    for start in range(0, n, BATCH):
        # One full vector per replicate. Every member sees this very same vector.
        delta = rng.standard_normal((min(n-start, BATCH), model["q"])) @ model["L"].T
        fit = _fit(model, delta)
        for k in out:
            out[k].append(fit[k])
    return {k:np.concatenate(v) for k, v in out.items()}


def table(model, calibration):
    require(calibration.shape == (B,) and np.isfinite(calibration).all(), "CALIBRATION")
    ref = np.sort(calibration)
    ref.setflags(write=False)
    return dict(version=VERSION, model_id=model["model_id"], projection=model["projection"],
                union=model["union"], mc=float(ref[RANK-1]), ref=ref)


def decide(fit, cuts, line):
    require(line in ("mc", "union"), "LINE")
    alarm = (fit["score"] > cuts[line]) & fit["improved"]
    if line == "mc":
        numer = (B+1)-np.searchsorted(cuts["ref"], fit["score"], side="left")
        require(np.array_equal(alarm, (numer <= 500) & fit["improved"]), "RANK")
    else:
        numer = None
    return alarm, alarm & (fit["n"] == 0), numer


def outcomes(fit, cuts):
    out = {}
    for line in ("mc", "union"):
        alarm, refusal, _ = decide(fit, cuts, line)
        out[line+"_alarm"] = alarm
        out[line+"_refusal"] = refusal
    return out


def calibrate(spec, noise="main", projection="raw"):
    """Returns fit-ready model, cuts and simulation evidence. Never uses observed cases."""
    model = prepare(spec, noise, projection)
    cal = draw(model, 1)
    cuts = table(model, cal["score"])
    cal.update(outcomes(cal, cuts))
    return model, cuts, cal


def check_model(model, cuts):
    require(model["version"] == cuts["version"] == VERSION and
            model["model_id"] == cuts["model_id"] and model["projection"] == cuts["projection"]
            and cuts["union"] == model["union"] and cuts["ref"].shape == (B,)
            and cuts["ref"][RANK-1] == cuts["mc"], "CUT_MISMATCH")


def verify(model, cuts):
    check_model(model, cuts)
    v = draw(model, 2)
    v.update(outcomes(v, cuts))
    return v


def infer(model, cuts, obs, line="mc"):
    """One anonymous delta only. Returned pre is diagnostic, never an issued list."""
    try:
        check_model(model, cuts)
        require(isinstance(obs, dict) and obs.keys() == OBS, "FIELDS")
        for k in ("support", "reference", "loads", "channels", "model_id"):
            require(obs[k] == model[k], k.upper())
        x, valid = obs["delta"], obs["valid"]
        require(isinstance(x, np.ndarray) and x.dtype == np.float64 and x.shape == (model["q"],)
                and np.isfinite(x).all(), "DELTA")
        require(isinstance(valid, np.ndarray) and valid.dtype == bool and valid.shape == x.shape
                and valid.all(), "MISSING")
        fit = _fit(model, x[None, :])
        alarm, refusal, numer = decide(fit, cuts, line)
        ix = fit["idx"][0, :fit["n"][0]]
        pre = [model["ids"][i] for i in ix]
        groups = []
        for member, residual in zip(pre, fit["top_r"][0]):
            if not groups or residual > end:
                groups.append([])
                end = residual + fit["tol"][0]
            groups[-1].append(member)
        group = int(fit["first_n"][0])
        issue = bool(alarm[0] and group == 1)
        d = ci = None
        if issue:
            i = ix[0]
            a, rho, c = model["a"][i], model["rho"][i], fit["c"][0, i]
            d = float(np.clip(c/(1+rho*c), 0, .8))
            mid, half = fit["dot"][0, i]/a, 1.959963984540054/np.sqrt(a)
            lo, hi = max(0., mid-half), min(model["cap"][i], mid+half)
            ci = [float(np.clip(t/(1+rho*t), 0., .8)) for t in (lo, hi)] if lo <= hi else []
        return dict(applicable=True, alarm=bool(alarm[0]), refusal=bool(refusal[0]),
                    candidates=pre if alarm[0] and not refusal[0] else [], score=float(fit["score"][0]),
                    first=pre[0] if issue else None, estimate=d, interval=ci,
                    p_mc=float(numer[0]/(B+1)) if numer is not None else None,
                    failure="TIE_OVERFLOW" if refusal[0] else "", pre=pre, pre_groups=groups,
                    group_n=group, improved=bool(fit["improved"][0]), over_budget=group > 3,
                    pre_over_budget=group > 3, alarm_over_budget=bool(refusal[0]))
    except Invalid as exc:
        return reject(str(exc))
    except (TypeError, ValueError, KeyError, IndexError, ArithmeticError):
        return reject("SCHEMA_OR_NUMERIC")


def apply(spec, cuts, obs, noise="main", projection="raw", line="mc"):
    """Fail-closed wrapper for a supplied nominal specification."""
    try:
        return infer(prepare(spec, noise, projection), cuts, obs, line)
    except Invalid as exc:
        return reject(str(exc))
    except (TypeError, ValueError, KeyError, IndexError, ArithmeticError, np.linalg.LinAlgError):
        return reject("SCHEMA_OR_NUMERIC")
