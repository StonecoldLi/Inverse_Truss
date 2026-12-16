"""Independent 03 NumPy/SciPy primal and hand tangent versus 05 Torch on dev inputs.

Run as a dedicated process. Does not import the 05 scoring, FE or candidate builder.
"""
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from time import perf_counter as now
import traceback

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
sys.path[:0] = [str(BASE), str(BASE.parent / "03")]
import numpy as np
from numpy.linalg import norm
import scipy
import torch
import arms
import directions as original  # 03 independent forward, sparse PCG and hand chain rule

torch.set_num_threads(1)
PLAN = json.loads((BASE / "design.json").read_bytes())
METHODS = ("0a", "0b", "1a", "1b", "Classic20", "Arm2_20")
SEED = PLAN["model_seed"]
KEYS = ("xyz_m", "connectivity", "length_m", "member_role", "free", "fixed",
        "E_Pa", "area_m2", "H__A", "H__E")
LOADS = {"C06": "H__direct_combo__C06_F", "W+X": "H__basis__W+X_F"}
FLOOR = np.array(PLAN["relative_floor"])
LIMIT = 1e-8


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def scenarios(tag, member):
    """Explicit nominal whitelist. Chosen web, loads and points come from 05/design."""
    dev = BASE.parent / "02/learning/dev"
    p = dev / tag / "main_x.npz"
    if not tag.startswith("dev_") or digest(p) != json.loads((dev/"catalog.json").read_bytes())[tag]["inputs_sha"]:
        raise ValueError("dev input")
    with np.load(p, allow_pickle=False) as f:
        x = {key: f[key] for key in KEYS}
        j, = np.flatnonzero(f["member_ids"] == member)
        if x["member_role"][j] != "web":
            raise ValueError("expected design web")
        m = f["density_kg_m3"][j] * x["area_m2"][j] * x["length_m"][j]
        gravity = f["gravity_m_s2"]
        forces = {label: f[name].ravel() for label, name in LOADS.items()}
        loop = PLAN["loop"]
        if tag == loop["tag"]:
            node, = np.flatnonzero(f["node_ids"] == loop["B_node"])
            z = np.zeros_like(forces["C06"])
            z[3 * node + 2] = loop["B_N"]
            forces["point"] = z
    k0 = original.state(x, "H")
    kp = np.zeros_like(k0)
    kp[j] = -k0[j]
    for label, F0 in forces.items():
        Fp = np.zeros_like(F0)
        if label == "C06":
            Fp.reshape(-1, 3)[x["connectivity"][j]] = -m * gravity / 2
        for severity in PLAN["stencils"]["points"]:
            yield label, severity, x, k0 + severity * kp, F0 + severity * Fp, kp, Fp


def reference(x, k, F, method, directions):
    """Use 03 graph/predict and CSR PCG for y, 03 neural/expand/unpack for Jv."""
    warm = method == "Arm2_20"
    iterative = warm or method == "Classic20"
    f = x["free"]
    if method == "Classic20":
        W = None
        init = np.zeros(len(f))
    else:
        W = original.weights(("0b" if warm else method) + f"P_130_{SEED}")
        G = original.graph(x, k)
        y = tuple(q[0] for q in original.predict(G, W, F[None], x, k))
        init = y[0]
    if iterative:
        K = original.matrix(x, k=k)[2]
        u, it, *_ = original.pcg(K, 1/K.diagonal(), F[f], init, 1e-12, 20)
        if it != 20:
            raise ArithmeticError(f"03 early exit {it}")
        y = tuple(q[0] for q in original.recover(x, k, F[None], u[None])[0])
    out = []
    for kp, Fp in directions:
        if W is None:
            v = vp = init
        else:
            G1 = original.graph(x, k + kp)
            v, vp, dy, _ = original.neural(G, G1, x, k, kp, F, Fp, W)
        if iterative:
            Kp = original.matrix(x, k=kp)[2]
            u, up = original.expand(K, Kp, F[f], Fp[f], v, vp)[20]
            dy = original.unpack(x, k, kp, Fp, u, up)
        out.append(dy)
    return y, out


def discrepancy(row, name, lhs, rhs):
    for label, a, b, floor in zip("uNR", lhs, rhs, FLOOR, strict=True):
        delta = np.abs(a - b)
        index = int(delta.argmax())
        row[f"{name}_{label}_norm03"] = float(norm(b))
        row[f"{name}_{label}_rel"] = float(norm(delta) / max(norm(b), floor))
        row[f"{name}_{label}_maxabs"] = float(delta[index])
        row[f"{name}_{label}_index"] = index


def check(row, x, k, F, directions, rng):
    method = row["method"]
    start = now()
    candidate = arms.build(x, k, F, method, SEED)
    row.update(build_s=now()-start, iterations=candidate.iterations, status=candidate.status,
               residual=candidate.residual, run=candidate.run, best=candidate.beststep)
    z = tuple(rng.normal(size=len(q)) / max(norm(q), floor)
              for q, floor in zip(candidate.y, FLOOR, strict=True))
    start = now()
    gk, gF = candidate.vjp(z)
    row["vjp_s"] = now() - start
    row["fixed_F_error"] = float(norm(gF[x["fixed"]] + z[2]))
    start = now()
    y, predicted = reference(x, k, F, method, directions)
    row["reference_s"] = now() - start
    discrepancy(row, "y", candidate.y, y)
    for name, (kp, Fp), expected in zip(("web", "joint"), directions, predicted, strict=True):
        start = now()
        jvp = candidate.jvp(kp, Fp)
        row[f"{name}_jvp_s"] = now() - start
        discrepancy(row, name, jvp, expected)
        # Compare VJP to independent 03 chain rule. Its sign and magnitude need
        # to be correct even when both 05 directional products share a defect.
        left = sum(w @ q for w, q in zip(z, expected, strict=True))
        right = gk @ kp + gF @ Fp
        row[f"{name}_pair03"] = float(left)
        row[f"{name}_pair05"] = float(right)
        row[f"{name}_dual"] = float(abs(left - right) / max(abs(left), abs(right), 1.))
    errors = [v for key, v in row.items() if key.endswith(("_rel", "_dual", "_error"))]
    if len(errors) != 12 or not np.isfinite(errors).all() or max(errors) > LIMIT:
        raise ArithmeticError("crosscheck error")


def controls():
    """Zero free load has no verified fixed-20 derivative. Preserve direct support term."""
    tag, member = next(iter(PLAN["development"].items()))
    _, _, x, k, F, kp, Fp = next(scenarios(tag, member))
    F[:] = 0.
    F[x["fixed"][0]] = -250.
    answers = {}
    for method in METHODS:
        p = arms.build(x, k, F, method, SEED)
        if p.y[0].any() or p.y[1].any() or not np.array_equal(p.y[2], -F[x["fixed"]]):
            raise ArithmeticError("pure support load")
        refused = 0
        if method.endswith("20"):
            for function in (lambda: p.jvp(kp, Fp), lambda: p.vjp(p.y)):
                try:
                    function()
                except ArithmeticError:
                    refused += 1
            if refused != 2 or p.iterations != 0:
                raise AssertionError("early derivative")
        answers[method] = dict(status=p.status, support_only=True, derivative_refusals=refused)
    return answers


def main():
    start = now()
    assert SEED == 11 and len(PLAN["development"]) == 3
    weights = {}
    with (BASE.parent/"04/checkpoints.csv").open(encoding="utf-8-sig", newline="") as f:
        stored = {r["id"]: int(r["best"]) for r in csv.DictReader(f)}
    for method in METHODS[:4]:
        _, run, best, sha = arms._weights(method, SEED)
        if stored[run] != best:
            raise ValueError("04 checkpoint")
        weights[run] = dict(best=best, sha256=sha)
    validations = controls()
    rng = np.random.default_rng(PLAN["seed"])
    data, failures = [], []
    for tag, member in PLAN["development"].items():
        for load, d, x, k, F, kp, Fp in scenarios(tag, member):
            # Same dense k and load perturbations for all arms, including fixed entries.
            directions = [(kp, Fp), (k * rng.uniform(-.2, .2, len(k)),
                          norm(F) * rng.normal(size=len(F)) / np.sqrt(len(F)))]
            for method in METHODS:
                row = dict(tag=tag, member=member, load=load, d=d, method=method,
                           dofs=len(F), bars=len(k), fixed_dF_N=float(norm(Fp[x["fixed"]])))
                t = now()
                try:
                    check(row, x, k, F, directions, rng)
                    row["passed"] = True
                except Exception:
                    row["passed"] = False
                    failures.append(dict(key=[tag, member, load, d, method], error=traceback.format_exc()))
                row["case_s"] = now()-t
                data.append(row)
        print(tag, len(data), "failures", len(failures), flush=True)
    path = HERE / "crosscheck.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in data for k in r)))
        w.writeheader()
        w.writerows(data)
    keys = {(r["tag"], r["load"], r["d"], r["method"]) for r in data}
    if len(data) != len(keys) or len(keys) != 84:
        raise AssertionError("incomplete or duplicated cases")
    maxima = {k: max((r[k] for r in data if r["passed"]), default=None)
              for k in data[0] if k.endswith(("_rel", "_dual", "_error"))}
    inputs = [BASE/"design.json", BASE/"arms.py", HERE/"check.py", BASE.parent/"04/checkpoints.csv",
              *(BASE.parent/"03"/q for q in ("ops.py", "metrics.py", "pcg.py", "directions.py"))]
    report = dict(cases=len(keys), passed=sum(r["passed"] for r in data), failures=failures,
                  tolerance=LIMIT, max_errors=maxima, support_controls=validations,
                  checkpoints=weights, seed=PLAN["seed"], source_sha={str(a.relative_to(BASE.parent)): digest(a) for a in inputs},
                  csv_sha=digest(path), device="CPU FP64", torch_threads=torch.get_num_threads(),
                  python=sys.version, torch=torch.__version__, numpy=np.__version__, scipy=scipy.__version__,
                  wall_s=now()-start, peak_MiB=original.memory())
    (HERE / "check.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(maxima, report["wall_s"], report["peak_MiB"])
    if failures:
        raise AssertionError("see arms/check.json")


if __name__ == "__main__":
    main()
