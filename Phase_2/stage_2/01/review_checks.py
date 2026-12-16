"""V-only FP64 checks for the 01 review. Raw alternatives never enter the benchmark."""
from common import *
from evaluate import forward
from load_paths import SplitSupport, fixed_matrix
from predict import deterministic, features, pack, restore, torch, arm_dir
from renumber import reorder
from Phase_2.src.p2_apdl import records
from Phase_2.src.p2_mechanics import sparse_fe as fe

TOL = 1.e-10
CASES = [f"C{i:02d}" for i in range(1, 25)]
# In the original order D, Lr, +X, -X, +Y, -Y, S_half, S_full.
ALT = {"C19": np.array([.6, 0, .6, .6, 0, -.6, 0, 0]),
       "C06": np.array([1., 0, .45, 0, 0, 0, 0, .625])}


def predict(model, x, forces):
    damage = torch.zeros_like(x["rigid"])
    batch = pack([(x, torch.from_numpy(f), damage) for f in forces])
    saved = batch["force"].clone()
    out = model(batch)
    need(torch.equal(saved, batch["force"]), "force_mutation")
    need(all(torch.isfinite(y).all() for y in out), "nonfinite_output")
    return {q: y.numpy().reshape(len(forces), -1) for q, y in zip(Q, out)}


def solve(m, forces):
    rhs = {i: f.ravel() for i, f in enumerate(forces)}
    sol = fe.solve(m, rhs)
    for k, f in rhs.items():
        need(fe.check(m, f, sol[k])["passed"], f"FE_check:{m['seat_id']}:{k}")
    return {q: np.stack([records.subset(m, sol[k][q], q) for k in rhs]) for q in Q}


def mixed_loads(tag, g, m, models, x):
    mask = g["supports"]
    labels = CASES + ["C06_D", "support_only", "zero"]
    # Keep the original D C06 in addition to the basis-assembled C06. Neither extra is scored.
    force = np.concatenate((g["F"][8:33], np.zeros_like(g["F"][:2])))
    force[-2, mask] = g["F"][32, mask]
    free = force.copy()
    free[:, mask] = 0.
    fc = force[:, mask]
    n = len(labels)
    pair = np.concatenate((force, free))
    response = {"FE": solve(m, pair)}
    for name in ("range", "masked_frozen", "free_range"):
        response[name] = predict(models[name], x, pair)
    for i, case in enumerate(labels):
        row = dict(tag=tag, case=case, fixed=int(mask.sum()), loaded=int(np.count_nonzero(fc[i])),
                   free_N=np.linalg.norm(free[i]), constrained_N=np.linalg.norm(fc[i]))
        for j, q in enumerate(Q):
            ref = g[q][8+i] if i < 25 else (-fc[i] if q == "R" else np.zeros_like(g[q][0]))
            denom = max(np.linalg.norm(ref), CFG["floors"][j])
            row["ref_" + q] = np.linalg.norm(ref)
            row["FE_vs_label_" + q] = np.linalg.norm(response["FE"][q][i] - ref) / denom
            need(row["FE_vs_label_" + q] <= TOL, "label:" + case)
            for name, out in response.items():
                y, y0 = out[q][i], out[q][i+n]
                expected = y0 - fc[i] if q == "R" else y0
                diff = np.linalg.norm(y - expected)
                row[name + "_" + q + "_abs"] = diff
                row[name + "_" + q] = diff / denom
                if name != "range":
                    need(diff / denom <= TOL, "support_identity:" + name + ":" + tag + ":" + case)
                    if i >= 25:
                        need(np.array_equal(y, ref), "absolute_control:" + name + ":" + case)
        yield row


def equivalent(tag, g, m, models, x):
    bases = g["F"][:8]
    C = fixed_matrix(tag, CFG["basis"], bases, g["C"])
    original = {name: predict(net, x, bases) for name, net in models.items() if name != "masked_frozen"}
    for case, alt in ALT.items():
        j = CASES.index(case)
        c = C[j]
        f = np.stack([bases.reshape(8, -1).T @ a for a in (c, alt)]).reshape(2, -1, 3)
        row = dict(tag=tag, case=case, F=rel(f[1], f[0]))
        need(row["F"] < TOL and rel(f[0], g["F"][8+j]) < TOL, "alternative_force")
        sol = solve(m, f)
        for k, q in enumerate(Q):
            ref = g[q][8+j]
            denom = max(np.linalg.norm(ref), CFG["floors"][k])
            by_basis = [g[q][:8].T @ a for a in (c, alt)]
            row["FE_basis_" + q] = np.linalg.norm(by_basis[0]-by_basis[1]) / denom
            row["FE_direct_" + q] = np.linalg.norm(sol[q][0]-sol[q][1]) / denom
            need(max(np.linalg.norm(y-ref)/denom for y in [*by_basis, *sol[q]]) <= TOL, "equivalent_FE")
        for name, y in original.items():
            direct = predict(models[name], x, f)
            for k, q in enumerate(Q):
                denom = max(np.linalg.norm(g[q][8+j]), CFG["floors"][k])
                a, b = direct[q]
                row[name + "_direct_" + q] = np.linalg.norm(a-b) / denom
                # Intentionally bypass the fixed coefficient guard only here to reproduce the counterexample.
                row[name + "_basis_" + q] = np.linalg.norm(y[q].T @ c - y[q].T @ alt) / denom
                need(row[name + "_direct_" + q] <= TOL, "equivalent_direct:" + name)
                if name == "relative_linear":
                    need(row[name + "_basis_" + q] <= TOL, "linear_control")
        yield row


def guard_tests(tag, g, x, net):
    f, c = torch.from_numpy(g["F"]), torch.from_numpy(g["C"])
    d = torch.zeros_like(x["rigid"])[None]

    def apply(force, coeff):
        return forward(net, {tag: dict(x=x, F=force, C=coeff, d=d)}, "health", "basis")[0]

    rows = []
    accepted = apply(f, c)
    need(all(accepted[tag+"_"+q].shape == g[q][8:32].shape for q in Q), "canonical")
    rows.append(dict(tag=tag, test="canonical", result="accepted"))
    def reject(name, expected, fn):
        try:
            fn()
        except ValueError as e:
            need(str(e) == expected + ":" + tag, "unexpected_rejection:" + str(e))
            rows.append(dict(tag=tag, test=name, result=str(e)))
        else:
            raise AssertionError("invalid basis accepted: " + name)

    reject("reversed_ids", "basis_order", lambda: fixed_matrix(tag, BASIS[::-1], f[:8], c))
    swapped = f.clone()
    swapped[[2, 3]] = f[[3, 2]]
    reject("swapped_wind", "basis_forces", lambda: apply(swapped, c))
    for case, alt in ALT.items():
        changed = c.clone()
        changed[CASES.index(case)] = torch.from_numpy(alt)
        reject(case, "basis_coefficients", lambda: apply(f, changed))
    return rows


def renumbered(net, x, g):
    p = np.random.default_rng(CFG["seed"]).permutation(g["nodes"])
    r = np.random.default_rng(19).permutation(g["bars"])
    g2 = reorder(g, p, r)
    x2 = features(g2, "cpu", torch.float64)
    y, z = [predict(net, a, b["F"][32:33]) for a, b in ((x, g), (x2, g2))]
    full = np.empty_like(g["xyz_m"])
    full[~g["supports"]] = y["u"][0]
    full[g["supports"]] = y["R"][0]
    ref = (full[p][~g2["supports"]], y["N"][0, r], full[p][g2["supports"]])
    err = max(rel(z[q][0], a, floor) for q, a, floor in zip(Q, ref, CFG["floors"]))
    need(err < TOL and torch.equal(x["cell"][p], x2["cell"]), "renumber_suppressed")
    return err


@torch.no_grad()
def main():
    deterministic(CFG["seed"])
    locked = read("selection.json")
    data = load("V")
    need(len(data) == 6 and locked["healthy"] == "range", "V_reference")
    fit = read(arm_dir("free_range") / "result.json")
    epochs = {k: locked["locked"][k] for k in ("range", "relative_linear")}
    epochs["free_range"] = fit["best"]
    nets, sources = {}, ["selection.json", "index.json", "config.json", "network.py", "health_order.json",
                        "healthy_cases.csv", "best_scores.csv", "snapshot_index.csv", "load_paths.py",
                        "review_fit.py", "review_checks.py", "evaluate.py", "predict.py", "train.py"]
    for name, epoch in epochs.items():
        model, meta = restore(name, epoch, "cpu")
        need(meta["index_sha"] == sha(ROOT / "index.json"), "model_index")
        nets[name] = model.double().eval()
        folder = arm_dir(name)/f"e{epoch:03d}"
        sources.append((folder/"weights.pt").relative_to(ROOT).as_posix())
        if name == "range":
            sources.extend((folder/f).relative_to(ROOT).as_posix() for f in ("V.npz", "V_basis.npz"))
    nets["masked_frozen"] = SplitSupport(nets["range"]).eval()
    p = Pilot("V")
    mixed, equivalents, guards, graphs = [], [], [], []
    for tag, g in data.items():
        state = p._model(g["seat"])
        m = fe.build(state["geometry"], state["seat"], independent=True)
        need(np.array_equal(m["fixed"], np.flatnonzero(g["supports"])) and
             np.array_equal(m["edges"], g["connectivity"]) and
             np.array_equal(m["xyz"], g["xyz_m"]), "order:" + tag)
        x = features(g, "cpu", torch.float64)
        mixed.extend(mixed_loads(tag, g, m, nets, x))
        equivalents.extend(equivalent(tag, g, m, nets, x))
        guards.extend(guard_tests(tag, g, x, nets["range"]))
        graphs.append(dict(tag=tag, rank_full=np.linalg.matrix_rank(g["F"][:8].reshape(8, -1)),
            rank_free=np.linalg.matrix_rank(g["F"][:8, ~g["supports"]]),
            renumber_max=renumbered(nets["free_range"], x, g)))
    standard = [r for r in mixed if r["case"] in CASES]
    need(len(standard) == 144 and len(equivalents) == 12 and len(guards) == 30, "coverage")
    for name, rows in (("mixed", mixed), ("equivalent", equivalents), ("guards", guards)):
        table("review/" + name + ".csv", rows)
    summary = dict(device="CPU FP64", epochs=epochs, basis=BASIS, alternatives=ALT,
                   consistency_tolerance=TOL, graphs=graphs, mixed_cases=len(standard),
                   active_cases=sum(r["constrained_N"]>0 and r["free_N"]>0 for r in standard),
                   equivalent_pairs=len(equivalents), guard_tests=len(guards))
    for name in ("FE", "range", "masked_frozen", "free_range"):
        summary[name] = dict(failures=sum(max(r[name+"_"+q] for q in Q)>TOL for r in standard),
                             max_relative={q:max(r[name+"_"+q] for r in standard) for q in Q})
    files = ["review/" + f for f in ("cases.csv", "scores.csv", "mixed.csv", "equivalent.csv", "guards.csv",
             "inference_cost.csv", "free_range_basis.npz", "masked_frozen_basis.npz", "masked_frozen_direct.npz",
             "free_range/curve.csv", "free_range/result.json")]
    for ep in {2, fit["best"], fit["epochs"]}:
        files.extend(f"review/free_range/e{ep:03d}/" + f for f in ("weights.pt", "meta.json", "V.npz"))
    summary["sha256"] = {f:sha(ROOT/f) for f in sorted(set(sources + files))}
    save("review/summary.json", summary)
    print("mixed", len(standard), summary["range"], summary["free_range"])
    print("equivalent", len(equivalents), "guards", len(guards))


if __name__ == "__main__":
    main()
