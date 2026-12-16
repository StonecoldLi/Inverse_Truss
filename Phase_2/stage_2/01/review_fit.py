"""Single post-review paired control, isolated from the original nine-arm selection."""
from common import *
from predict import deterministic, tensors, arm_dir, health_score, restore, inputs, split, group, torch
from evaluate import load_prediction, forward, healthy_rows, aggregate, benchmark
from load_paths import fixed_matrix, SplitSupport
from train import fit


@torch.no_grad()
def compare(v, va, batch, keys, locked):
    # Match the original validation batch for direct scores and the per-graph batch for basis scores.
    for tag, g in v.items():
        C = fixed_matrix(tag, CFG["basis"], g["F"][:8], g["C"])
        va[tag]["C"] = va[tag]["F"].new_tensor(C)
    cases, metrics = [], []
    for label in ("range", "masked_frozen", "free_range"):
        arm = "range" if label == "masked_frozen" else label
        ep = locked[arm]
        folder = arm_dir(arm) / f"e{ep:03d}"
        model, meta = restore(arm, ep)
        if label == "masked_frozen":
            model = SplitSupport(model).eval()
        if label == "free_range" and not (ROOT / "review/inference_cost.csv").exists():
            table("review/inference_cost.csv", benchmark(model, va, arm))
        direct = split(model(batch), keys, v)
        basis, _ = forward(model, va, "health", "basis")
        header = dict(arm=label, role="V", epoch=ep, snapshot="best")
        for method, preds in (("direct", direct), ("basis", basis)):
            if method == "direct" and label != "masked_frozen":
                saved, _ = load_prediction(folder, "V", meta, v)
            elif method == "basis" and label == "range":
                saved = archive(folder / "V_basis.npz")
            else:
                np.savez(ROOT / f"review/{label}_{method}.npz", **preds)
                saved = archive(ROOT / f"review/{label}_{method}.npz")
            need(preds.keys() == saved.keys() and all(np.array_equal(preds[k], saved[k]) for k in saved),
                 "review_replay:" + label + ":" + method)
            rows = list(healthy_rows(header, v, preds, method))
            stats = aggregate(rows)
            need(len(rows) == 144 and abs(health_score(v, preds) - stats["total"]) < 1e-12,
                 "review_score")
            cases.extend(rows)
            metrics.append(stats)
            print(label, method, stats["total"])
            for field in ("family", "tag"):
                for key in sorted({r[field] for r in rows}):
                    metrics.append(aggregate([r for r in rows if r[field] == key], key))
    table("review/cases.csv", cases)
    table("review/scores.csv", metrics)


def main():
    arm = "free_range"
    lock = read("selection.json")
    need(lock["healthy"] == "range" and lock["local"] == "relative_nonlinear", "review_reference")
    baseline = read(RUNS / "range/result.json")
    deterministic(CFG["seed"])
    t, v = load("T"), load("V")
    need(len(t) == 12 and len(v) == 6 and
         {r["parent"] for r in t.values()}.isdisjoint(r["parent"] for r in v.values()), "review_split")
    tr, va = tensors(t), tensors(v)
    folder = arm_dir(arm)
    result = fit(arm, tr, va, v, lock["local"])
    for k in ("order_sha", "init_sha", "index_sha", "net_sha", "config_sha", "mode",
              "flags", "params", "batch", "epochs", "step", "loss"):
        need(result[k] == baseline[k], "paired_control:" + k)
    curve = csvrows(folder / "curve.csv")
    need(len(curve) == 50 and int(curve[-1]["step"]) == 1200 and
         int(min(curve, key=lambda r: float(r["V"]))["epoch"]) == result["best"], "best_epoch")
    keys = group(v, "health")
    batch = inputs(va, keys)
    for ep in sorted({2, result["best"], result["epochs"]}):
        model, meta = restore(arm, ep)
        saved, rows = load_prediction(folder / f"e{ep:03d}", "V", meta, v)
        with torch.no_grad():
            replay = split(model(batch), keys, v)
        need(len(rows) == 144 and health_score(v, saved) == float(curve[ep-1]["V"]) == meta["score"]
             and saved.keys() == replay.keys() and all(np.array_equal(saved[k], replay[k]) for k in saved),
             "split_snapshot:" + str(ep))
    print("T-only training, V snapshots verified", result["best"], result["val"], result["wall_s"])
    compare(v, va, batch, keys, dict(range=lock["locked"]["range"], free_range=result["best"]))


if __name__ == "__main__":
    main()
