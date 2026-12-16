"""Rebuild B from saved case errors. Run with Python + NumPy, no project imports.

parents.csv gives E as a fraction. In summary.csv positive gain = left E minus
right E in percentage points. Resample the same parents across methods and the
three fixed model seeds. No fitting or calls to the scoring pipeline.
"""
import csv
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EXAM = HERE.parents[1]
DEV = EXAM.parent / "03"
METHODS = ("0aP_small87", "0aP_mixed87", "0aP_130")
SEEDS = ("11", "29", "47")
MODELS = {f"{m}_{s}": (m, s) for m in METHODS for s in SEEDS}


def require(ok, context):
    if not ok:
        raise ValueError(context)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f)


def save(name, data):
    with (HERE / name).open("w", encoding="utf-8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(data)


def provenance(plan, lock):
    # The frozen index-to-name map contains no features, weights or responses.
    require(digest(DEV / "plan.json") == lock["plan03"], "03 plan")
    for name in ("cache/tags.json", "train.py"):
        require(digest(DEV / name) == plan["code"][name], name)
    tags = load(DEV / "cache/tags.json")
    views = plan["views"]
    require(set(views["select12"]) < set(views["select18"]), "selection nesting")
    require(set(views["mixed87"]) < set(views["130"]), "training nesting")
    training = {r["id"]: r for r in rows(DEV / "training.csv")}
    records = []
    for model, (method, seed) in MODELS.items():
        run, frozen = training[model], lock["selection"][model]
        size = method.split("_")[1]
        # 03/train.py runone selects this view before validation.
        view = "select12" if size.endswith("87") else "select18"
        require(run["plan"] == lock["plan03"] and run["weights_sha"] == frozen["sha"], model)
        require(run["order"] == frozen["order"] == f"orders/{size}_{seed}.npy", model)
        order = DEV / run["order"]
        require(digest(order) == plan["orders"][run["order"]], order)
        history = list(rows(DEV / "runs" / model / "history.csv"))
        best = min(history, key=lambda r: float(r["E"]))
        require(int(best["step"]) == int(run["beststep"]) == frozen["best"], model)
        require(int(history[-1]["step"]) == int(run["step"]) == frozen["last"], model)
        # The P stream is index 1. Verify exposure through the selected checkpoint.
        seen = np.load(order, allow_pickle=False)[1, :frozen["best"]] // len(plan["slots"])
        require(set(np.unique(seen)) == set(views[size]), model)
        entry = dict(model=model, best_step=frozen["best"], last_step=frozen["last"],
                     truncated=run["truncated"], selection_view=view)
        for key, source, count in ((size, "train", "parents"), (view, "dev", "selection")):
            group = [tags[i] for i in views[key]]
            require(len(set(group)) == len(group) == int(run[count]), (model, key))
            require(all(t.startswith(source + "_") for t in group), key)
            scales = [t.split("_")[2] for t in group]
            require(set(scales) <= {"S1", "S2", "S3"}, key)
            entry[source] = len(group)
            for sc in ("S1", "S2", "S3"):
                entry[f"{source}_{sc}"] = scales.count(sc)
        entry["train_shared_with_small87"] = len(set(views["small87"]) & set(views[size]))
        records.append(entry)
    return records


def parent_errors(tag, lock, keys, receipt):
    _, family, scale, _ = tag.split("_")
    score = EXAM / "score" / f"{tag}.json"
    name = f"cases/{tag}.csv"
    require(digest(score) == receipt and digest(EXAM / name) == load(score)["files"][name], tag)
    values = {model: {} for model in MODELS}
    for r in rows(EXAM / name):
        model, key = r["model"], r["key"]
        if r["group"] != "A" or not model.startswith("0aP_"):
            continue
        context = (tag, model, key)
        require((r["tag"], r["family"], r["scale"], r["state"]) == (tag, family, scale, "H"), context)
        require(MODELS.get(model) == (r["method"], r["seed"]) and r["valid"] == "1", context)
        require(key in keys and key not in values[model], context)
        channels = [float(r["abs_" + q]) / max(float(r["truth_" + q]), floor)
                    for q, floor in zip("uNR", lock["floors"])]
        error = sum(channels) / 3
        require(all(abs(a - float(r[b])) < 1e-12
                    for a, b in zip(channels + [error], "uNRE")), context)
        values[model][key] = error
    for model, cases in values.items():
        require(set(cases) == keys, (tag, model, keys - cases.keys()))
    return {model: sum(cases.values()) / len(keys) for model, cases in values.items()}


def main():
    plan, lock = load(DEV / "plan.json"), load(EXAM / "lock.json")
    require(digest(EXAM / "lock.json") == load(EXAM / "preregistered.json")["lock"], "04 lock")
    source = provenance(plan, lock)
    tags = sorted(t for t in lock["test"] if t.split("_")[2] in ("S3", "S4", "S5"))
    keys = {f"H__reconstructed_combo__C{i:02d}" for i in range(1, len(lock["combos"]) + 1)}
    require(len(set(tags)) == len(tags) == 26 and len(keys) == 30 and keys == set(plan["slots"][8:38]), "scope")
    receipts = load(EXAM / "complete.json")["tags"]
    parent = {t: parent_errors(t, lock, keys, receipts[t]) for t in tags}
    # Cross-check parent, model and pooled estimates only after rebuilding from cases.
    tables = EXAM / "tables"
    for filename, estimates, n in [
        ("parent_scores", {(t, m): parent[t][m] for t in tags for m in MODELS}, 30),
        ("by_seed", {("all", m): np.mean([parent[t][m] for t in tags]) for m in MODELS}, 780),
        ("B", {("all", m): np.mean([parent[t][f"{m}_{s}"] for t in tags for s in SEEDS]) for m in METHODS}, 780),
    ]:
        for row in rows(tables / (filename + ".csv")):
            if row["panel"] != "B" or row.get("subset", "all") != "all":
                continue
            key = (row.get("tag", "all"), row.get("model") or row["method"])
            require(abs(estimates.pop(key) - float(row["E"])) < 1e-12, key)
            require(int(row.get("cases", row.get("loads"))) == n and int(row["failed"]) == 0, key)
            if filename == "B":
                require(int(row["executions"]) == n * len(SEEDS), key)
        require(not estimates, filename)
    # Match 04's frozen stratum order and random stream. Resample whole parents.
    strata = defaultdict(list)
    for i, t in enumerate(tags):
        strata[tuple(t.split("_")[1:3])].append(i)
    rng = np.random.default_rng(lock["seed"])
    n_boot = int(lock["bootstrap"].split()[0])
    draws = np.hstack([rng.choice(ids, (n_boot, len(ids))) for ids in strata.values()])
    paired = {(r["left"], r["right"], r["seed"]): r for r in rows(tables / "paired.csv")
              if r["panel"] == "B" and r["subset"] == "all"}
    summary = []
    for left, right in zip(METHODS, METHODS[1:]):
        for seed in (*SEEDS, "mean"):
            seeds = SEEDS if seed == "mean" else (seed,)
            a, b = [np.array([[parent[t][f"{m}_{s}"] for s in seeds] for t in tags]).mean(axis=1)
                    for m in (left, right)]
            gain = a - b
            lo, hi = np.quantile(gain[draws].mean(axis=1), [.025, .975])
            ref = paired.pop((left, right, seed))  # paired.csv uses right minus left
            delta = np.array([gain.mean(), lo, hi]) + [float(ref[k]) for k in ("value", "hi", "lo")]
            require(int(ref["n"]) == len(tags) and max(abs(delta)) < 1e-12, ref)
            summary.append(dict(left=left, right=right, seed=seed, parents=len(tags),
                                left_pct=100*a.mean(), right_pct=100*b.mean(), gain_pp=100*gain.mean(),
                                lo95_pp=100*lo, hi95_pp=100*hi, improved=sum(gain > 0),
                                tied=sum(gain == 0), worse=sum(gain < 0)))
    require(not paired, "unexpected paired rows")
    save("summary.csv", summary)
    save("sources.csv", source)
    save("parents.csv", [dict(tag=t, loads_per_model=len(keys), **parent[t]) for t in tags])
    print(f"B verified: {len(tags)} parents x {len(MODELS)} models x {len(keys)} loads; "
          f"{len(summary)} paired estimates and intervals matched.")


if __name__ == "__main__":
    main()
