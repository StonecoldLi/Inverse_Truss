"""Rebuild T04-B's open development lineage only. Run python -I -B lineage.py."""
import csv
import encodings.utf_8_sig
import hashlib
import io
import json
import math
import os
import sys
import threading
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

if not __debug__:
    raise RuntimeError("Checks must remain enabled")
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
out = Path(__file__).resolve().parent
stage = out.parents[1]
root = stage.parents[1]
seeds = [11, 29, 47]
arms = ["B", "BX", "Bplus", "Local", "NoSigma", "MeanPool", "Balanced"]
inputs = ["T03-A/layout.csv", "T03-B/config.json", "T03-B/plan.md", "T03-B/split.csv",
          "T04-A/split.csv", "T04-A/layout.csv", "T04-A/plan.md", "T03-B_Review_KR/decision.md",
          "T04-A_Review_KR/decision.md", "T04-B/plan.md",
          "../../Phase_2/stage_2/02/RESULTS.md", "../../Phase_2/stage_3/00/RESULTS.md"]
manifests = [f"{task}/manifest.csv" for task in ["T03-A", "T03-B", "T04-A"]]
for seed in seeds:
    for arm in arms:
        inputs.extend(f"T03-B/weights/{seed}/{arm}/{name}" for name in
                      ["curve.csv", "selection.csv", "done.json"])
allow = {os.path.abspath(stage / name): name for name in inputs + manifests}
outputs = {"sources.csv", "dev.csv", "train.csv", "folds.csv", "selection_history.csv",
           "checks.json", "lineage.py", "access.jsonl"}
t0, c0 = time.perf_counter(), time.process_time()
stamp = lambda: datetime.now(timezone.utc).isoformat()
events = []
hash256 = lambda data: hashlib.sha256(data).hexdigest()
as_csv = lambda data: list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def audit(event, args):
    if event in {"os.listdir", "os.scandir", "subprocess.Popen", "os.system", "socket.connect",
                 "os.remove", "os.mkdir", "os.rename", "os.rmdir", "os.chdir", "os.link", "os.symlink"}:
        raise PermissionError(event)
    if event != "open":
        return
    name, mode, flags = args
    if isinstance(name, int):
        raise PermissionError("fd")
    path = os.path.abspath(name)
    local = Path(path).parent == out and Path(path).name in outputs
    read = not (flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
    ok = ((path in allow and read) or
          (local and (read or (Path(path).name == "access.jsonl" and flags & os.O_APPEND)
                      or (Path(path).name not in ("lineage.py", "access.jsonl") and flags & os.O_EXCL))))
    events.append(dict(utc=stamp(), name=str(Path(path).relative_to(root).as_posix()) if ok else str(path),
                       mode=mode, accepted=bool(ok)))
    if not ok:
        raise PermissionError(path)


sys.addaudithook(audit)
assert len(allow) == len(inputs) + len(manifests)
assert all(Path(a).resolve() == Path(a) for a in allow)
records, bindings, produced = {}, {}, {}


def take(name):
    with open(stage / name, "rb") as f:
        data = f.read()
    signature = hash256(data)
    key = Path(os.path.abspath(stage / name)).relative_to(root).as_posix()
    original = name.split("/")[0] in {"T03-A", "T03-B", "T04-A"} and name not in manifests
    if original:
        assert bindings[name] == (len(data), signature), name
    records[name] = dict(file=key, bytes=len(data), sha256=signature, checked_vs_manifest=int(original))
    return data


def put(name, data):
    file = out / name
    if file.exists():
        with open(file, "rb") as fp:
            if fp.read() != data:
                raise RuntimeError("Existing output differs: " + name)
    else:
        with open(file, "xb") as fp:
            fp.write(data)
    produced[name] = hash256(data)


def table(name, rows):
    buf = io.StringIO()
    writer = csv.DictWriter(buf, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    put(name, buf.getvalue().encode("utf-8"))


def build():
    for m in manifests:
        for item in as_csv(take(m)):
            key = m.split("/")[0] + "/" + item["file"]
            if key in inputs or (key.startswith("T03-B/weights/") and key.endswith(".pt")):
                assert key not in bindings
                bindings[key] = (int(item["bytes"]), item["sha256"])
    meta = {name: take(name).decode("utf-8-sig").splitlines() for name in inputs if name.endswith(".md")}
    assert "5,985" in meta["../../Phase_2/stage_2/02/RESULTS.md"][16]
    assert "270" in meta["../../Phase_2/stage_3/00/RESULTS.md"][45]
    assert "0/60" in meta["../../Phase_2/stage_3/00/RESULTS.md"][55]
    assert "关闭补测" in "\n".join(meta["T04-A_Review_KR/decision.md"])
    assert "(f+2)" in "\n".join(meta["T04-B/plan.md"])
    cfg = json.loads(take("T03-B/config.json"))
    assert (cfg["arms"], cfg["seeds"], cfg["every"], cfg["patience"], cfg["max_steps"]) == (
        arms, seeds, 250, 8, 10000)
    old = as_csv(take("T03-B/split.csv"))
    dev = as_csv(take("T04-A/split.csv"))
    assert len(old) == 55 and len(dev) == 30 and old[25:] == dev
    for key in ("g", "tag", "parent", "project_id", "geometry_id", "inputs_sha"):
        assert len({r[key] for r in old if r[key]}) == 55, key
    assert Counter((r["family"], r["scale"]) for r in dev) == Counter(
        {(a, "S" + str(b)): 2 for a in ["C1", "C2", "F1"] for b in range(1, 6)})
    design = {"35": "dev_C2_S1_01", "45": "dev_F1_S1_01"}
    assert {r["g"]: r["tag"] for r in dev if int(r["design"])} == design
    train = old[:25]
    for i, r in enumerate(old):
        assert r["g"] == f"{i:02d}" and r["role"] == ("train" if i < 25 else "dev")
        assert r["loads"] == "C06|W+X" and r["seed"] == "11"
        assert int(r["p"]) == (int(r["free_z"]) + 9) // 10
        if i >= 25:
            assert int(r["fold"]) == (i - 25) % 3
    for name in ["split.csv", "plan.md"]:
        assert records["T03-B/" + name]["sha256"] == cfg["fixed"][name]
    p_layout = defaultdict(list)
    for r in as_csv(take("T03-A/layout.csv")):
        assert r["axis"] == "Z" and r["unit"] == "mm"
        p_layout[r["g"]].append(tuple(int(r[k]) for k in ("rank", "node", "slot", "dof")))
    full = defaultdict(list)
    for r in as_csv(take("T04-A/layout.csv")):
        full[r["g"]].append(tuple(int(r[k]) for k in ("rank", "geo", "slot", "dof")))
    assert set(full) == {r["g"] for r in dev}
    for r in dev:
        g, n, p = r["g"], int(r["free_z"]), int(r["p"])
        assert len(full[g]) == n and full[g][:p] == p_layout[g] and len(p_layout[g]) == p
        assert [v[0] for v in full[g]] == list(range(1, n + 1))
        assert len({v[1] for v in full[g]}) == n
        assert all(slot == node - 1 and dof == 3*slot+2 for _, node, slot, dof in full[g])
    groups = {k: [r["g"] for r in dev if int(r["fold"]) == k] for k in range(3)}
    fold_rows = []
    for f in range(3):
        c, a = (f+1) % 3, (f+2) % 3
        assert len(groups[f]) == 10 and len(set(groups[f] + groups[c] + groups[a])) == 30
        fold_rows.append(dict(eval_fold=f, health_fold=c, fit_fold=a, eval_g="|".join(groups[f]),
                              health_g="|".join(groups[c]), fit_g="|".join(groups[a]),
                              a0_selection="none", plan_p_H=120, plan_p_D=120, plan_q_reject_D=120,
                              plan_threshold_H=120, plan_rank=115,
                              eval_design_g="|".join(sorted(set(groups[f]) & set(design)))))
    history, exposure, train_rows = [], defaultdict(int), Counter()
    for seed in seeds:
        for arm in arms:
            base = f"T03-B/weights/{seed}/{arm}/"
            done = json.loads(take(base + "done.json"))
            curve = as_csv(take(base + "curve.csv"))
            trace = as_csv(take(base + "selection.csv"))
            assert done["arm"] == arm and done["seed"] == seed
            assert done["bound"]["config.json"] == records["T03-B/config.json"]["sha256"]
            assert done["train"] == records[base + "curve.csv"]["sha256"]
            assert done["validation"] == records[base + "selection.csv"]["sha256"]
            assert [int(v["step"]) for v in curve] == list(range(1, done["steps"]+1))
            assert done["steps"] == max(int(v["step"]) for v in trace)
            for i in range(0, len(curve), 25):
                batch = [v["g"] for v in curve[i:i+25]]
                assert sorted(batch) == [r["g"] for r in train]
                train_rows.update(batch)
            assert {int(v["eval_fold"]) for v in trace} == {0, 1, 2}
            for f in range(3):
                part = [v for v in trace if int(v["eval_fold"]) == f]
                a = (f + 2) % 3
                best = math.inf
                stale = 0
                for j, v in enumerate(part):
                    assert stale < 8 and int(v["step"]) == (j+1)*250 <= 10000
                    assert int(v["selection_fold"]) == a and v["graphs"].split("|") == groups[a]
                    each = list(map(float, v["each"].split("|")))
                    loss = float(v["loss"])
                    assert len(each) == 10 and math.isclose(math.fsum(each)/10, loss, abs_tol=1e-12, rel_tol=0)
                    if loss < best:
                        best, step, stale = loss, int(v["step"]), 0
                    else:
                        stale += 1
                    assert (step, stale) == (int(v["best_step"]), int(v["stale"]))
                last = int(part[-1]["step"])
                assert stale == 8 or last == 10000
                final = done["best"][str(f)]
                assert (final["step"], final["metric"]) == (step, best)
                assert final["sha"] == bindings[base + str(step) + ".pt"][1]
                history.append(dict(seed=seed, arm=arm, eval_fold=f, selection_fold=a,
                                    selection_g="|".join(groups[a]), n_steps_scored=len(part),
                                    stop_step=last, best_step=step, best_loss=best,
                                    declared_weight_sha256=final["sha"], source=base+"selection.csv"))
                for g in groups[a]:
                    exposure[g] += len(part)
    assert len(history) == 63 and set(exposure) == set(full)
    dev_rows = []
    for r in dev:
        g, f, p = r["g"], int(r["fold"]), int(r["p"])
        dev_rows.append(dict(**r, legacy_design={"35": "C2_T02-A_B", "45": "F1_T02-B"}.get(g, "other"),
                             legacy_train_steps=0, legacy_select_for_eval=(f+1)%3,
                             legacy_select_checkpoints=exposure[g], legacy_health_for_eval=(f+2)%3,
                             legacy_T03B_eval=f, legacy_T04A_scheme_compared=1, independent=0,
                             fit_for_eval=(f+1)%3, threshold_for_eval=(f+2)%3, oof_eval=f,
                             current_a0_selection="none", current_search=int(r["members"]),
                             issued_max=3, healthy_scalars=2*p, current_scalars=2*p,
                             extra_scalars=0, z_prefix_verified=p))
    assert sum(v["z_prefix_verified"] for v in dev_rows) == 1344
    assert set(records) == set(manifests + inputs)
    summary = dict(phase="T04-B development, conditional entry not met",
                   source_count=len(records), original_manifest_checked=len(bindings.keys() & set(inputs)),
                   n_train_legacy=len(train), train_step_rows=sum(train_rows.values()),
                   dev_parents=len(dev), folds=3, in_legacy_train=0, historical_fits=21,
                   selection_records=len(history), selection_mother_checks=sum(exposure.values()),
                   free_z=sum(map(len, full.values())), geo10_z=sum(r["z_prefix_verified"] for r in dev_rows),
                   min_p=min(int(r["p"]) for r in dev), max_p=max(int(r["p"]) for r in dev),
                   one_per_graph_each_frame=sum(r["healthy_scalars"] for r in dev_rows), new_graphs=0,
                   external_clearance="unavailable; no independent dedup receipt",
                   restricted_sources_read=0, failures=[])
    table("sources.csv", list(records.values()))
    table("dev.csv", dev_rows)
    table("train.csv", [dict(**r, historical_update_steps=train_rows[r["g"]], current_use="none") for r in train])
    table("folds.csv", fold_rows)
    table("selection_history.csv", history)
    put("checks.json", (json.dumps(summary, indent=2)+"\n").encode())
    print(json.dumps(summary))


ok = False
try:
    assert threading.active_count() == 1
    build()
    ok = True
finally:
    with open(__file__, "rb") as f:
        script_hash = hash256(f.read())
    info = dict(script_sha256=script_hash, python=sys.version,
                executable=sys.executable, platform=sys.platform, python_threads=threading.active_count(),
                numeric_libraries="none", ok=ok, elapsed_s=time.perf_counter()-t0, cpu_s=time.process_time()-c0,
                outputs=produced)
    with open(out / "access.jsonl", "a", encoding="utf-8") as receipt:
        receipt.write(json.dumps(dict(**info, events=events)) + "\n")
