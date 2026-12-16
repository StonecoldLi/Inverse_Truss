"""W §5.1–5.2 metrics. Original multi-graph E stored norms, not prediction vectors."""
import json
import numpy as np

from pilot00 import CFG, E, evidence, rows, need
from Phase_2.src.p2_sanity import metrics, pair_recheck as replay

FLOORS = dict(metrics.FLOOR, R=1.)
PAIR_STEPS = 12  # 36 T pairs / 3 per update. Only for the paired C06 path.


def relative(pred, true, q):
    """Original-order SI vectors after masking, one case and channel at a time."""
    x, y = map(metrics._vec, (pred, true))
    need(x.shape == y.shape, "metric_alignment:" + q)
    err = np.abs(x - y)
    ref = metrics._norm(y)
    denom = max(ref, FLOORS[q])
    ratio = metrics._norm(err) / denom
    need(np.isfinite(ratio), "metric_overflow")
    return dict(rel=ratio, ref_norm=ref, denom=denom, max_abs=float(err.max()),
                worst_index=int(err.argmax()), nonfinite=0)


def _check_snapshot(predictions, expected_epoch, expected_step):
    """Check each supplied snapshot, including missing fields and a uniformly stale batch."""
    if expected_epoch is None and expected_step is None and not any(
            "epoch" in r or "step" in r for r in predictions.values()):
        return  # Unstamped FE vectors for the reader self-check.
    if expected_epoch is not None:
        need(str(expected_epoch).isdecimal(), "expected_epoch")
        if expected_step is None:
            expected_step = int(expected_epoch) * PAIR_STEPS
    epochs = set()
    for tag, pred in predictions.items():
        epoch, step = str(pred.get("epoch")), str(pred.get("step"))
        need(epoch.isdecimal() and (expected_epoch is None or epoch == str(expected_epoch)),
             "prediction_epoch:" + tag)
        need(step == str(int(epoch) * PAIR_STEPS) and (expected_step is None or step == str(expected_step)),
             "prediction_step:" + tag)
        epochs.add(epoch)
    need(len(epochs) == 1, "prediction_epoch:mixed")


def score_c06(pilot, predictions, *, expected_epoch=None, expected_step=None):
    """01 paired validation. Pass the selected checkpoint counters separately from its rows."""
    need(set(predictions) == set(pilot.tags), "prediction_roster")
    _check_snapshot(predictions, expected_epoch, expected_step)
    members = {p["damaged"]: p["member_id"] for p in pilot.pairs}
    bound = expected_epoch is not None or expected_step is not None
    for tag, pred in predictions.items():
        need(pred.get("status", "completed") == "completed" and pred.get("nonfinite", 0) in (0, "0"),
             "prediction_status:" + tag)
        need(pred.get("tag", tag) == tag and pred.get("case", "C06") == "C06",
             "prediction_key:" + tag)
        if tag in members:
            if bound or "member_id" in pred:
                need(str(pred.get("member_id")) == members[tag], "prediction_member:" + tag)
        else:
            need(pred.get("member_id") in (None, ""), "prediction_member:" + tag)
    values = []
    for p in pilot.pairs:
        h, d = p["healthy"], p["damaged"]
        values.append(p | metrics.measure(predictions[h], predictions[d],
                                          pilot.targets(h), pilot.targets(d)))
    frozen = list(rows(evidence("frozen_denominators.csv")))
    return metrics.score_summary(values, pilot.pairs, frozen)


def increment_coverage(plan, values, q):
    """Intersect on the full pair key. Failed strong cases remain in the win denominator."""
    key = metrics.pair_key
    index = {key(r): r for r in values}
    keys = {key(p) for p in plan}
    need(len(index) == len(values) and set(index) <= keys and len(keys) == len(plan), "summary_roster")
    strong = {key(p) for p in plan if p[q + "_strong"]}
    valid = {k for k, r in index.items() if r["status"] == "completed"
             and r.get("nonfinite", 0) == 0 and r[q + "_delta_rel"] != metrics.NA
             and np.isfinite(r[q + "_delta_rel"]) and r[q + "_delta_rel"] >= 0}
    keep = strong & valid
    wins = sum(int(index[k][q + "_delta_rel"] < 1.) for k in keep)
    return dict(total=len(plan), strong=len(strong), strong_valid=len(keep), wins=wins,
                win_rate=wins / len(strong) if keep else metrics.NA,
                status="evaluable" if keep else metrics.NA)


def check_epoch(batch, arm, role, epoch):
    stage = "curve" if role in ("T", "V") else CFG["checkpoint"]
    for r in batch:
        need((r["arm"], r["role"], r["stage"], int(r["epoch"])) ==
             (arm, role, stage, epoch), "pair_epoch:" + r["damaged"])
        need(int(r["step"]) == epoch * PAIR_STEPS, "pair_step:" + r["damaged"])
    if role == "V":
        sealed = list(rows(evidence(f"epochs/V/{arm}/{epoch:03d}.csv")))
        need(batch == sealed, "pair_epoch_file")


def baseline():
    arm, stage = CFG["arm"], CFG["checkpoint"]
    selection = json.loads(evidence("selection.json"))[arm]
    epoch = selection[stage]
    model_sha = selection["model_sha256"][str(epoch)]
    for file in ("frozen_denominators.csv", "data_single.json", *(f"data_{k}.json" for k in "TVBR")):
        evidence(file)
    # Rebuild count, norm, strength and member identities from D′ arrays before using E errors.
    plans, ref = replay._plans(E)
    batches = {"V": [], "R": []}
    for r in rows(evidence("per_pair_metrics.csv")):
        if r["arm"] == arm and r["role"] in batches and int(r["epoch"]) == epoch:
            if r["role"] == "V" or r["stage"] == stage:
                batches[r["role"]].append(r)
    snapshots = replay._snapshots(rows(evidence("snapshot_scores.csv")))
    scores = []
    for role, raw in batches.items():
        check_epoch(raw, arm, role, epoch)
        plan = plans[role]
        summary = replay._group(raw, plan, ref)
        replay._match(snapshots[arm, stage, role], summary | dict(epoch=epoch, model_sha256=model_sha),
                      reason="snapshot")
        if role == "V":
            need(summary["total_rel_L2"] == selection[stage + "_val"], "selection_metric")
        values = [replay._row(r, ref) for r in raw]
        for q in metrics.CHANNELS:
            inc = increment_coverage(plan, values, q)
            need(inc["strong"] == summary[q + "_strong"] and inc["wins"] == summary[q + "_wins"]
                 and inc["win_rate"] == summary[q + "_micro"], "increment:" + q)
            scores.append(dict(arm=arm, epoch=epoch, step=epoch*PAIR_STEPS, role=role, case="C06",
                parents=summary["parents"], valid_pairs=summary["completed"], failed=summary["failed"],
                missing=summary["missing"], total_rel_L2_uN=summary["total_rel_L2"], channel=q,
                **inc, valid_parents=summary["parents"] - summary[q + "_undefined_parents"],
                strong_delta_rel_macro=summary[q + "_delta_rel_strong_macro"],
                weak_delta_abs_macro_SI=summary[q + "_delta_abs_weak_macro"], model_sha256=model_sha))
    return scores, batches, plans, ref
