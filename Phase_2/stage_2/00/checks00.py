"""Reuse pilot controls and exercise the new joins on small in-memory copies."""
import json

from pilot00 import Pilot, ds, schema, E, check_roster, evidence, rows, need
from score00 import replay, metrics, check_epoch, increment_coverage, score_c06
from Phase_2.src.p2_sanity.revision_controls import PLAN


def controls(batches, plans, ref):
    log = []

    def record(source, case, expected, actual):
        log.append(dict(source=source, case=case, expected=expected, observed=actual, passed=expected == actual))

    def trial(case, expected, fn, source="00"):
        result = ds._probe(case, case, expected, fn)
        record(source, case, expected, result["actual"])

    # Existing controls use the same validators invoked in Pilot.audit and baseline.
    old = schema.run_contract_case("A11-16")
    record("schema", old["input"], old["expected"], old["actual"])
    t = Pilot("T")
    tag = "s00_M_1_2500"
    x = t.inputs(tag)
    name, field, value = ds._mutations(x, t.targets(tag)["N"])[0]
    trial(name + ":" + tag, "physical_mismatch:" + field,
          lambda: ds._exact(x | {field: value}, x), "dataset")
    for name, actual in replay.controls(E, json.loads(evidence("measurements.json"))).items():
        record("pair_recheck", name, PLAN["pairs"][name], actual)
    empty, = [r for r in metrics.fixtures() if r["case_id"] == "E-METRIC-EMPTY"]
    record("metrics", empty["case_id"], empty["expected"], empty["actual"])

    # E's missing *prediction* check does not cover a missing state at the ingestion boundary.
    source = list(t.provenance.values())
    expected = {r["tag"]: (r["seat"], r["role"]) for r in source}
    trial("drop_state:" + tag, f"E_C06:keys duplicate=[] missing=['{tag}'] extra=[]",
          lambda: check_roster([r for r in source if r["tag"] != tag], expected))

    v = Pilot("V")
    truth = {t: v.targets(t) for t in v.tags}
    identity = score_c06(v, truth)
    record("00", "V FE identity (reader + scorer)", "18 pairs, rel=0.0",
           f"{identity['completed']} pairs, rel={identity['total_rel_L2']}")
    failed = v.pairs[0]["damaged"]
    trial("failed_with_finite_vectors", "prediction_status:" + failed,
          lambda: score_c06(v, truth | {failed: truth[failed] | {"status": "failed"}}))
    raw = batches["V"]
    arm, epoch = raw[0]["arm"], int(raw[0]["epoch"])
    previous = list(rows(evidence(f"epochs/V/{arm}/{epoch-1:03d}.csv")))
    # Replay the review cases at the actual 01 scorer, independently of the E table validator.
    step = int(raw[0]["step"])
    expected_snapshot = dict(expected_epoch=epoch, expected_step=step)
    members = {p["damaged"]: p["member_id"] for p in v.pairs}
    snapshot = {tag: y | dict(tag=tag, member_id=members.get(tag), epoch=epoch, step=step)
                for tag, y in truth.items()}
    result = score_c06(v, snapshot, **expected_snapshot)
    record("00", "score_c06:matching_snapshot", "18 pairs, rel=0.0, u_wins=7, N_wins=12",
           f"{result['completed']} pairs, rel={result['total_rel_L2']}, "
           f"u_wins={result['u_wins']}, N_wins={result['N_wins']}")
    target, other = "s02_M_38_2500", "s02_M_187_2500"
    prior = dict(epoch=epoch-1, step=int(previous[0]["step"]))
    for case, bad, field in (
        ("mixed_epoch", snapshot[target] | prior, "epoch"),
        ("wrong_step", snapshot[target] | {"step": prior["step"]}, "step"),
        ("187_as_38", snapshot[other] | {"tag": target}, "member"),
        ("missing_member", {k: x for k, x in snapshot[target].items() if k != "member_id"}, "member"),
    ):
        trial("score_c06:" + case, "prediction_" + field + ":" + target,
              lambda: score_c06(v, snapshot | {target: bad}, **expected_snapshot))
    trial("score_c06:whole_previous_epoch", "prediction_epoch:" + v.tags[0],
          lambda: score_c06(v, {t: r | prior for t, r in snapshot.items()}, **expected_snapshot))

    wrong, = [r for r in previous if r["damaged"] == raw[0]["damaged"]]
    for case, patch, reason in (
        ("previous_epoch", {}, "pair_epoch:" + wrong["damaged"]),
        ("previous_step", dict(epoch=str(epoch)), "pair_step:" + wrong["damaged"]),
        ("relabelled_previous_values", dict(epoch=str(epoch), step=raw[0]["step"]), "pair_epoch_file"),
    ):
        trial(case, reason, lambda: check_epoch([wrong | patch, *raw[1:]], arm, "V", epoch))

    # Nonempty strong set and nonempty completed set, but disjoint. Keep all 18 in the roster.
    values = [replay._row(r, ref) for r in raw]
    invalid = [r | {"status": "failed"} if r["u_strong"] else r for r in values]
    stats = increment_coverage(plans["V"], invalid, "u")
    valid = sum(r["status"] == "completed" for r in invalid)
    record("00", "V u: all strong failed, weak completed",
           "11 completed, 7 strong, 0/18 effective, not_evaluable, not_evaluable",
           f"{valid} completed, {stats['strong']} strong, {stats['strong_valid']}/{stats['total']} effective, "
           f"{stats['status']}, {stats['win_rate']}")
    return log
