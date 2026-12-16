"""Read-only checks of the stored §5 vectors, shared by sealing and verification.

The original FE readers validate the two frozen D manifests. The E checks work
in NumPy, with no model, new prediction, autograd calculation or solver. All
row counts derive from the selected tensor hashes and the physical manifests.
"""
from collections import defaultdict
from itertools import product
import json
import math
import re

import numpy as np

from . import dataset, gradients as gd, metrics, regressions as rg
from .gradients import arrays, check, rows, sha, ORIGINAL, REVISION

CHANNELS = ("u", "N")
POINTS = (0., .1)
STEPS = (.001, .0005)
LIMITS = {"fp32": 1e-5, "fp64": 1e-10}


def _json(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def _table(items, fields, name):
    out = {}
    for r in items:
        k = tuple(r[f] for f in fields.split())
        check(k not in out, name + "_duplicate")
        out[k] = r
    return out


def _same(r, expected, name):
    """Text, IDs and flags are exact. Small FP64 roundoff only for metrics.

    Physical inequalities are always tested separately on unrounded numbers.
    """
    for k, want in expected.items():
        value = r[k]
        if isinstance(want, (float, np.floating)):
            got = float(value)
            ok = math.isfinite(got) and math.isfinite(want) and math.isclose(
                got, want, rel_tol=2e-12, abs_tol=0.)
        elif isinstance(want, (dict, list)):
            ok = (json.loads(value) if isinstance(value, str) else value) == want
        elif want is None:
            ok = value in (None, "")
        else:
            ok = str(value) == str(want)
        check(ok, name + ":" + k)


def _summary(run, c, stage, summary, expected):
    recorded = _json(run/"stages"/(stage + ".json"))["stats"]
    check(summary == recorded and all(c[stage][k] == v for k, v in recorded.items()),
          stage + "_stage_mismatch")
    _same(summary, expected, stage + "_summary")


class _Inputs:
    """An isolated view of the archived physical inputs, without a worker token."""

    def __init__(self, run, purpose):
        index = _json(run/"data_index.json")
        path = run/("data_" + purpose + ".json")
        check(sha(path) == index["allow_sha256"][purpose], "vector_role_pin")
        data = _json(path)
        self.pairs = data["pairs"]
        self.allowed = data["allowed"]
        check(data["source_run"] == REVISION.name and data["purpose"] == purpose
              and set(self.allowed) == dataset._tags(self.pairs), "vector_role")

    def payload(self, tag, kind):
        check(re.fullmatch(r"s[0-9]{2}_(H|M_[0-9]+_2500)", tag)
              and kind in self.allowed[tag], "vector_forbidden_payload")
        key = f"contracts/in_dist/c06/payload/{tag}/{kind}.npz"
        pin = self.allowed[tag][kind]
        check(self.pins[REVISION][key] == pin, "vector_payload_pin")
        return dataset._arrays(dataset._frozen_bytes(REVISION/key, pin), kind)

    def inputs(self, tag):
        return self.payload(tag, "inputs")


def _audit(run, purpose):
    ds = _Inputs(run, purpose)
    # Do not call Audit.close() here. Its worker-only job writes an access CSV.
    a = gd.Audit(run, ds, "vector_recheck")
    ds.pins = a.pins
    return a


def _manifest(a, path, root=ORIGINAL):
    a.allowed.add((root, path))
    return rows(a.get(root, path))


def _single_truth(run):
    a = _audit(run, "single")
    anchor, = [r for r in _manifest(a, "anchor_manifest.csv") if r["mode"] == "M"]
    pair, = a.ds.pairs
    _same(anchor, dict(seat_id="seat_00", passed=True, d=.25, combination="C06",
                       member_id=pair["member_id"], member_role=pair["member_role"],
                       parent_group=pair["parent"]), "single_anchor")
    tags = (pair["healthy"], pair["damaged"])
    check(tags == ("s00_H", f"s00_M_{anchor['member_id']}_2500"), "single_anchor_tags")
    truth = []
    for tag in tags:
        x = a.ds.inputs(tag)
        y = a.ds.payload(tag, "targets")
        key = f"states/{tag}/responses.npz"
        a.allowed.add((ORIGINAL, key))
        raw = arrays(a.get(ORIGINAL, key), ("C06_F", "C06_u", "C06_N"))
        check(np.array_equal(raw["C06_F"].ravel(), x["actual_force_N"].ravel())
              and np.array_equal(raw["C06_u"][~x["supports"].ravel()], y["u"])
              and np.array_equal(raw["C06_N"], y["N"]), "single_D_DR_identity")
        truth.append(y)
    return pair, truth


def _single_vectors(v, y, row):
    check(set(v) == {"h_u", "h_N", "d_u", "d_N"}
          and all(x.dtype == np.float32 for x in v.values()), "single_vector_schema")
    pred = [{q:v[s+"_"+q] for q in CHANNELS} for s in ("h", "d")]
    result = metrics.measure(*pred, *y)
    _same(row, result, "single_vector")
    return max(abs(row[k]-z) for k,z in result.items() if isinstance(z, float))


def _single(run, c):
    pair, truth = _single_truth(run)
    s = _json(run/"single_graph_metrics.json")
    history = s.pop("history")
    setup = s.pop("setup")
    checks = rows(run/"single_graph_checks.csv")
    check(setup == _json(run/"single_setup.json") and setup["pair"] == pair
          and setup["objective"] == "B1" and setup["check_every"] == 20
          and len(history) == len(checks) == s["checks"]
          and 2 <= len(history) <= 100, "single_inventory")
    weights = run/"weights/single"
    check(sha(weights/"step_0.pt") == setup["initial_checkpoint"], "single_initial_hash")
    deviations = []
    eligible = []
    totals = []
    for i,(row,line) in enumerate(zip(history, checks, strict=True), 1):
        n = i*20
        check(row == _json(run/f"single_checks/step_{n:04d}.json")
              and row["step"] == n and row["finite"] is True and row["nonfinite"] == 0
              and row["status"] == "completed"
              and all(math.isfinite(v) for v in row.values() if isinstance(v,float))
              and row["eligible"] == metrics.qualifies(row), "single_history")
        _same(line, row, "single_csv")
        totals.append(max(row[t+"_"+q+"_rel"] for t,q in product("hd", CHANNELS)))
        if row["eligible"]:
            eligible.append(n)
        if row["eligible"] or n == 2000:
            check(row["checkpoint_sha256"] == sha(weights/f"step_{n}.pt"), "single_hash")
            deviations.append(_single_vectors(arrays(weights/f"step_{n}.npz"), truth, row))
        else:
            check(not line["checkpoint_sha256"] and "checkpoint_sha256" not in row,
                  "single_extra_checkpoint")
        check(metrics.single_gate(history[:i]) == (i == len(history)), "single_exact_stop")
    _summary(run, c, "single", s, dict(passed=True, steps=n, checks=len(checks),
              eligible=len(eligible), best_max_total=min(totals), last=history[-1]))
    return dict(checks=len(checks), eligible_steps=eligible, stored=len(deviations),
                max_abs_difference=max(deviations), max_total=totals[-1],
                delta_u=history[-1]["u_delta_rel"], delta_N=history[-1]["N_delta_rel"])


def _snapshots(run):
    s = _json(run/"selection.json")
    out = defaultdict(list)
    for arm,role in product(("B0", "B1"), ("best", "last")):
        epoch = s[arm][role]
        key = s[arm]["model_sha256"][str(epoch)]
        pin = s[arm]["sha256"][str(epoch)]
        check(re.fullmatch("[A-F0-9]{64}",key) and
              sha(run/"weights"/arm/f"epoch{epoch:03d}.pt") == pin, "vector_selection")
        out[key].append(dict(arm=arm, role=role, epoch=epoch, sha256=pin))
    return out


def _gradient_index(items):
    lookup = _table(items, "snapshot direction point channel h", "gradient")
    for r in items:
        check(all(math.isfinite(float(r[k])) for k in ("ad_error","fe_error","ad_l2")),
              "gradient_nonfinite")
        check(r["passed"] == r["fe_passed"] == "True" and r["nonfinite_count"] == "0",
              "gradient_hard_status")
        if float(r["h"]) == .0005:
            for prefix in ("ad", "fe"):
                check(0 <= float(r[prefix+"_error"]) <= min(1e-5, float(r[prefix+"_convergence_limit"])),
                      "gradient_hard_limit")
    return lookup


def _gradient_sources(a):
    manifest = _manifest(a, "gradient_manifest.csv")
    refs = _manifest(a, "tables/gradient_sources.csv", REVISION)
    gm = gd.indexed(manifest, lambda r:(int(r["direction"]),float(r["point"]),r["channel"],float(r["h"])),
                    product(range(19),POINTS,CHANNELS,STEPS), "direction")
    sources = gd.indexed(refs, lambda r:(int(r["direction"]),float(r["d"])),
                         product(range(19),gd.STENCIL), "direction_sources")
    core = [r for r in _manifest(a, "damaged_pairs_manifest.csv") if r["role"] == "V"]
    anchor, = [r for r in _manifest(a,"anchor_manifest.csv") if r["mode"] == "G"]
    def identity(r):
        return (r["seat_id"], r["member_id"], r["member_role"], r["mode"])
    expected = {identity(r) for r in core + [anchor]}
    check(len(core) == 18 and len(expected) == 19 and
          {identity(r) for r in manifest} == expected, "direction_manifest")
    return gm,sources


def _gradient_channels(run, key, aliases, j, inputs, table):
    meta, _, ids, _, _, tau, delta, truth = inputs
    rel = f"directional_vectors/{key[:20]}/direction{j:02d}.npz"
    pin = sha(run/rel)
    vectors = arrays(run/rel)
    check(len(vectors) == 30 and all(z.dtype == np.float64 and z.ndim == 1
          for z in vectors.values()), "direction_vector_schema")
    for q in CHANNELS:
        y = {d:vectors[f"{q}_{round(d*10000):04d}"] for d in gd.STENCIL}
        check(all(z.shape == (len(ids[q]),) for z in y.values()), "direction_output_shape")
        for p in POINTS:
            ref = truth[p,q]
            ad = vectors[f"AD_{q}_{round(p*10000):04d}"]
            check(ad.shape == ref["derivative"].shape == (len(ids[q]),), "AD_shape")
            # Differentiate only the nine saved physical output states.
            fds = [((4*(y[h]-y[0.]) - (y[2*h]-y[0.])) if p == 0 else
                    (y[round(p+h,4)]-y[round(p-h,4)]))/(2*h) for h in STEPS]
            den = max(float(np.linalg.norm(ad)), tau[q]/.1)
            err = [float(np.linalg.norm(fd-ad))/den for fd in fds]
            limit = max(.8*err[0],1e-7)
            check(err[1] <= min(limit, 1e-5), "saved_AD_FD")
            for i,h in enumerate(STEPS):
                k = (key, str(j), str(p), q, str(h))
                check(k in table,"gradient_missing")
                rec = table[k]
                check(np.array_equal(fds[i],vectors[f"FD_{q}_{round(p*10000):04d}_{round(h*10000):02d}"]),
                      "saved_gradient_difference")
                diff = np.abs(fds[i]-ad)
                worst = int(np.argmax(diff))
                expected = dict(snapshot=key, aliases=aliases, arm=aliases[0]["arm"], epoch=aliases[0]["epoch"],
                    **meta, point=p, h=h, channel=q, units="m" if q=="u" else "N",
                    delta_at_010=delta[q], tau=tau[q], strong=delta[q]>tau[q],
                    fe_tangent_sha256=ref["pin"], fe_error=ref["errors"][i], fe_denominator=ref["den"],
                    fe_convergence_limit=ref["limit"], fe_passed=True, ad_error=err[i], ad_denominator=den,
                    ad_l2=float(np.linalg.norm(diff)), ad_max_abs=float(diff[worst]), ad_worst_id=ids[q][worst],
                    ad_convergence_limit=limit, fine_limit=1e-5, passed=True, nonfinite_count=0,
                    **gd.alignment(ad,ref["derivative"],tau[q]), vectors=rel,vectors_sha256=pin)
                _same(rec,expected,"gradient")
                yield expected


def _gradients(run, c):
    a = _audit(run, "audit")
    gm, sources = _gradient_sources(a)
    snapshots = _snapshots(run)
    table = _gradient_index(rows(run/"gradient_audit.csv"))
    check(len(table) == 152 * len(snapshots),"gradient_coverage")
    all_rows = []
    # Each FE tangent and its nine raw states are checked once across model snapshots.
    for j in range(19):
        inputs = gd._direction(a, j, gm, sources)
        for key,aliases in snapshots.items():
            all_rows.extend(_gradient_channels(run, key, aliases, j, inputs, table))
    fine = [r for r in all_rows if r["h"]==.0005]
    groups,diagnostic = defaultdict(list),defaultdict(list)
    for r in fine:
        k = tuple(str(r[n]) for n in ("snapshot","channel","point","mode","member_role"))
        signal = "strong" if r["strong"] else "weak"
        groups[k+("all",)].append(r)
        groups[k+(signal,)].append(r)
        for group in (r["mode"]+"_"+signal,signal):
            diagnostic[group].append(r)
    summary = _table(rows(run/"gradient_summary.csv"),
                     "snapshot channel point mode member_role signal","gradient_summary")
    check(set(summary) == set(groups), "gradient_summary_keys")
    for k, group in groups.items():
        _same(summary[k],dict(aliases=group[0]["aliases"],n=len(group),**gd.statistics(group)),
              "gradient_summary")
    stats = dict(passed=True, directions=19, snapshots=len(snapshots), rows=len(table),
                 expected=len(table), ad_failed_channels=0, **gd.statistics(fine))
    for name,step in zip(("coarse","fine"),STEPS,strict=True):
        for field in ("ad","fe"):
            stats[f"max_{field}_{name}"] = max(r[field+"_error"] for r in all_rows if r["h"]==step)
    _summary(run, c, "gradients", _json(run/"gradient_checks.json"), stats)
    return dict(**stats, summaries=len(groups), files=len(snapshots)*19,
                groups={k:dict(n=len(v),**gd.statistics(v)) for k,v in sorted(diagnostic.items())})


def _regression_index(items, legacy):
    table = _table(items, "arm precision tag case load_id channel", "regression")
    for r in items:
        if not legacy:
            check(r["collected"] == "True", "regression_collection")
        if r["case"] == "renumbering":
            check(0. <= float(r["ratio"]) <= LIMITS[r["precision"]]
                  and r["passed"] == "True" and r["interpretation"] == "hard_equivariance",
                  "renumbering_limit")
        else:
            check(r["interpretation"] == "physical_deviation_only"
                  and r["passed"] == ("True" if legacy else "")
                  and all(r[k]=="" for k in ("scale","denominator","ratio","ratio_limit","absolute_limit")),
                  "regression_diagnostic")
    return table


def _regression_inputs(a):
    # Only the three T upper chords, even if the anchor is a different bar.
    core = [r for r in _manifest(a, "damaged_pairs_manifest.csv")
            if r["seat_id"] in ("seat_00","seat_13","seat_24")
            and r["role"]=="T" and r["member_role"]=="upper_chord" and r["mode"]=="M"]
    tags = {}
    for r in core:
        i = r["seat_id"][-2:]
        pair = dict(healthy=f"s{i}_H", damaged=f"s{i}_M_{r['member_id']}_2500",
                    member_id=r["member_id"],seat_id=r["seat_id"])
        tags.update({pair[k]:pair for k in ("healthy","damaged")})
    check(len(tags) == 6, "regression_scope")
    checks = gd.indexed(_manifest(a,"regression_manifest.csv"), lambda r:(r["tag"],r["case"]),
                        product(tags,rg.CASES),"regression_manifest")
    for tag,pair in tags.items():
        data, fe_checks = rg._load_state(a,tag,pair,checks)
        yield tag,data,fe_checks


def _renumber(metric, row, x, force, precision):
    # The archived scale was accumulated at training dtype on the GPU.
    # Compare it to the FP64 physical scale allowing a small number of ULPs.
    # Apply the hard work-order threshold without tolerance to the actual ratio.
    q = metric["channel"]
    p = math.sqrt(1. + float(np.sum(force**2)))
    length = float(np.ptp(x["xyz_m"], axis=0)[:2].max())
    reference = p if q == "N" else p * length / float(np.mean(x["E_Pa"] * x["area_m2"]))
    dtype = np.float32 if precision == "fp32" else np.float64
    scale = float(row["scale"])
    check(math.isfinite(scale) and scale > 0 and
          math.isclose(scale, reference, rel_tol=16*np.finfo(dtype).eps), "renumbering_scale")
    denominator = max(metric["reference_norm"], scale)
    ratio = metric["error_l2"] / denominator
    limit = LIMITS[precision]
    check(ratio <= limit, "renumbering_vector_limit")
    _same(row, dict(denominator=denominator, ratio=ratio, ratio_limit=limit,
                   absolute_limit=denominator*limit), "renumbering")
    return ratio


def _regressions(run, c):
    a = _audit(run, "audit")
    saved = rows(run/"symmetry_regression.csv")
    legacy = run.name == "20261215T134954_65b5c18d" and "collected" not in saved[0]
    table = _regression_index(saved, legacy)
    scores = _table(rows(run/"regression_vs_fe.csv"),"arm precision tag load_id channel","regression_vs_fe")
    fe = _table(rows(run/"regression_fe.csv"),"tag case load_id channel","regression_fe")
    check(len(table)==336 and len(scores)==480 and len(fe)==126, "regression_coverage")
    selection = _json(run/"selection.json")
    ratios = defaultdict(list)
    peaks = {}
    zeros = defaultdict(list)
    negative = []
    deviations = defaultdict(list)
    for tag,data,checks in _regression_inputs(a):
        x,_,force,_,ids,truth = data
        for e in checks:
            k = (tag,e["case"],e["load_id"],e["channel"])
            _same(fe.pop(k), e, "regression_fe")
        for arm,precision in product(("B0","B1"),LIMITS):
            epoch = selection[arm]["best"]
            info = dict(arm=arm,precision=precision,tag=tag,epoch=epoch,
                        snapshot_sha256=selection[arm]["sha256"][str(epoch)])
            rel = f"regression_vectors/{arm}/{precision}/{tag}.npz"
            data_file = run/rel
            pin = sha(data_file)
            v = arrays(data_file)
            check(set(v) == {n+"_"+q for n,q in product(rg.LOADS,CHANNELS)}
                  and all(z.dtype == np.float64 for z in v.values()), "regression_vector_schema")
            trial = (arm,precision,tag)
            for q in CHANNELS:
                y = {load:v[load+"_"+q] for load in rg.LOADS}
                for load in rg.LOADS:
                    result = rg._compare(y[load],truth[q][load],q,ids[q])
                    _same(scores.pop(trial+(load,q)),info|result,"regression_vs_fe")
                for case,load,left,right in rg._equations(y):
                    metric = rg._compare(left,right,q,ids[q])
                    r = table.pop(trial+(case,load,q))
                    _same(r,dict(**info, **metric, vectors=rel,vectors_sha256=pin),"regression")
                    if case == "renumbering":
                        ratios[precision].append(_renumber(metric,r,x,force["F"],precision))
                    if case == "zero":
                        peak = float(r["zero_backward_max_abs"])
                        check(math.isfinite(peak) and peak >= 0 and
                              peaks.setdefault(trial, peak) == peak, "zero_backward")
                        zeros[q].append(metric["error_l2"])
                    else:
                        check(not r["zero_backward_max_abs"], "zero_backward_scope")
                    if case=="negation" and metric["relative"] is not None:
                        negative.append(metric["relative"])
                    if case != "renumbering":
                        unit = "relative" if metric["relative"] is not None else "error_l2"
                        deviations[load+"_"+q+"_"+unit].append(metric[unit])
    check(not table and not scores and not fe and len(peaks)==24 and
          all(len(ratios[k]) == 24 for k in LIMITS), "regression_keys")
    stats = dict(passed=True, states=6, arms=2, rows=336, expected=336, sentinel_errors=0,
                 zero_backward=len(peaks), fe_channels=126, output_vs_FE_channels=480,
                 max_fp32_ratio=max(ratios["fp32"]), max_fp64_ratio=max(ratios["fp64"]),
                 max_zero_u=max(zeros["u"]), max_zero_N=max(zeros["N"]))
    _summary(run, c, "regressions", _json(run/"regression_checks.json"), stats)
    return dict(**stats, hard=48, diagnostic=288, sign_evaluable=len(negative),
                sign_over_100pct=sum(v>1. for v in negative),
                max_sign_relative=max(negative,default=None),
                limits=LIMITS, fractions={k:max(ratios[k])/v for k,v in LIMITS.items()},
                deviation_maxima={k:max(v) for k,v in sorted(deviations.items())})


def verify(run, c):
    """Validate a completed E run with saved arrays only."""
    return dict(single=_single(run,c), gradients=_gradients(run,c), regressions=_regressions(run,c))


def controls(run, c):
    """Run read-only counterexamples through the exact acceptance functions."""
    results = {}

    def rejected(case, reason, fn):
        try:
            fn()
        except ValueError as exc:
            check(str(exc) == reason, f"{case}_wrong_rejection:{exc}")
            results[case] = str(exc)
        else:
            raise ValueError(case + "_missed")

    gradient = rows(run/"gradient_audit.csv")
    _gradient_index(gradient)
    duplicate = gradient.copy()
    duplicate[1] = gradient[0].copy()
    rejected("A2_gradient_duplicate", "gradient_duplicate", lambda:_gradient_index(duplicate))
    broken = gradient.copy()
    # CSV line 405 in the original batch. Selection can de-duplicate in a new batch.
    i = min(403,len(gradient)-1)
    broken[i] = gradient[i] | {"ad_error":"nan","passed":"False"}
    rejected("A2_gradient_nonfinite", "gradient_nonfinite", lambda:_gradient_index(broken))
    broken[i] = gradient[i] | {"passed":"False"}
    rejected("A2_gradient_false", "gradient_hard_status", lambda:_gradient_index(broken))
    rr = rows(run/"symmetry_regression.csv")
    legacy = run.name == "20261215T134954_65b5c18d" and "collected" not in rr[0]
    _regression_index(rr,legacy)
    i = next(i for i,r in enumerate(rr) if r["case"]=="renumbering" and
             r["precision"]=="fp32" and r["tag"].startswith("s24_M_") and r["channel"]=="u")
    rr[i] = rr[i] | {"ratio":"0.5","passed":"False"}
    rejected("A2_renumbering_limit", "renumbering_limit", lambda:_regression_index(rr,legacy))
    _, y = _single_truth(run)
    row = c["single"]["last"]
    v = arrays(run/"weights/single"/f"step_{row['step']}.npz")
    _single_vectors(v,y,row)
    v["h_u"][0] += 1.
    rejected("A2_single_prediction","single_vector:h_u_rel",lambda:_single_vectors(v,y,row))
    return results
