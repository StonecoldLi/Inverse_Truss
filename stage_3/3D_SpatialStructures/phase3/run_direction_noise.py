"""Replicate the one-channel X substitution with separately modeled measurement precision."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from run_bounded_separation import Design, Plan, evaluate, fixtures, gate, summarize
from run_fixed_observation_inversion import verify_forward
from run_observation_check import save_json


SEED = 20261130
RATIOS = (.5, 1., 2., 4.)
METRICS = ("healthy", "wrong_region")
TEMPLATES = ("gr1", "gr2")


def x_candidates(design):
    # Direction indices 6 + 2i and 7 + 2i are the X and Y DOFs of slot i.
    return list(design.alternatives("direction"))[::2]


def reference(design):
    observed = design.healthy_distances([design.original])[0]
    wrong = design.full_distances(design.original, observed)
    return design.record(design.original, observed, wrong)


def test_candidates(design, control, candidates, ratio):
    healthy = design.healthy_distances(candidates, horizontal_sd_ratio=ratio)
    records = []
    for plan, distance in zip(candidates, healthy):
        wrong = design.full_distances(plan, distance, horizontal_sd_ratio=ratio)
        record = design.record(plan, distance, wrong, horizontal_sd_ratio=ratio)
        record["gate"] = gate(control["metrics"], record["metrics"])
        records.append(record)
    return records


def select_plan(candidates, *, require_gain):
    eligible = [i for i, row in enumerate(candidates)
                if row["gate"]["admitted" if require_gain else "guards_preserved"]]
    if not eligible and require_gain:
        return None
    return max(eligible or range(len(candidates)), key=lambda i: candidates[i]["gate"]["min_gain"])


def plan_from(record):
    return Plan(tuple(record["plan"]["slots"]), tuple(record["plan"]["sensor_rows"]))


def analyse(group):
    design = Design(group, include_load_alternatives=False)
    control = reference(design)
    candidates = x_candidates(design)
    attempted = {str(r): test_candidates(design, control, candidates, r) for r in RATIOS}
    frozen_slot = select_plan(attempted["1.0"], require_gain=False)
    preferred_inverse = design.inverse(candidates[frozen_slot], horizontal_sd_ratio=2.)
    return {"template": group.subtype, "geometry": group.geometry, "original": control,
            "candidates": attempted, "fixed_slot_at_equal_noise": frozen_slot,
            "forward_check": verify_forward(group, preferred_inverse)}


def distribution(values):
    return dict(zip(("q25", "median", "q75"), np.quantile(values, [.25, .5, .75]).tolist()))


def development_summary(records):
    result = {}
    for ratio in RATIOS:
        key = str(ratio)
        fixed = [r["candidates"][key][r["fixed_slot_at_equal_noise"]] for r in records.values()]
        counts = {template: 0 for template in TEMPLATES}
        for item in records.values():
            counts[item["template"]] += int(select_plan(item["candidates"][key], require_gain=True) is not None)
        result[key] = {"adaptive_passes": sum(counts.values()), "adaptive_passes_by_template": counts,
                       "fixed_passes": sum(row["gate"]["admitted"] for row in fixed),
                       "fixed_gains": {name: distribution([row["gate"]["gains"][name] for row in fixed])
                                       for name in METRICS},
                       "fixed_pooled_near_zero": {name: distribution([row["metrics"][name]["upper_near_zero"]
                                                                    for row in fixed]) for name in METRICS}}
    return result


def prepare_blind(group, ratio):
    design = Design(group, include_load_alternatives=False)
    control = reference(design)
    candidates = test_candidates(design, control, x_candidates(design), ratio)
    choice = select_plan(candidates, require_gain=True)
    selected = control if choice is None else candidates[choice]
    inverse = (design.inverse(design.original),
               design.inverse(plan_from(selected), horizontal_sd_ratio=ratio))
    return inverse, {"template": group.subtype, "actual_x_substitution": choice is not None, "plan": selected}


def blind_evaluation(groups, ratio):
    samples = {"original": [], "changed": []}
    metadata = {}
    for group in (g for g in groups if g.role == "calibration"):
        inverses, metadata[group.id] = prepare_blind(group, ratio)
        pool = inverses[0].pool
        noise = pool.noise(group, group.cases[0].id, 64)
        zero = np.zeros_like(pool.apply(pool.static.nominal))
        for name, inv in zip(samples, inverses):
            predicted, _, _ = inv.predict(inv.layout.draws(zero, noise))
            samples[name].extend(predicted["up_to_three"][0])
    thresholds = {name: float(np.quantile(scores, .95)) for name, scores in samples.items()}
    rows = {}
    for group in (g for g in groups if g.role == "test"):
        inverses, metadata[group.id] = prepare_blind(group, ratio)
        rows[group.id] = list(evaluate(group, inverses, thresholds))
        print(f"{group.id}: blind test complete", flush=True)
    summary = summarize(rows)
    primary = summary["second_support"]
    gain = primary["random"]["paired_coverage_gain"]
    passes = (primary["healthy"]["changed"]["alarm"]["mean"] <= .075
              and primary["random"]["changed"]["coverage"]["mean"] >= .20
              and gain["mean"] >= .03 and gain["interval_95"][0] > 0)
    return {"thresholds": thresholds, "geometry_metadata": metadata, "summary": summary, "rows": rows,
            "actual_changes": sum(metadata[key]["actual_x_substitution"] for key in rows),
            "passes": bool(passes)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    groups = list(fixtures(SEED, "p3xnoise", development_per_template=8))
    records = {}
    for group in (g for g in groups if g.role == "development"):
        records[group.id] = analyse(group)
        print(f"{group.id}: directional precision sensitivity complete", flush=True)
    summary = development_summary(records)
    eligible = [r for r in RATIOS if summary[str(r)]["adaptive_passes"] >= 12
                and all(n >= 4 for n in summary[str(r)]["adaptive_passes_by_template"].values())]
    ratio = max(eligible, default=None)
    result = {"seed": SEED, "ratios": RATIOS, "development": records, "summary": summary,
              "qualifying_ratio": ratio, "blind": None}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_json(args.output, result)
    print("Development passes per noise ratio: "
          + str({key: item["adaptive_passes"] for key, item in summary.items()}), flush=True)
    if ratio is not None:
        result["blind"] = blind_evaluation(groups, ratio)
        save_json(args.output, result)


if __name__ == "__main__":
    main()
