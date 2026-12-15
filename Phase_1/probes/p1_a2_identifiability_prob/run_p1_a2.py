"""Run the P1-A2 probe from the frozen split and render its outputs."""
from collections import Counter, defaultdict
import csv
import os
import platform
import sys
from time import perf_counter

import numpy as np
import torch

from fair_rebenchmark_2d import CHECKPOINTS, run_2d
from axial_fe import MECHANISMS, derivative_check
from freeze_clean_splits_2d import (FRAMEWORK, FROZEN, FULL, HERE, OLD, PROBE30, ROOT, SEED, STAGE,
                                   digest, dump, freeze, read)
from mixture_posterior_completeness_probe import PILOT, run_3d, wilson
from render_report import CHANNELS, render
from screen_observability import history_recheck, spatial_inputs
import scipy
import torch_geometric

def assets():
    phase3 = PILOT.parents[2]
    paths = [
        ROOT / "AGENT_PROTOCAL.txt", ROOT / "最终目标.txt", ROOT / "Phase_1/04_approved_spec.md",
        HERE.parent / "p1_a1_sensitivity/report.md",
        STAGE / "stage6_usrp_inverse/forward_builder.py", STAGE / "stage5_usrp_inverse/usrp_inverse_dataset.py",
        STAGE / "stage2_physics/truss_fe.py", phase3 / "phase1/physics.py",
        phase3 / "phase2/pilot_models.py", FRAMEWORK / "src/truss_inverse2/forward.py",
    ]
    paths.extend((FULL, OLD, PROBE30))
    paths.extend(FRAMEWORK / "runs" / path / "best.pt" for path in CHECKPOINTS.values())
    for key in ("gr1_01", "airport_roof"):
        paths.append(PILOT / key / "batch_summary.json")
        for folder in sorted(path for path in (PILOT / key).iterdir() if path.is_dir()):
            paths.extend(folder / name for name in ("u01.txt", "u02.txt", "u03.txt", "frequencies.txt"))
    return {path.relative_to(ROOT).as_posix(): digest(path) for path in paths}


def summarize_2d(raw):
    result = {}
    score_fields = ("raw_topk_recall", "effective_topk_recall", "effective_all_targets",
                    "effective_all_regions", "ungated_candidate_field_mae", "ungated_true_member_mae")
    for channel in CHANNELS:
        selected = [(r["damage_count"], r["channels"][channel]) for r in raw["case_results"]]
        healthy = [r for count, r in selected if count == 0]
        damaged = [r for count, r in selected if count > 0]
        ranks = [r["ranks"] for r in healthy]
        strata = {"all": damaged}
        for label in ("observable", "weakly_identifiable", "unobservable_reject"):
            strata[label] = [r for r in damaged if r["offline_tier"] == label]
        for count in (1, 2, 3):
            strata[f"{count}_damaged_members"] = [r for n, r in selected if n == count]
        methods = {}
        for method, budgets in selected[0][1]["predictions"].items():
            methods[method] = {}
            for k in budgets:
                rollup = {}
                for label, rs in strata.items():
                    m = [r["predictions"][method][k] for r in rs]
                    rollup[label] = {"N": len(m), **{
                        key: float(np.mean([r[key] for r in m])) if m else None for key in score_fields
                    }}
                predictions = [r["predictions"][method][k] for _, r in selected]
                rollup["convergence"] = {
                    "N": sum("converged" in r for r in predictions),
                    "converged": sum(bool(r.get("converged")) for r in predictions),
                    "retained_initial": sum(bool(r.get("retained_initial")) for r in predictions),
                }
                methods[method][k] = rollup
        result[channel] = {
            "health_false_alarm": wilson([r["alarm"] for r in healthy]),
            "damage_detection": topology_cluster_interval(raw["case_results"], channel),
            "offline_counts": dict(Counter(r["offline_tier"] for _, r in selected)),
            "rank_median": float(np.median([r["effective_rank"] for r in ranks])),
            "member_count_median": float(np.median([r["members"] for r in ranks])),
            "full_rank_geometries": sum(r["effective_rank"] == r["members"] for r in ranks),
            "sparse_region_offline_n": sum(r["sparse_region"] for r in damaged),
            "methods": methods,
        }
    return result


def topology_cluster_interval(cases, channel):
    # Preserve all variants of a mother geometry and the sampled topology counts.
    groups = defaultdict(list)
    for row in cases:
        if row["damage_count"]:
            groups[tuple(row["group"])].append(row["channels"][channel]["alarm"])
    strata = defaultdict(list)
    for (topology, _), values in groups.items():
        strata[topology].append((sum(values), len(values)))
    rng = np.random.default_rng([SEED, 42])
    resamples = np.zeros((4000, 2), dtype=int)
    for counts in strata.values():
        idx = rng.integers(len(counts), size=(len(resamples), len(counts)))
        resamples += np.array(counts)[idx].sum(axis=1)
    N = sum(map(len, groups.values()))
    successes = sum(sum(v) for v in groups.values())
    return {"N": N, "successes": successes, "value": successes / N, "geometry_clusters": len(groups),
            "interval_95": np.quantile(resamples[:, 0] / resamples[:, 1], [.025, .975]).tolist(),
            "interval_method": "percentile bootstrap by mother geometry, stratified by topology, 4000 resamples"}


def assemble(split, raw2d, raw3d, rows, hashes_before, timings):
    start = perf_counter()
    comparison = history_recheck(split["old_cases"])
    derivatives = {name: {kind: derivative_check(fe, kind) for kind in MECHANISMS}
                   for name, _, fe, _, _ in spatial_inputs()}
    hashes_after = assets()
    if hashes_before != hashes_after:
        raise ValueError("Source asset hash changed during the run")
    env = {k: os.environ.get(k) for k in ("PYTHONUTF8", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
    metrics = {
        "task": "P1-A2", "seed": SEED,
        "environment": {"sys_executable": sys.executable, "python": platform.python_version(),
                        "numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__,
                        "torch_geometric": torch_geometric.__version__, "env": env},
        "asset_sha256_before_after_equal": True, "asset_sha256": hashes_after,
        "split_counts": split["evaluation_damage_count_histogram"],
        "frozen_split_sha256": digest(FROZEN), "old_6_offline_regression": comparison,
        "3d_derivative_checks": derivatives,
        "2d": {**raw2d, "summary": summarize_2d(raw2d)}, "3d": raw3d,
        "timing_seconds": {**timings, "assembly_and_history_before_write": perf_counter() - start},
    }
    with (HERE / "completeness_curve.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    dump(HERE / "metrics.json", metrics)
    (HERE / "report.md").write_text(render(metrics, rows), encoding="utf-8")


def main():
    hashes = assets()
    start = perf_counter()
    if not FROZEN.exists():
        dump(FROZEN, freeze())
    split = read(FROZEN)
    if any(hashes[path] != value for path, value in split["source_hashes"].items()):
        raise ValueError("Frozen split sources no longer match")
    seconds_split = perf_counter() - start
    start = perf_counter()
    two_d = run_2d()
    seconds_2d = perf_counter() - start
    start = perf_counter()
    three_d, rows = run_3d()
    assemble(split, two_d, three_d, rows, hashes,
             {"read_or_freeze_split": seconds_split, "2d": seconds_2d, "3d": perf_counter() - start})


if __name__ == "__main__":
    main()
