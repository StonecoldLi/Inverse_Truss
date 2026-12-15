"""Store P2.0 numerical evidence without opening any later-stage task."""

from collections import defaultdict

from .dedup import historical_evidence


def metrics_step(run, test_rows):
    from ..pilot import dumped, table

    grouped = defaultdict(list)
    for row in test_rows:
        flat = {**row["result"], **{k: row[k] for k in
                ("case_id", "fixture", "expected", "cohort", "status", "elapsed_s", "log")}}
        grouped[row["layer"]].append(flat)
    for layer, filename in (("projection", "projection_checks.csv"),
                            ("grouping", "group_fixture_checks.csv"),
                            ("contract", "contract_checks.csv"),
                            ("governance_budget", "budget_guard_checks.csv")):
        table(run / filename, grouped[layer], None if grouped[layer] else ("case_id", "status"))
    dumped(run / "projection_details.json", grouped["projection"])


def history_summary(rows, closures):
    statuses = [row.get("decision", row.get("status", row.get("actual", ""))) for row in rows]
    merges = [row for row in rows if row["expected"] == "merge"]
    return {"historical_comparisons": len(rows),
            "historical_pair_checks_pass": sum(row["passed"] for row in rows),
            "historical_merges_pass": sum(row["passed"] for row in merges),
            "historical_max_ex_m": max((row["ex_m"] for row in merges if row["ex_m"] is not None), default=None),
            "historical_max_el": max((row["el"] for row in merges if row["el"] is not None), default=None),
            "historical_independent_groups": {row["mode"]: row["independent_count"] for row in closures},
            "forced_cross_splits_rejected": sum(pair["passed"] for row in closures
                                                for pair in row["forced_cross_splits"]),
            "historical_by_decision": dict(sorted((decision, statuses.count(decision))
                                                  for decision in set(statuses))),
            "closure_records": len(closures)}


def historical_step(root, run, fingerprint):
    from ..pilot import dumped, table, write

    result = historical_evidence(root)
    sources, groups, records = (result[name] for name in ("sources", "groups", "geometries"))
    closures = result["closures"]
    counts = history_summary(groups, closures)
    forced = [dict(mode=row["mode"], **pair) for row in closures for pair in row["forced_cross_splits"]]
    table(run / "forced_split_checks.csv", forced)
    table(run / "schema/source_precision_trace.csv", result["source_precision_trace"])
    dumped(run / "schema/source_truth.json", result["source_truth"])
    roundtrips = result["roundtrips"]
    counts.update(inputs_present=len(sources), records_exported=len(records),
                  historical_roundtrip_max_abs_m=max(row["max_abs_coordinate_diff_m"] for row in roundtrips))
    inputs = [fingerprint(root, source["source_path"]) for source in sources]
    if any(row["sha256"].lower() != source["sha256"].lower() for row, source in zip(inputs, sources, strict=True)):
        raise RuntimeError("historical_input_changed_during_probe")

    dumped(run / "regression_inputs.json", {key: value for key, value in result.items() if key != "geometries"})
    dumped(run / "schema" / "legacy_records.json", records)
    dumped(run / "schema" / "contract.json", {"version": "unified-spatial-v1",
        "levels": ["legacy_geometry_regression", "geometry_only", "solvable_model", "verified_response"],
        "layers": ["L0 provenance", "L1 geometry", "L2 mechanical configuration", "L3 loads", "L4 responses"],
        "coordinate_system": "SI, right-handed +Z up", "code_in": "snapshot/Phase_2/src/p2_schema/schema.py",
        "validation_evidence": "contract_checks.csv", "response_storage": "basis/direct/diagnostics only"})
    table(run / "group_checks.csv", groups)
    dumped(run / "schema" / "group_closures.json", closures)
    dumped(run / "random_streams.json", {"entropy": 20261213, "generator": "PCG64", "streams": result["masking"]})
    table(run / "schema" / "roundtrip_checks.csv", [
        {"source_id": source["source_id"], **values} for source, values in zip(sources, roundtrips, strict=True)
    ])

    frozen_paths = [run / "snapshot/Phase_2/configs" / name for name in ("ranges.csv", "load_templates.json")]
    for original in frozen_paths:
        write(run / "configs" / original.name, original.read_bytes())
    table(run / "configs" / "source_map.csv", sources)
    source_map = root / "Phase_2/configs/source_map.csv"
    contents = (run / "configs/source_map.csv").read_bytes()
    if source_map.read_bytes() != contents:
        raise RuntimeError("frozen_source_map_changed")
    write(run / "snapshot/Phase_2/configs/source_map.csv", contents)
    return {"counts": counts, "sources": inputs,
            "passed": (result["passed"] and all(row["passed"] for row in closures)
                       and len(closures) == 2 and len(groups) == 30
                       and counts["forced_cross_splits_rejected"] == len(forced) == 6
                       and len(result["source_truth"]) == len(result["source_precision_trace"]) == 6
                       and len(records) == len(roundtrips) == len(sources) == 6)}
