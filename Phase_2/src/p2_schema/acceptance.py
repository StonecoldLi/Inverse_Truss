"""Check the independently frozen plan against the single permitted pytest collection."""

import csv
import json
import math
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

PLAN = Path("Phase_2/configs/p2_0_acceptance.csv")


def load_plan(root):
    with (root / PLAN).open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("empty_registry")
    if (len({row["case_id"] for row in rows}) != len(rows)
            or any(not all(row.values()) for row in rows)):
        raise ValueError("registry_incomplete")
    if sum(row["cohort"] == "original" for row in rows) != 66:
        raise ValueError("baseline_denominator")
    return rows


def reconcile(plan, observed):
    if not plan:
        raise ValueError("empty_registry")
    registry = {item["case_id"]: item for item in plan}
    seen = Counter(item["case_id"] for item in observed)
    results = []
    for entry in observed:
        key = entry["case_id"]
        measurement = entry["result"]
        case = registry.get(key, {"case_id": key, "layer": "unregistered",
                                  "fixture": "unexpected test", "expected": "absent", "cohort": "unexpected"})
        status = entry["status"]
        if key not in registry:
            status = "unregistered"
        elif seen[key] != 1:
            status = "duplicate"
        elif status == "passed":
            if not isinstance(measurement, dict) or measurement.get("actual") in (None, "", [], {}):
                status = "empty_measurement"
            elif (str(measurement["actual"]) != case["expected"]
                  or measurement.get("passed", True) is not True
                  or measurement.get("status", "pass") not in ("pass", "passed", "通过")):
                status = "wrong_outcome"
        results.append({**case, **entry, "status": status})
    for missing in sorted(registry.keys() - seen.keys()):
        results.append({**registry[missing], "status": "missing", "result": {},
                        "elapsed_s": 0, "log": "pytest.log"})
    return results


def parse_junit(path, registered):
    observed = []
    for node in ET.parse(path).findall(".//testcase"):
        fields = {p.get("name"): p.get("value") for p in node.findall("properties/property")}
        key = node.get("name", "").partition("[")[2].rstrip("]")
        seconds = float(node.get("time", "0"))
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError("invalid_case_wall_time")
        issue = next((node.find(tag) for tag in ("failure", "error", "skipped") if node.find(tag) is not None), None)
        result = json.loads(fields.get("result_json", "{}"))
        status = "passed"
        if issue is not None:
            status = issue.tag
            result.update(exception=issue.get("message"))
        elif fields.get("case_id") != key:
            status = "id_mismatch"
        observed.append(dict(case_id=key, result=result, status=status, elapsed_s=seconds,
                             log=f"pytest.xml#{key}"))
    return reconcile(registered, observed)


def inventory_summary(rows):
    result = {}
    for group in ("original", "additional", "contract", "grouping", "projection", "governance_budget"):
        subset = [row for row in rows if group in (row["cohort"], row["layer"])]
        counts = Counter(row["status"] for row in subset)
        result[group] = {"passed": counts["passed"], "total": len(subset),
                         "errors": {key: val for key, val in counts.items() if key != "passed"},
                         "case_time_s": sum(row["elapsed_s"] for row in subset)}
    return result
