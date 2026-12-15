"""P2.1-B. Evaluate a locked schedule in order, preserving all trials under the controller."""
import csv
import hashlib
import json
import math
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

from .. import pilot as ctl
from ..p2_schema.gate_guard import GateError, fingerprint, path_record, SPEC_DIGEST, VERSION
from . import pilot_journal as journal

TASK = "p2_1b"
A_ID = "20261214T215458_10c9e08f"
B_ID = "20261213T225951_96890d9b"
PLAN = "Phase_2/configs/p2_1b_acceptance.csv"
CONFIG = "Phase_2/configs/pilot_36_seats.json"
CODE = "Phase_2/src/p2_geometry/pilot_geometry.py"
TEST = "Phase_2/tests/test_p2_1b_pilots.py"
STARS = (0, 4, 8, 12, 16, 20, 24, 28, 34)
ROLES = {"T": 12, "V": 6, "B": 6, "R": 12}
SCALES = {"S1": 12, "S2": 6, "S3": 6, "S4": 6, "S5": 6}
LIVE = ("geometry", "kinematics", "split", "render")
MAX_TRIALS = 20
# Only genuinely scale-dependent failures or a resolved duplicate may take another spacing.
RETRYABLE = {"tube_clearance_violation", "insufficient_pyramid_depth", "same_use_repeated_group",
             "split_cross_group", "upstream_duplicate"}


def require(value, code):
    if not value:
        raise GateError(code)


def read_table(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def registered(base):
    rows = read_table(base / PLAN)
    extra = base / "Phase_2/configs/p2_1b_review_acceptance.csv"
    if extra.exists():
        require(fingerprint(extra)["sha256"]=="C424BD3FB8E1FFC760CEE3F6202186866E32A85B4F4F7868C34F7C1F1A43543D",
                "c_review_plan_changed")
        rows += read_table(extra)
    elif base == ctl.ROOT:
        raise GateError("c_review_plan_missing")
    ids = {r["case_id"] for r in rows}
    prior = ctl.read_json(ctl.RUNS / "p2_1a" / B_ID / "registered_tests.json")
    original = {r["case_id"] for r in rows if r["cohort"] == "upstream"}
    require(len(ids) == len(rows) and all(all(r.values()) for r in rows), "c_registration")
    require(len(original) == 46 and original == {r["case_id"] for r in prior}, "b_regression_denominator")
    return rows


def _rejection_witness(row, code):
    """A diagnostic string is never evidence that a new spacing is allowed."""
    if row.get("decision_source") == "geometry":
        if code == "tube_clearance_violation":
            margin = row.get("min_clearance_margin_m")
            a, b = row.get("min_margin_member_a"), row.get("min_margin_member_b")
            return (type(margin) in (float, int) and math.isfinite(margin) and margin <= 0
                    and all(isinstance(v, str) and v.strip() for v in (a, b)) and a != b)
        if code == "insufficient_pyramid_depth":
            depth = row.get("min_normal_depth_m")
            # Zero and negative depth cannot be fixed by positive scaling.
            return (type(depth) in (float, int) and math.isfinite(depth) and 0 < depth <= .001
                    and all(row.get(key) is not None for key in ("min_depth_i","min_depth_j","min_depth_face")))
    if row.get("decision_source") == "split":
        return (code in ("upstream_duplicate", "same_use_repeated_group", "split_cross_group")
                and row.get("split_decision") == code and row.get("closure_group_id")
                and row.get("collision_with") and row.get("quarantined_groups") == [])
    return False


def _disposition(seat, k, row, seen):
    if row.get("exception") or row.get("decision_source") == "exception":
        return "exception_no_retry"
    errors = row.get("errors")
    if type(row.get("accepted")) is not bool or not isinstance(errors, list):
        return "unverified_rejection"
    if row["accepted"]:
        return "accept" if not errors else "unverified_rejection"
    if not errors or not set(errors) <= RETRYABLE:
        return "deterministic_or_unresolved"
    if not all(_rejection_witness(row, code) for code in errors):
        return "unverified_rejection"
    # A template is a surface family. Cross-seat recurrences count even if the
    # two grids number their members differently. Reuse of one confirmed prior
    # group is a different fault from two unrelated resolved collisions.
    family = seat["family"] if isinstance(seat, dict) else "fixture"
    identifier = seat["seat_id"] if isinstance(seat, dict) else str(seat)
    for code in errors:
        collision = tuple(sorted(row.get("collision_with", ())))
        signature = family, code, collision
        prior = seen.setdefault(signature, identifier)
        if prior != identifier:
            row.update(repeated_defect=code, repeated_template=family, previous_defect_seat=prior)
            return "repeated_template_defect"
    return "attempt_limit" if k == MAX_TRIALS else "retry"


def schedule(seats, trial, *, run=None):
    """Publish a start before drawing, and a terminal verdict after storing each result."""
    events = journal.AttemptJournal(run) if run is not None else None
    completed = []
    seen = {}
    for seat in seats:
        for k in range(1, MAX_TRIALS + 1):
            if events:
                events.begin(seat, k)
            try:
                row = trial(seat, k)
            except Exception as exc:
                if events:
                    ctl.write(events.directory / "trial_exception.log", traceback.format_exc())
                row = journal.exception_row(exc)
            action = _disposition(seat, k, row, seen)
            row["disposition"] = action
            if action != "accept" and row.get("accepted") is not False:
                row.update(accepted=False, errors=[action] + row.get("errors", []), primary_reason=action)
            if events:
                events.finish(row)
            if action == "accept":
                completed.append(row)
                break
            if action != "retry":
                return completed, action
    return completed, "filled"


def check_seats(seats):
    require([s["index"] for s in seats] == list(range(36)) and
            all(s["seat_id"] == f"seat_{s['index']:02d}" and s["purpose"] == "dev_pilot" for s in seats),
            "seat_order_or_use")
    require(tuple(s["index"] for s in seats if s["star"]) == STARS, "star_identity")
    require(Counter(s["role"] for s in seats) == ROLES and
            Counter(s["scale"] for s in seats) == SCALES and
            sum(s["synthetic_boundary"] for s in seats) == 9, "seat_distribution")
    for name in ("F1", "C1", "C2"):
        block = [s for s in seats if s["family"] == name]
        require(Counter(s["scale"] for s in block) == {"S1":4, "S2":2, "S3":2, "S4":2, "S5":2},
                "family_scales")
        for size in ("small", "medium", "large"):
            group = [s for s in block if s["coarse"] == size]
            require([s["category"] for s in group] == ["regular", "aspect", "thickness", "boundary"]
                    and sum(s["star"] for s in group) == 1, "coarse_design")


def check_sources(origin):
    for key in ("parent_design_id", "project_id"):
        value = origin.get(key)
        require(isinstance(value, str) and value.strip() == value and value, "invalid_source_identity")


def shape(record, identifier):
    import numpy as np
    from ..p2_schema.dedup import Geometry
    src, g = record["l0"], record["l1"]
    check_sources(src)
    row = {node: i for i, node in enumerate(g["node_ids"])}
    edges = [[row[node] for node in bar["ends"]] for bar in g["members"]]
    return Geometry(identifier, np.asarray(g["xyz_m"], dtype=float), np.asarray(edges, dtype=int),
                    src["coordinate_quantum_m"], src["project_id"], src["parent_design_id"])


def audit_partition(groups, quarantine, uses):
    from ..p2_schema.dedup import validate_split
    upstream = {i: use for i, use in uses.items() if use in ("legacy", "card")}
    pilots = {i: use for i, use in uses.items() if i not in upstream}
    historic = {groups[i] for i in upstream if uses[i] == "legacy"}
    cards = {groups[i] for i in upstream if uses[i] == "card"}
    selected = {i: groups[i] for i in pilots}
    if quarantine:
        return "split_quarantined_group"
    if historic & cards or len(historic) != 3 or len(cards) != 1:
        return "upstream_partition"
    if set(selected.values()) & (historic | cards):
        return "upstream_duplicate"
    try:
        validate_split(groups, quarantine, uses)
        validate_split(selected, quarantine, pilots, require_unique=True)
    except ValueError as error:
        return str(error)
    return "accepted"


class Partition:
    def __init__(self):
        self.shapes, self.cache, self.pairs, self.uses, self.ids = [], [], [], {}, {}

    def candidate(self, item, geometry_id, use, commit=True):
        from ..p2_schema.dedup import shape_index, compare, close_groups
        index = shape_index(item)
        comparisons = [compare(s, item, shapes=(c, index)) for s, c in zip(self.shapes, self.cache, strict=True)]
        uses = self.uses | {item.identifier: use}
        groups, quarantine = close_groups(self.shapes + [item], self.pairs + comparisons)
        outcome = "accepted" if use in ("legacy", "card") else audit_partition(groups, quarantine, uses)
        if any(x["decision"] == "topology_error" for x in comparisons):
            outcome = "topology_error"
        if commit and outcome == "accepted":
            self.shapes.append(item)
            self.cache.append(index)
            self.pairs.extend(comparisons)
            self.uses = uses
            self.ids[item.identifier] = geometry_id
        return outcome, comparisons, groups, quarantine

    def initial(self):
        from .run_p2_1a import same_group
        prior = ctl.RUNS / "p2_0" / A_ID
        archived = ctl.read_json(prior / "schema/legacy_records.json")
        cards = [ctl.read_json(ctl.RUNS / "p2_1a" / B_ID / f"cards/{name}/geometry.json")
                 for name in ("F1", "C1", "C2")]
        same_group(cards)
        require(len(archived) == 6, "historical_record_count")
        for i, record in enumerate(archived + cards):
            historical = i < 6
            identifier = record["l0"]["source_id"] if historical else "card_" + record["name"]
            outcome, _, groups, quarantine = self.candidate(
                shape(record, identifier), record["l1"]["geometry_id"], "legacy" if historical else "card")
            require(outcome == "accepted" and not quarantine, "upstream_comparison_unresolved")
        require(len(self.pairs) == 36 and audit_partition(groups, quarantine, self.uses) == "accepted",
                "upstream_cross_group")
        require(all(groups[archived[i]["l0"]["source_id"]] == groups[archived[i+1]["l0"]["source_id"]]
                    for i in (0,2,4)), "upstream_legacy_pair_changed")
        return groups

    def export(self, run):
        from ..p2_schema.dedup import close_groups
        groups, quarantine = close_groups(self.shapes, self.pairs)
        verdict = audit_partition(groups, quarantine, self.uses)
        table = [{"identifier": g.identifier, "geometry_id": self.ids[g.identifier],
                  "use": self.uses[g.identifier], "project_id": g.project, "parent_design_id": g.parent,
                  "closure_group_id": groups[g.identifier], "quarantined": groups[g.identifier] in quarantine}
                 for g in self.shapes]
        ctl.table(run / "split_audit.csv", table)
        ctl.table(run / "pair_checks.csv", self.pairs)
        use_groups = {use: sorted({r["closure_group_id"] for r in table if r["use"] == use})
                      for use in ("legacy", "card", *ROLES)}
        intersections = [{"left": a, "right": b, "common_groups": sorted(set(use_groups[a]) & set(use_groups[b]))}
                         for pos,a in enumerate(use_groups) for b in list(use_groups)[pos+1:]]
        ctl.table(run / "split_intersections.csv", intersections)
        total = len(table)
        result = dict(verdict=verdict, records=total, pairs=len(self.pairs), expected_pairs=total*(total-1)//2,
                      groups=len(set(groups.values())), quarantined=len(quarantine),
                      pilot_groups=len({groups[key] for key,use in self.uses.items() if use in ROLES}),
                      use_groups=use_groups, decisions=dict(Counter(p["decision"] for p in self.pairs)),
                      overlaps=sum(bool(r["common_groups"]) for r in intersections))
        ctl.dumped(run / "closure.json", result)
        return groups, result


class Streams:
    def __init__(self):
        self.rows = {}
        self.hashes = set()
        self.keys = {(22,p,i,k) for p in (1,3,9) for i in range(36)
                     for k in range(1,21 if p==1 else 2)}
        require(len(self.keys) == 792, "random_key_plan")

    def get(self, purpose, seat, k=1):
        import numpy as np
        key = (22, purpose, seat["index"], k)
        require(key in self.keys, "random_key_out_of_plan")
        seed = np.random.SeedSequence(20261213, spawn_key=key)
        rng = np.random.Generator(np.random.PCG64(seed))
        sha = hashlib.sha256(json.dumps(rng.bit_generator.state, sort_keys=True,
                                       separators=(",", ":")).encode("ascii")).hexdigest()
        if key in self.rows:
            require(purpose in (3,9) and sha == self.rows[key]["initial_sha256"], "duplicate_random_key")
            self.rows[key]["draws"] += 1
        else:
            require(sha not in self.hashes, "random_state_collision")
            self.hashes.add(sha)
            self.rows[key] = dict(entropy=20261213, key=list(key), generator="PCG64",
                                  purpose={1:"spacing",3:"local_node",9:"spectrum"}[purpose],
                                  seed_words=seed.generate_state(4).tolist(), initial_sha256=sha, draws=1)
        return rng


def plain(data):
    import numpy as np
    if isinstance(data, (np.generic,np.ndarray)):
        return plain(data.tolist())
    if isinstance(data, (list,tuple)):
        return [plain(x) for x in data]
    if isinstance(data,dict):
        return {str(k):plain(v) for k,v in data.items()}
    if isinstance(data,float) and not math.isfinite(data):
        raise ValueError("non_finite_measurement")
    return data


def geometry_export(directory, record):
    """ID join, then read back both independent flat files before admitting a candidate."""
    g = record["l1"]
    positions = dict(zip(g["node_ids"],g["xyz_m"],strict=True))
    rows = [{**node, **dict(zip(("x_m","y_m","z_m"),positions[node["id"]],strict=True))}
            for node in record["node_grid"]]
    ctl.table(directory / "nodes.csv", rows)
    ctl.table(directory / "members.csv", g["members"])
    saved = read_table(directory / "nodes.csv")
    require(len(saved) == len(positions) and {r["id"] for r in saved} == positions.keys()
            and all([float(r[k]) for k in ("x_m","y_m","z_m")] == positions[r["id"]] for r in saved),
            "node_table_roundtrip")
    saved = read_table(directory / "members.csv")
    require(len(saved) == len(g["members"]) and
            all(s["id"] == t["id"] and json.loads(s["ends"]) == t["ends"] and s["role"] == t["role"]
                for s,t in zip(saved,g["members"],strict=True)), "member_table_roundtrip")


def count_trials(rows, seats):
    first = [r for r in rows if r["attempt"] == 1]
    accepted = [r for r in rows if r["accepted"]]
    rejected = [r for r in rows if not r["accepted"]]
    attempted = {r["seat_id"] for r in rows}
    return dict(attempts=len(rows), first_attempted=len(first), first_pass=sum(r["accepted"] for r in first),
                accepted=len(accepted), rejected=len(rejected),
                rejection_reasons=dict(Counter(r["primary_reason"] for r in rejected)),
                companion_errors=dict(Counter(err for r in rejected for err in r["errors"][1:])),
                not_drawn=[s["seat_id"] for s in seats if s["seat_id"] not in attempted],
                scales=dict(Counter(r["actual_scale"] for r in accepted)), roles=dict(Counter(r["role"] for r in accepted)),
                stars=sum(r["star"] for r in accepted), synthetic=sum(r["synthetic_boundary"] for r in accepted),
                unfilled=[s["seat_id"] for s in seats if s["seat_id"] not in {r["seat_id"] for r in accepted}],
                times_s={step:sum(r.get(step+"_s",0) for r in rows) for step in LIVE})


def worker():
    """Receive the reserved attempt via a parent pipe, never infer a new run from the directory."""
    from . import pilot_geometry as geom, pilot_kinematics as kin, pilot_atlas as atlas
    from ..p2_schema.schema import validate_record, roundtrip
    import psutil
    from PIL import Image
    import warnings
    warnings.filterwarnings("error", category=RuntimeWarning)
    request = json.loads(sys.stdin.readline())
    run = ctl.RUNS / TASK / ctl.new_id(request["id"])
    auth = ctl.read_json(run / "authority.json")
    require(request["authorization"] == fingerprint(run / "authority.json")["sha256"] and
            request["tests"] == fingerprint(run / "test_inventory.csv")["sha256"] and
            auth["task"] == TASK and not (run / "gate_pending.json").exists(), "worker_request")
    book = ctl.read_json(ctl.RUNS / "_budget/budget_ledger.json")
    require(run.name in book["pending"], "worker_no_reservation")
    snapshot = run / "snapshot"
    seats = ctl.read_json(snapshot / CONFIG)["seats"]
    check_seats(seats)
    cfg_hash = fingerprint(snapshot / CONFIG)["sha256"]
    code_hash = fingerprint(snapshot / CODE)["sha256"]
    stream = Streams()
    ctl.dumped(run / "random_plan.json", {"keys":sorted(stream.keys), "entropy":20261213,
        "common_controls":"Within one seat the spectral initial vector is shared by SA/LA and any retries. "
                          "The local-node index is fixed across retries. Only purpose 1 uses k > 1."})
    closure = Partition()
    start = time.monotonic()
    ids = closure.initial()
    ctl.dumped(run / "upstream_closure.json", {"groups":ids, "pairs":closure.pairs})
    upstream_time = time.monotonic()-start
    print("upstream closure: 9 inputs, 4 components, 36 comparisons",flush=True)

    def evaluate(seat, k):
        i = seat["index"]
        candidate = f"{seat['seat_id']}_k{k:02d}"
        directory = run / "geometries" / candidate
        tick = time.monotonic()
        row = dict(**seat, candidate=candidate, attempt=k, key=[22,1,i,k], accepted=False,
                   primary_reason="", errors=[], geometry_ok=False, kinematics_ok=False, split_ok=False)
        record = None
        try:
            u = float(stream.get(1,seat,k).random())
            a = 2.6 + .6*u
            lx, ly = a*seat["m"], a*seat["n"]
            lengths = {"a":a,"B":ly,"D":math.hypot(lx,ly),None:0.0}
            row.update(U=u, a_m=a, a_hex=a.hex(), Lx_m=lx, Ly_m=ly, D_m=lengths["D"],
                       h_m=seat["h_ratio"]*lengths[seat["h_reference"]],
                       f_m=seat["f_ratio"]*lengths[seat["f_reference"]])
            journal.publish_json(directory / "input.json", row)
            record = plain(geom.generate(seat, a, cfg_hash.lower(), code_hash.lower()))
            path = directory / "geometry.json"
            ctl.dumped(path,record)
            record = ctl.read_json(path)
            g = record["l1"]
            row.update(geometry_id=g["geometry_id"], parent_design_id=record["l0"]["parent_design_id"],
                       project_id=record["l0"]["project_id"], geometry_path=path.relative_to(run).as_posix(),
                       geometry_sha256=fingerprint(path)["sha256"])
            result = plain(geom.validate(record, seat, a))
            row.update(result["summary"])
            row["errors"].extend(result["errors"])
            row["decision_source"] = "geometry"
            ctl.dumped(directory / "geometry_check.json", {key:v for key,v in result.items() if key!="cells"})
            ctl.table(directory / "cells.csv",result["cells"],None if result["cells"] else ("i","j","face"))
            if result["passed"]:
                require(len(result["cells"]) == 2*seat["m"]*seat["n"], "cell_denominator")
                require(row["actual_scale"] == row["scale"] and row["members"] == 8*seat["m"]*seat["n"],
                        "member_bin_mismatch")
                require(record["l0"]["purpose"] == "dev_pilot", "not_development_use")
                require(record["l0"]["generator_config_sha256"].upper() == cfg_hash and
                        record["l0"]["generator_code_sha256"].upper() == code_hash, "stale_generator_signature")
                validate_record(record,"geometry_only")
                geometry_export(directory,record)
                row.update(roundtrip(record))
                row["geometry_ok"] = True
            require(result["passed"] == (not row["errors"]), "geometry_verdict_inconsistent")
            row["geometry_s"] = time.monotonic()-tick
            if row["geometry_ok"]:
                start_kin = time.monotonic()
                sparse = seat["scale"] in ("S3","S4","S5")
                rng = stream.get(9,seat) if sparse else None
                outcome = plain(kin.validate(record,seat,rng))
                ctl.dumped(directory / "kinematics.json",outcome)
                row.update(outcome["summary"])
                row["errors"].extend(outcome["errors"])
                row["decision_source"] = "kinematics"
                require(outcome["passed"] == (not outcome["errors"]), "stiffness_verdict_inconsistent")
                row.update(kinematics_ok=outcome["passed"],kinematics_s=time.monotonic()-start_kin)
                if outcome["passed"]:
                    start_split = time.monotonic()
                    verdict, comparisons, groups, isolated = closure.candidate(
                        shape(record,candidate),g["geometry_id"],seat["role"])
                    ctl.dumped(directory / "comparisons.json",{"pairs": comparisons,"decision":verdict,
                               "closure_group_id":groups[candidate],"quarantine":sorted(isolated)})
                    row.update(split_ok=verdict=="accepted", split_s=time.monotonic()-start_split,
                               closure_group_id=groups[candidate], pair_count=len(comparisons),
                               decision_source="split", split_decision=verdict,
                               collision_with=sorted(x for x,gid in groups.items()
                                                     if x!=candidate and gid==groups[candidate]),
                               quarantined_groups=sorted(isolated))
                    if verdict!="accepted":
                        row["errors"].append(verdict)
            row["accepted"] = not row["errors"]
        except Exception as exc:
            ctl.write(directory / "raw_exception.log",traceback.format_exc())
            row.update(journal.exception_row(exc, row["errors"]))
            if not row["geometry_ok"]:
                record = None
        row["primary_reason"] = "accepted" if row["accepted"] else row["errors"][0]
        start_render = time.monotonic()
        try:
            info = plain(atlas.render(run,candidate,seat,record,row,stream.get(3,seat)))
            png = run / info["png"]
            require(png.resolve().is_relative_to((run / "atlas").resolve()) and
                    fingerprint(png)["sha256"] == info["png_sha256"], "atlas_file_hash")
            with Image.open(png) as image:
                image.verify()
            row.update(info)
        except Exception as exc:
            ctl.write(directory / "render_exception.log",traceback.format_exc())
            row.update(journal.exception_row(exc, row["errors"], "atlas_export_error"))
        row.update(render_s=time.monotonic()-start_render, wall_s=time.monotonic()-tick,
                   process_peak_bytes=psutil.Process().memory_info().peak_wset)
        row = plain(row)
        print(candidate, row["primary_reason"], "kappa", row.get("kappa"), "min angle",row.get("min_angle_deg"),
              "time",round(row["wall_s"],3),flush=True)
        return row

    selected, end = schedule(seats,evaluate,run=run)
    rows = journal.committed_rows(run)
    require(selected == [row for row in rows if row["accepted"]], "accepted_journal_mismatch")
    groups, split = closure.export(run)
    journal.publish_table(run / "rejection_ledger.csv",rows)
    ctl.table(run / "geometry_checks.csv",rows)
    ctl.table(run / "pilot_manifest.csv",selected,None if selected else ("seat_id","candidate"))
    ctl.table(run / "spectra.csv",[{k:r.get(k) for k in
              ("seat_id","candidate","matrix_id","method","fixed_dofs","free_dofs","stiffness_symmetry_rel",
               "lambda_min_n_per_m","lambda_max_n_per_m","lambda_min_over_max","kappa","lambda_min_residual",
               "lambda_max_residual","max_eigen_residual","spectral_status","spectrum_review_required")} for r in rows])
    journal.publish_json(run / "random_streams.json",list(stream.rows.values()))
    counts = count_trials(rows,seats)
    counts.update(completion=end, upstream_wall_s=upstream_time, partition=split,
                  geometry_pass=sum(r["geometry_ok"] for r in rows),
                  kinematics_pass=sum(r["kinematics_ok"] for r in rows),
                  atlas_count=sum("png" in r for r in rows), spectrum_review=sum(bool(r.get("spectrum_review_required")) for r in rows),
                  peak_rss_bytes=max(r["process_peak_bytes"] for r in rows))
    for field, fn in (("min_angle_deg",min),("min_normal_depth_m",min),("min_vertical_depth_m",min),
                    ("min_clearance_margin_m",min),("members",max),("nodes",max),("kappa",max),
                    ("max_coordinate_error_rel",max),("max_coordinate_error_m",max),
                    ("max_abs_coordinate_diff_m",max),("max_eigen_residual",max),
                    ("stiffness_symmetry_rel",max),("lambda_min_over_max",min)):
        if selected:
            extreme = fn(selected,key=lambda r:r[field])
            counts[field] = extreme[field]
            counts[field+"_seat"] = extreme["seat_id"]
    for field in ("nodes","members","angle_pairs","clearance_pairs","at_or_below_45_deg_pairs"):
        counts["total_"+field] = sum(r.get(field,0) for r in selected)
    counts["total_faces"] = sum(2*r["m"]*r["n"] for r in selected)
    journal.publish_json(run / "sampling_counts.json",counts)
    if end=="filled":
        require(len(selected)==36 and counts["scales"]==SCALES and counts["roles"]==ROLES and
                counts["stars"]==9 and counts["synthetic"]==9 and counts["attempts"]==36+counts["rejected"],
                "sampling_denominator")
        require(split["pilot_groups"]==36 and split["groups"]==40 and split["records"]==45 and
                split["pairs"]==990 and not split["quarantined"] and not split["overlaps"] and
                split["verdict"]=="accepted" and all(groups[r["candidate"]]==r["closure_group_id"] for r in selected),
                "closure_denominator")
    if all("png" in r for r in rows):
        atlas.finish(run,rows)
    if end!="filled":
        raise GateError(end + " " + rows[-1]["candidate"]+" "+rows[-1]["primary_reason"])
    from .pilot_review import packet
    packet(run,rows)
    print("pilot sample checks complete; awaiting human review",flush=True)
