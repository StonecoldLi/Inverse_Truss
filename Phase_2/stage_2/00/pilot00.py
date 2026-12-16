"""Read-only pilot adapter. The four learning partitions contain only C06 H/M."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import csv
import io
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from Phase_2.src.p2_sanity import dataset as ds
from Phase_2.src.p2_sanity.data_checks import Archive, _keys
from Phase_2.src.p2_sanity.dataset import D, REV, DIST, need
from Phase_2.src.p2_schema import schema
from Phase_2.src.p2_apdl import plan, contracts
from Phase_2.src.p2_mechanics.loads import BASIS

CFG = json.loads((HERE / "config.json").read_bytes())
RUNS = D.parents[1]
MOTHER, E = (RUNS / CFG[k] for k in ("mother", "E"))
need((D, REV) == (RUNS / CFG["D"], RUNS / CFG["D_prime"]), "pilot_version")
GATE = json.loads(ds._frozen_bytes(E / "gate.json", CFG["E_gate_sha256"]))
need(GATE["parent"] == REV.name and GATE["run_id"] == E.name, "E_parent")


def evidence(name):
    return ds._frozen_bytes(E / name, GATE["sealed_sha256"][name])


def rows(buf):
    return csv.DictReader(io.StringIO(buf.decode("utf-8-sig")))


def mothers():
    raw = ds._frozen_bytes(MOTHER / "pilot_manifest.csv", CFG["manifest_sha256"])
    data = list(rows(raw))
    for field in ("closure_group_id", "parent_design_id", "geometry_id", "project_id"):
        schema.validate_split([dict(group_id=r[field], use=r["role"]) for r in data],
                              require_unique=True)
    need(Counter(r["role"] for r in data) == CFG["parents"], "split_counts")
    return _keys("mother", data, lambda r: r["seat_id"], [f"seat_{i:02d}" for i in range(36)])


def check_roster(provenance, expected):
    index = _keys("E_C06", provenance, lambda r: r["tag"], expected)
    for t, r in index.items():
        need(r["passed"] == "True" and (r["seat"], r["role"]) == expected[t], "E_status_or_split:" + t)
    return index


class Pilot:
    """Metadata join at construction. Load numerical arrays only for the chosen role."""
    def __init__(self, role):
        need(role in CFG["parents"], "unknown_role")
        self.role = role
        self.arc = a = Archive()
        self.parents = mothers()
        source = a.obj(D / "input_plan.json")
        self.sources = _keys("D_parents", source["rows"], lambda r: r["seat_id"], self.parents)
        for seat, p in self.parents.items():
            s = self.sources[seat]
            need(p["accepted"] == p["split_ok"] == "True" and s["run_id"] == MOTHER.name
                 and all(s[f] == p[f] for f in ("role", "candidate", "geometry_id", "geometry_sha256",
                          "project_id", "parent_design_id", "closure_group_id", "use")), "mother_D:" + seat)
            spec = source["seats"][int(p["index"])]
            need(all(spec[k] == p[k] for k in ("seat_id", "family", "role", "scale")), "seat:" + seat)

        core = a.table(D / "damaged_pairs_manifest.csv")
        self.anchors = _keys("anchor", a.table(D / "anchor_manifest.csv"), lambda r: r["mode"], "MAG")
        groups = ds._splits(source, core, self.anchors["M"])
        for r in core + list(self.anchors.values()):
            s = self.sources[r["seat_id"]]
            need(r["passed"] == "True" and r["combination"] == "C06" and float(r["d"]) == .25
                 and r["parent_group"] == s["closure_group_id"] and r["role"] == s["role"]
                 and r["geometry"] == s["geometry_id"] and r["config"] == s["config"], "pair_binding")
            if r["mode"] == "M":
                need(r["member_id"] == s["core"][ds.CHORDS.index(r["member_role"])], "core_member")
        self.pairs = groups[role]
        self.allowed = json.loads(evidence(f"data_{role}.json"))
        need(self.allowed["purpose"] == role and self.allowed["source_run"] == REV.name
             and self.allowed["pairs"] == self.pairs
             and set(self.allowed["allowed"]) == ds._tags(self.pairs), "E_plan:" + role)
        expected = {p[k]: (p["seat_id"], p["role"]) for p in ds.core_pairs(groups)
                    for k in ("healthy", "damaged")}
        self.provenance = check_roster(list(rows(evidence("data_provenance.csv"))), expected)
        # Preserve the frozen pair order (upper, lower, web) within a seat.
        self.tags = tuple(dict.fromkeys(p[k] for p in self.pairs for k in ("healthy", "damaged")))
        self.direct = {}
        for r in a.table(D / "direct_manifest.csv"):
            if r["case_id"] == "OOD":
                continue
            k = (r["tag"], r["case_id"])
            need(k not in self.direct, "duplicate_direct:" + str(k))
            self.direct[k] = r
        for r in core + list(self.anchors.values()):
            t = "s" + r["seat_id"][-2:]
            for side, tag in (("healthy", t + "_H"), ("damaged", f"{t}_{r['mode']}_{r['member_id']}_2500")):
                rec = self.direct[tag, "C06"]
                need(rec["key"] == r[side + "_key"] and rec["force_sha256"] == r[side + "_force_sha"],
                     "pair_source:" + tag)

    @lru_cache(maxsize=2)
    def _model(self, seat):
        p = self.parents[seat]
        need(p["role"] == self.role, "forbidden_parent:" + seat)
        path = "models/" + seat + ".json.gz"
        model = self.arc.obj(D / path)
        need(model == self.arc.obj(DIST / path), "model_revision:" + seat)
        geom = json.loads(ds._frozen_bytes(MOTHER / p["geometry_path"], p["geometry_sha256"]))
        # The sampling design was replaced with the final closure group in D.
        g = geom["l1"]
        need(g["group_id"] == p["parent_design_id"], "design_id:" + seat)
        g.update(source_group_id=g["group_id"], group_id=p["closure_group_id"])
        n = model["nominal"]
        need(geom == model["geometry"] and g["geometry_id"] == n["geometry_id"] == p["geometry_id"]
             and n["mech_config_id"] == self.sources[seat]["config"], "geometry_binding:" + seat)
        return model

    def _authorize(self, tag, case):
        need(tag in self.tags, "forbidden_state:" + tag)
        need(case == "C06" or (tag.endswith("_H") and case in BASIS), "forbidden_load:" + case)

    def _payload(self, tag, kind):
        path = DIST / "c06/payload" / tag / (kind + ".npz")
        pin = self.arc.pin(path)
        field = "input_sha256" if kind == "inputs" else "target_sha256"
        need(self.allowed["allowed"][tag][kind] == pin == self.provenance[tag][field],
             "payload_source:" + tag)
        return ds._arrays(self.arc.get(path), kind)

    def loads(self, tag):
        """D′ in-distribution force components, ordered bases and combination coefficients."""
        self._authorize(tag, "C06")
        return self.arc.obj(DIST / "states" / tag / "l3.json.gz")

    def inputs(self, tag, case="C06"):
        """Nominal SI inputs and damage vector. Force includes supported DOFs."""
        self._authorize(tag, case)
        x = self._payload(tag, "inputs")
        if case != "C06":
            basis, = [b for b in self.loads(tag)["bases"] if b["id"] == case]
            x["actual_force_N"] = np.asarray(basis["actual_force_N"])
        return x

    def targets(self, tag, case="C06"):
        """Separate from inputs. u is free, N is in original bar order, R is constrained."""
        self._authorize(tag, case)
        x = self.inputs(tag, case)
        mask = x["supports"].ravel()
        with np.load(io.BytesIO(self.arc.get(DIST / "states" / tag / "responses.npz")),
                     allow_pickle=False) as z:
            need(np.array_equal(z[case + "_F"], x["actual_force_N"].ravel()), "force:" + tag)
            y = dict(u=z[case + "_u"][~mask], N=z[case + "_N"], R=z[case + "_R"][mask])
        if case == "C06":
            ds._exact({q: y[q] for q in ("u", "N")}, self._payload(tag, "targets"))
        need(all(np.isfinite(v).all() for v in y.values()), "nonfinite:" + tag)
        return y

    def ids(self, tag):
        self._authorize(tag, "C06")
        n = self._model(self.provenance[tag]["seat"])["nominal"]
        return tuple(n["node_ids"]), tuple(n["member_ids"])

    def audit(self, tag, anchor=False):
        """Join original D direct solution, D′ channels and E provenance, one state at a time."""
        if anchor:
            need(self.role == "T" and tag in ("s00_A_1_2500", "s00_G_1_2500"), "anchor_scope")
        else:
            self._authorize(tag, "C06")
        a = self.arc
        seat = "seat_" + tag[1:3]
        p, model = self.parents[seat], self._model(seat)
        n = model["nominal"]
        mode = tag[4]
        member = None if mode == "H" else tag.split("_")[2]
        d = 0. if not member else .25
        state = plan.state(n["mech_config_id"], mode, member, d)
        path = DIST / "states" / tag
        orig = D / "states" / tag
        need(state == a.obj(orig / "state.json") == a.obj(path / "state.json"), "state:" + tag)
        raw = a.get(orig / "responses.npz")
        pin = ds.digest(raw)
        need(pin == ds.digest(a.get(path / "responses.npz")), "direct_revision:" + tag)
        l3, l4 = (a.obj(path / k) for k in ("l3.json.gz", "l4.json.gz"))
        need(l3["node_order"] == n["node_ids"] and l3["state_id"] == state["state_id"]
             and l3["geometry_id"] == n["geometry_id"] and l3["mech_config_id"] == n["mech_config_id"]
             and l3["load_set_id"] == l4["load_set_id"] and
             l4["audit"] == dict(N_convention="tension_positive", R_convention="support_on_structure"),
             "load_binding:" + tag)
        need(tuple(b["id"] for b in l3["bases"]) == BASIS and l3["combos"][5]["id"] == "C06"
             and l3["combos"][5]["coefficients"] == CFG["C06"], "C06_order:" + tag)
        checks = a.obj(path / "checks.json")
        label, = [r for r in l4["labels"] if r["case_id"] == "C06"]
        rec = self.direct[tag, "C06"]
        need((rec["parent"], rec["seat"], rec["role"]) == (p["closure_group_id"], seat, self.role),
             "direct_parent:" + tag)
        expected = plan.key(n["geometry_id"], n["mech_config_id"], state, "C06")
        binding = dict(path=f"states/{tag}/responses.npz", sha256=pin.lower())
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            fp = contracts.check_case(label, rec, n, z, expected, checks["C06"], binding)
            need(fp == l3["direct_C06_actual"], "direct_C06:" + tag)
            if not anchor:
                r = self.provenance[tag]
                need(r["source_sha256"] == pin and r["source_key"] == rec["key"]
                     and all(r[k] == v for k, v in fp.items()), "E_source:" + tag)
                x, y = ds._physical(model, state, z)
                ds._exact(self.inputs(tag), x)
                labels = self.targets(tag)
                ds._exact(labels, y | {"R": z["C06_R"][x["supports"].ravel()]})
            size = {ch["name"]: len(ch["index"]) for ch in label["channels"]}
            need((size["u"], size["N"], size["R"]) == tuple(int(p[k]) for k in
                 ("free_dofs", "members", "fixed_dofs")), "channel_size:" + tag)
        return dict(tag=tag, role=self.role, seat=seat, parent=rec["parent"], family=p["family"],
                    scale=p["scale"], mode=mode, member_id=member or "", d=d, case="C06",
                    nodes=p["nodes"], free=size["u"], bars=size["N"], fixed=size["R"],
                    state_id=state["state_id"], force_sha256=fp["force_sha256"], verified=True)
