"""Purpose-scoped access to immutable, independently checked C06 payloads.

Only freeze() is run by the isolated CPU preflight. Training and scoring
workers receive a digest of their own manifest, never the global index.
"""
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import re

import numpy as np

from .. import pilot as ctl


D = ctl.RUNS / "p2_2a/20261215T011228_bfe6c3d8"
REV = D.parent / "20261215T122526_dc46acdd"
DIST = REV / "contracts/in_dist"
PURPOSES = ("single", "T", "V", "B", "R", "profile", "audit")
IMP = ("E_Pa", "nu", "density_kg_m3", "outer_diameter_m", "wall_m", "area_m2")
INPUTS = frozenset((*IMP, "xyz_m", "connectivity", "member_role", "supports",
                    "continuous_damage", "actual_force_N"))
TARGETS = frozenset(("u","N"))
CHORDS = ("upper_chord", "lower_chord", "web")


def need(flag, code):
    if not flag:
        raise ValueError(code)


def digest(payload):
    return hashlib.sha256(payload).hexdigest().upper()


def _frozen_bytes(path, pin):
    ctl.check_path(path)
    need(isinstance(pin,str) and re.fullmatch("[A-F0-9]{64}",pin), "missing_allowlist_pin")
    buf = path.read_bytes()
    need(digest(buf)==pin, "pinned_digest:"+path.name)
    return buf


def _arrays(buf, kind):
    wanted = INPUTS if kind=="inputs" else TARGETS
    with np.load(io.BytesIO(buf), allow_pickle=False) as f:
        need(len(f.files)==len(wanted) and set(f.files)==wanted, "payload_fields")
        out={k:f[k] for k in sorted(f.files)}
    for k, v in out.items():
        want = np.bool_ if k=="supports" else np.int64 if k in ("connectivity","member_role") else np.float64
        need(v.dtype==want and v.size and np.isfinite(v).all(), "payload_dtype:"+k)
    return out


def _authorize(purpose, tag, kind, entries, inputs_seen):
    need(purpose in PURPOSES and kind in ("inputs","targets"), "invalid_capability")
    need(tag in entries and isinstance(tag,str) and re.fullmatch(r"s[0-9]{2}_(H|M_[0-9]+_2500)",tag),
         "forbidden_state")
    need(kind in entries[tag] and not (purpose=="audit" and kind=="targets"), "forbidden_target")
    if kind=="targets" and purpose in ("V","B","R","profile"):
        need(tag in inputs_seen, "target_before_input")


class Dataset:
    """No discovery or caller-selected paths. Resolve each tag within one manifest."""
    def __init__(self, run, purpose):
        need(purpose in PURPOSES, "invalid_purpose")
        self.log=[]
        self._purpose=purpose
        self._seen=set()
        self._predicted=set()
        p=Path(run)/("data_"+purpose+".json")
        pin=os.environ.get("SALLOW_"+purpose)
        content=json.loads(_frozen_bytes(p,pin))
        need(content["purpose"]==purpose and content["source_run"]==REV.name, "manifest_scope")
        self._entries=content["allowed"]
        self.pairs=content["pairs"]
        need(set(self._entries)==_tags(self.pairs), "manifest_coverage")
        if purpose=="profile":
            self.profile_pairs=self.pairs[:5]
            self.val_pairs=self.pairs[5:]
        self._record("", "manifest", p, pin)

    def _record(self, tag, kind, path, pin, allowed=True):
        self.log.append(dict(purpose=self._purpose, tag=tag, kind=kind,
                             path=path.resolve().relative_to(ctl.ROOT).as_posix() if path else "",
                             sha256=pin, allowed=allowed))

    def _get(self, tag, kind):
        try:
            _authorize(self._purpose,tag,kind,self._entries,self._seen)
            if kind=="targets" and self._purpose in ("V","B","R"):
                need(tag in self._predicted,"target_before_prediction")
                self._predicted.remove(tag)
            path=DIST/"c06/payload"/tag/(kind+".npz")
            pin=self._entries[tag][kind]
            arrays=_arrays(_frozen_bytes(path,pin),kind)
        except Exception:
            self._record(tag,kind,None,"",False)
            raise
        self._record(tag,kind,path,pin)
        if kind=="inputs":
            self._seen.add(tag)
        return arrays

    def inputs(self,tag):
        return self._get(tag,"inputs")

    def predicted(self,tags):
        if self._purpose in ("V","B","R"):
            tags=tuple(tags)
            need(bool(tags) and set(tags)<=self._seen,"prediction_before_input")
            need(len(set(tags))==len(tags) and not self._predicted,"unfinished_prediction")
            self._predicted.update(tags)

    def targets(self,tag):
        return self._get(tag,"targets")


def _tags(pairs):
    return {p[side] for p in pairs for side in ("healthy","damaged")}


def _pair(row,seat):
    i=seat["index"]
    member=row["member_id"]
    return dict(parent=row["parent_group"], healthy=f"s{i:02d}_H", damaged=f"s{i:02d}_M_{member}_2500",
                member_id=member,member_role=row["member_role"],seat_id=seat["seat_id"],
                scale=seat["scale"],role=seat["role"])


def anchor_pair(pair):
    need(pair["seat_id"]=="seat_00" and pair["healthy"]=="s00_H" and
         pair["damaged"]==f"s00_M_{pair['member_id']}_2500" and pair["role"]=="T" and
         pair["member_role"] in CHORDS, "single_anchor_key")
    return pair


def audit_pairs(pairs):
    # Manifest slots have different purposes even when an anchor is also core.
    need(len(pairs)==22, "audit_shape")
    validation,anchor,regression=pairs[:18],anchor_pair(pairs[18]),pairs[19:]
    need(all(p["role"]=="V" for p in validation) and
         len({p["damaged"] for p in validation})==18,"audit_validation")
    need([p["seat_id"] for p in regression]==["seat_00","seat_13","seat_24"] and
         all(p["role"]=="T" and p["member_role"]=="upper_chord" for p in regression),
         "audit_regression")
    return validation,anchor,regression


def _splits(source, core, single):
    """Single is taken from its own anchor manifest even on a core miss."""
    seats={r["seat_id"]:r for r in source["seats"]}
    pairs=sorted((_pair(r,seats[r["seat_id"]]) for r in core),
                 key=lambda p:(p["seat_id"],CHORDS.index(p["member_role"])))
    groups={role:[p for p in pairs if p["role"]==role] for role in "TVBR"}
    need(len(pairs)==len({p["damaged"] for p in pairs})==108 and
         len({p["parent"] for p in pairs})==36 and len(_tags(pairs))==144,"pair_coverage")
    for role, n in zip("TVBR",(12,6,6,12)):
        rows=groups[role]
        need(len(rows)==3*n and len(_tags(rows))==4*n and len({p["parent"] for p in rows})==n
             and all(Counter(p["member_role"] for p in rows if p["parent"]==parent)==Counter(CHORDS)
                     for parent in {p["parent"] for p in rows}),"role_pairs:"+role)
    groups["single"]=[_pair(single,seats["seat_00"])]
    uppers=[p for p in pairs if p["member_role"]=="upper_chord"]
    groups["profile"]=[next(p for p in uppers if p["scale"]==f"S{i}") for i in range(1,6)]+groups["V"]
    groups["audit"]=groups["V"]+groups["single"]+[p for p in uppers if p["seat_id"] in
                                                  ("seat_00","seat_13","seat_24")]
    audit_pairs(groups["audit"])
    return groups


def _physical(model, st, raw):
    """Build inputs independently from original geometry, nominal SI arrays and state."""
    g=model["geometry"]
    nominal=model["nominal"]
    geometry=g["l1"]
    node_ids=geometry["node_ids"]
    indices={node:i for i,node in enumerate(node_ids)}
    members=geometry["members"]
    need(node_ids==nominal["node_ids"] and [e["id"] for e in members]==nominal["member_ids"], "nominal_order")
    upper={n["id"] for n in g["node_grid"] if n["layer"]=="upper"}
    # Role is inferred by endpoint layers, rather than transferring a code from the label silo.
    codes=np.array([{2:0,0:1,1:2}[sum(k in upper for k in e["ends"])] for e in members],dtype=np.int64)
    need([CHORDS[k] for k in codes]==[e["role"] for e in members], "physical_role")
    lock={(s["node_id"],a) for s in g["supports"] for a in s["dofs"]}
    constrained=np.array([[(node,a) in lock for a in "XYZ"] for node in node_ids],dtype=bool)
    need(lock=={(c["node_id"],c["axis"]) for c in nominal["supports"]}, "physical_support")
    d_by_id={v["member_id"]:v["d"] for v in st["damage"]}
    need(st["self_weight_mode"]=="fixed_load" and len(st["damage"])<=1 and
         all(v["mechanism"]=="axial_modulus_loss" and v["d"]==.25 for v in st["damage"]), "physical_state")
    physical=dict(xyz_m=np.asarray(geometry["xyz_m"]),supports=constrained,
            connectivity=np.array([tuple(indices[k] for k in e["ends"]) for e in members],dtype=np.int64),
            member_role=codes,continuous_damage=np.array([d_by_id.get(e["id"],0.) for e in members]),
            actual_force_N=np.reshape(raw["C06_F"],(len(node_ids),3)),
            **{k:np.asarray(nominal[k]) for k in IMP})
    target=dict(u=raw["C06_u"][np.flatnonzero(~constrained.ravel())],N=raw["C06_N"])
    return physical,target


def _exact(got,want):
    need(set(got)==set(want), "fields")
    for k,v in want.items():
        w=got[k]
        need(v.shape==w.shape and v.dtype==w.dtype and np.isfinite(w).all()
             and np.array_equal(v,w), "physical_mismatch:"+k)


def _mutations(anchor, force):
    role=anchor["member_role"]
    e=np.flatnonzero(role!=role[0])[0]
    swapped=role.copy()
    swapped[0],swapped[e]=role[e],role[0]
    return (("damage_roll","continuous_damage", np.roll(anchor["continuous_damage"],1)),
            ("label_in_role","member_role",force),
            ("role_swap","member_role",swapped),
            ("load_sign","actual_force_N",-anchor["actual_force_N"]))


def _probe(case,fixture,expected,fn):
    try:
        fn()
        actual="accept"
    except ValueError as exc:
        actual=str(exc)
    return dict(case_id=case,fixture=fixture,expected=expected,actual=actual)


def fixtures():
    """Small controls exercise production field checks and the exact request policy."""
    rows=[]
    toy=dict(member_role=np.array([0,2,1]),continuous_damage=np.array([0.,.25,0.]),
             actual_force_N=np.array([[2.,3.,-1.]]))
    for name,k,changed in _mutations(toy,np.array([1.,-2.,3.])):
        rows.append(_probe("E-DATA-"+name,name,"physical_mismatch:"+k,
                           lambda:_exact(toy|{k:changed},toy)))
    entries={"s00_H":{"inputs":"a","targets":"b"}}
    for purpose,tag,kind,reason in (("T","s04_H","targets","forbidden_state"),
                 ("T","../ood_eval","inputs","forbidden_state"),
                 ("audit","s00_H","targets","forbidden_target"),
                 ("V","s00_H","targets","target_before_input"),("T","s00_H","targets","accept")):
        rows.append(_probe(f"E-DATA-{len(rows)+1}",purpose+" "+tag+" "+kind,reason,
                  lambda:_authorize(purpose,tag,kind,entries,set())))
    return rows


def freeze(run):
    """CPU audit in the controller before the first process with training access."""
    from ..p2_schema.schema import force_fingerprint, state_fingerprint
    from .data_checks import Archive, inspect
    run=Path(run)
    arc=Archive()
    source,core,anchor,sc,direct,controls,checks=inspect(arc)
    splits=_splits(source,core,anchor)
    entries={}
    for purpose,r in sc.items():
        p=DIST/"c06"/purpose/"allowed.json"
        need(r["path"]==p.relative_to(DIST).as_posix() and r["allowed_sha256"].upper()==arc.pin(p)
             and r["passed"]=="True" and int(r["pairs"])==len(splits[purpose]),"D_allowlist:"+purpose)
        mapping=arc.obj(p)
        need(set(mapping)==_tags(splits[purpose]) and len(mapping)==int(r["states"]),"scope_tags:"+purpose)
        for tag,item in mapping.items():
            pins={k:arc.pin(DIST/"c06/payload"/tag/(k+".npz")) for k in ("inputs","targets")}
            need({k:v.upper() for k,v in item.items()}==pins and entries.get(tag,pins)==pins,"D_payload_pin:"+tag)
            entries[tag]=pins
    need(len(entries)==len(_tags(splits["single"])|_tags(core_pairs(splits))),"payload_count")
    logs=[]
    defects=[]
    model={}
    truth={}
    for tag in sorted(entries):
        seat="seat_"+tag[1:3]
        if seat not in model:
            model[seat]=arc.obj(D/"models"/(seat+".json.gz"))
        nominal=model[seat]["nominal"]
        item=direct[tag,"C06"]
        state=arc.obj(D/"states"/tag/"state.json")
        damage=[] if tag.endswith("_H") else [dict(member_id=tag.split("_")[2],d=.25,mechanism="axial_modulus_loss")]
        sid=state_fingerprint(nominal["mech_config_id"],damage,"fixed_load")
        need(state["damage"]==damage and state["state_id"]==sid and json.loads(item["key"])==
             [nominal["geometry_id"],nominal["mech_config_id"],sid,"direct_combo","C06","Python_FP64","direct"],
             "state_key:"+tag)
        raw=arc.get(D/"states"/tag/"responses.npz")
        with np.load(io.BytesIO(raw),allow_pickle=False) as z:
            expect,labels=_physical(model[seat],state,z)
        pin=force_fingerprint(nominal["node_ids"],expect["actual_force_N"])
        need(all(item[k]==v for k,v in pin.items()),"C06_force:"+tag)
        payload=DIST/"c06/payload"/tag
        x=_arrays(arc.get(payload/"inputs.npz"),"inputs")
        y=_arrays(arc.get(payload/"targets.npz"),"targets")
        _exact(x,expect)
        _exact(y,labels)
        truth[tag]=labels
        if tag==splits["single"][0]["damaged"]:
            for name,k,v in _mutations(x,y["N"]):
                row=_probe("E-REAL-"+name,name,"physical_mismatch:"+k,lambda:_exact(x|{k:v},expect))
                need(row["expected"]==row["actual"],"escaped:"+name)
                defects.append(row)
        logs.append(dict(tag=tag,seat=seat,role=item["role"],source_key=item["key"],
             source_sha256=digest(raw),input_sha256=entries[tag]["inputs"],target_sha256=entries[tag]["targets"],
             n_nodes=len(x["xyz_m"]),n_members=len(x["connectivity"]),n_free=len(y["u"]),fields=len(x),
             max_abs_inputs=0.,max_abs_u_m=0.,max_abs_N=0.,passed=True,**pin))
    need(len(defects)==4 and len(model)==36,"provenance_coverage")
    # Confirm that a later score recomputed in SI from the frozen labels will
    # keep every member of each denominator. Never pass these flags to training.
    denominators=[]
    for r in core+[anchor]:
        pair=_pair(r,source["seats"][int(r["seat_id"][-2:])])
        h,y=(truth[pair[k]] for k in ("healthy","damaged"))
        audit=pair|dict(group="anchor" if r is anchor else "core")
        for q,lower in (("u",1e-6),("N",10.)):
            n=float(np.linalg.norm(h[q]))
            tau=max(lower,.001*n)
            delta=float(np.linalg.norm(y[q]-h[q]))
            for k,v in (("healthy_norm",n),("tau",tau),("delta",delta)):
                field=q+"_"+k
                need(np.isclose(float(r[field]),v,rtol=1e-12,atol=0.),"denominator:"+field)
                audit[field]=v
            need(r[q+"_strong"]==str(delta>tau),"denominator:"+q)
            audit[q+"_strong"]=delta>tau
        audit["dual"]=audit["u_strong"] and audit["N_strong"]
        need(r["dual"]==str(audit["dual"]),"denominator:dual")
        denominators.append(audit)
    ctl.table(run/"frozen_denominators.csv",denominators)
    controls+=defects
    ctl.table(run/"data_controls.csv",controls)
    ctl.table(run/"data_provenance.csv",logs)
    caps={}
    for purpose,pairs in splits.items():
        tags=_tags(pairs)
        allowed={tag:{k:v for k,v in entries[tag].items() if purpose!="audit" or k=="inputs"} for tag in sorted(tags)}
        payload=dict(source_run=REV.name,purpose=purpose,pairs=pairs,allowed=allowed)
        target=run/f"data_{purpose}.json"
        ctl.dumped(target,payload)
        need(ctl.read_json(target)==payload,"allowlist_roundtrip")
        caps[purpose]=digest(target.read_bytes())
    ctl.table(run/"data_access_preflight.csv",[dict(purpose="preflight",tag="",kind="metadata_or_payload",
          path=k,sha256=v,allowed=True) for k,v in sorted(arc.opened.items())])
    stats=dict(passed=True,checks=checks,parents=36,pairs=108,states=len(logs),controls=len(controls),
               input_fields=len(INPUTS),inputs_checked=len(logs)*len(INPUTS),target_channels=len(logs)*2,
               max_abs=0.,allow_sha256=caps,role_pairs={k:len(v) for k,v in splits.items()},
               role_states={k:len(_tags(v)) for k,v in splits.items()})
    ctl.dumped(run/"data_index.json",dict(**stats,run_id=run.name,original=D.name,revision=REV.name,
          source_index="data_access_preflight.csv",contents="data_provenance.csv",negative_controls="data_controls.csv",
          roles=[dict(purpose=k,manifest=f"data_{k}.json",sha256=v) for k,v in caps.items()]))
    return stats


def core_pairs(splits):
    return [r for k in "TVBR" for r in splits[k]]
