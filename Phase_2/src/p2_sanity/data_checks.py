"""Preflight of sealed D/DR metadata only. No OOD payload, solver or new sampling."""
from collections import Counter
import csv
import io
import gzip
import json
import math

from .dataset import D, REV, DIST, need, digest, _probe, CHORDS
from .. import pilot as ctl

PINS={D:"38528CF2EB288B36EFDFC797E25F04D046EAEF378F9A90006C803FE7F8FDA5EE",
      REV:"82EB7F215A498A8424716C7837A49BA729F52C642866F6E88FC649E4C56673B9"}


class Archive:
    def __init__(self):
        self.hashes={}
        self.opened={}
        for root,pin in PINS.items():
            raw=(root/"gate.json").read_bytes()
            need(digest(raw)==pin,"D_gate:"+root.name)
            self.hashes[root]=json.loads(raw)["sealed_sha256"]

    def pin(self,path):
        root=REV if path.is_relative_to(REV) else D
        rel=path.relative_to(root).as_posix()
        need("ood_eval" not in rel and rel in self.hashes[root],"forbidden_source:"+rel)
        return self.hashes[root][rel]

    def get(self,path):
        ctl.check_path(path)
        pin=self.pin(path)
        raw=path.read_bytes()
        need(digest(raw)==pin,"source_mismatch:"+path.name)
        self.opened[path.relative_to(ctl.ROOT).as_posix()]=pin
        return raw

    def table(self,path):
        rows=csv.DictReader(io.StringIO(self.get(path).decode("utf-8-sig")))
        need(bool(rows.fieldnames) and len(rows.fieldnames)==len(set(rows.fieldnames)), "CSV_fields")
        data=list(rows)
        need(data and all(None not in r and None not in r.values() for r in data), "CSV_missing")
        return data

    def obj(self,path):
        buf=self.get(path)
        return json.loads(gzip.decompress(buf) if path.suffix==".gz" else buf)


def _keys(name,rows,extract,expected):
    keys=[extract(r) for r in rows]
    found=Counter(keys)
    duplicates=[k for k,v in found.items() if v!=1]
    missing=set(expected)-found.keys()
    extra=found.keys()-set(expected)
    if duplicates or missing or extra:
        raise ValueError(f"{name}:keys duplicate={duplicates[:1]} missing={sorted(missing)[:1]} extra={sorted(extra)[:1]}")
    return dict(zip(keys,rows,strict=True))


def _serialized(rows,source):
    result=_keys("serialized",rows,lambda r:(r["tag"],r["case_id"]),source)
    for key,row in result.items():
        r=source[key]
        need(row["scope"]==("holdout" if key[1]=="OOD" else "in_dist"), "serialized:scope:"+"/".join(key))
        need(row["passed"]=="True" and row["channels"]=="3" and float(row["max_abs"])==0
             and all(row[k]==r[k] for k in ("key","node_order_sha256","force_sha256")),"serialized:binding:"+str(key))


def _difference(r):
    limit={"python":1e-10,"apdl":1e-6}[r["source"]]
    need(0<=float(r["deltaF_rel"])<=1e-10,"state_differences:deltaF_rel")
    need(r["passed"]=="True" and float(r["limit"])==limit and all(0<=float(r[k])<=limit for k in
         ("equilibrium","reaction")) and float(r["alpha"])==(1. if r["load"]=="C06" else 0.)
         and all(math.isfinite(float(r[k])) and float(r[k])>=1 for k in ("F_norm","R_norm")),
         "state_differences:balance")


def _total(core,scan):
    # Only seat 00 can generate extra anchor scan states. The disjoint 297 are all
    # others (36 + 105 + 2 + 152), plus the three seat-00 M states where applicable.
    base={f"base_{i}" for i in range(36+105+2+152)}
    main=base|set(core)|{scan[-1]}
    every=main|set(scan)
    return 626-int(scan[-1] in core),len(main),len(every),15*len(every)


def _injected(name,action,expected):
    row=_probe("E-"+name,name,expected,action)
    need(row["actual"].startswith(expected),"negative_missed:"+name+":"+row["actual"])
    return row


def inspect(arc):
    source=arc.obj(D/"input_plan.json")
    plan=arc.obj(D/"expected_locked.json")
    core=arc.table(D/"damaged_pairs_manifest.csv")
    anchor,=[r for r in arc.table(D/"anchor_manifest.csv") if r["mode"]=="M"]
    need(anchor["member_id"]==plan["anchor"] and anchor["seat_id"]=="seat_00" and anchor["dual"]=="True","anchor")
    draws={(r["seat_id"],role):mid for r in source["rows"] for role,mid in zip(CHORDS,r["core"],strict=True)}
    pairs=_keys("pairs",core,lambda r:(r["seat_id"],r["member_role"]),draws)
    need(all(r["member_id"]==draws[k] for k,r in pairs.items()),"core_draw")
    records=arc.table(D/"direct_manifest.csv")
    physical=_keys("direct",records,lambda r:tuple(json.loads(r["key"])),[tuple(k) for k in plan["main"]])
    direct={(r["tag"],r["case_id"]):r for r in records}
    need(len(direct)==len(records)==len(physical),"direct:duplicate")
    serial=arc.table(REV/"contracts/serialized.csv")
    _serialized(serial,direct)
    bad=[r.copy() for r in serial]
    for r in bad:
        if r["tag"]=="s00_H" and r["case_id"] in ("C06","OOD"):
            r["scope"]="holdout" if r["case_id"]=="C06" else "in_dist"
    controls=[_injected("scope_swap",lambda:_serialized(bad,direct),"serialized:scope:s00_H/")]
    scans=arc.table(D/"anchor_scan.csv")
    scan_bars=[r["member_id"] for r in scans]
    need(scan_bars[-1]==plan["anchor"] and len(set(scan_bars))==len(scans),"scan_ids")
    expected=_total(source["rows"][0]["core"],scan_bars)
    main_tags={t for t,c in direct}
    full_tags=main_tags|{"s00_M_"+bar+"_2500" for bar in scan_bars}
    need((len(direct),len(main_tags),len(full_tags),len(full_tags)*15)==expected,"scan_denominator")
    for a,b in ((("1","2","10"),(625,298,299,4485)),(("1","2","11"),(626,299,300,4500))):
        need(_total(a,("1","2","3","10"))==b,"scan_fixture")
    for r in core+[anchor]+scans:
        i=int(r["seat_id"][-2:])
        base=source["rows"][i]
        need(r["passed"]=="True" and r["mode"]=="M" and r["weight"]=="fixed_load" and r["combination"]=="C06"
             and float(r["d"])==.25 and r["role"]==base["role"] and r["parent_group"]==base["closure_group_id"],
             "pair_identity")
        for side,tag in (("healthy",f"s{i:02d}_H"),("damaged",f"s{i:02d}_M_{r['member_id']}_2500")):
            if (tag,"C06") not in direct and side=="damaged" and r in scans:
                continue
            ref=direct[tag,"C06"]
            need(r[side+"_key"]==ref["key"] and r[side+"_force_sha"]==ref["force_sha256"], "pair_source:"+tag)
    ds=arc.table(D/"state_differences.csv")
    _keys("state_differences",ds,lambda r:(r["source"],r["load"]),[(s,f) for s in ("python","apdl") for f in ("C06","W+X")])
    for r in ds:
        _difference(r)
    controls.append(_injected("false_pass",lambda:_difference(ds[0]|{"deltaF_rel":"1"}),"state_differences:deltaF_rel"))
    coverage=dict(core_draws=108,damaged_pairs_manifest=108,anchor_scan=len(scans),anchor_manifest=3,
          direct_manifest=len(direct),apdl_channels=261,modal_checks=4,combination_checks=864,
          gradient_manifest=152,regression_manifest=36,solver_checks=2*(len(direct)+len(full_tags-main_tags))+864,
          spectrum_checks=len(full_tags),state_differences=4)
    def table(name,path,key,expected):
        rows=arc.table(path)
        index=_keys(name,rows,key,expected)
        if len(rows)>1:
            controls.append(_injected(name+"_duplicate",lambda:_keys(name,[rows[0]]+rows[:1]+rows[2:],key,expected),
                                      name+":keys duplicate="))
        return index
    totals=table("table_coverage",REV/"tables/table_coverage.csv",lambda r:r["table"],coverage)
    for name,v in totals.items():
        need(int(v["expected"])==int(v["passed"])==coverage[name] and
            v["duplicate"]==v["missing"]==v["unexpected"]=="0","coverage:"+name)
    sc=table("scopes",REV/"contracts/scopes.csv",lambda r:r["scope"],("single","T","V","B","R"))
    tags=table("identities",REV/"contracts/identities.csv",lambda r:r["tag"],main_tags)
    hold=table("holdout",REV/"contracts/holdout.csv",lambda r:r["tag"],[f"s{i:02d}_H" for i in range(36)])
    for t,r in hold.items():
        need(r["passed"]=="True" and r["in_dist_id"]==tags[t]["in_dist_load_set_id"] and
             all(.30<=float(r[k])<=1 for k in ("eta","eta_raw")), "holdout_metadata")
    c06=table("c06_force",REV/"contracts/c06_force.csv",lambda r:r["tag"],main_tags)
    count=Counter(t for t,c in direct if c!="OOD")
    for t,r in c06.items():
        ref=direct[t,"C06"]
        identity=tags[t]
        need(identity["passed"]=="True" and identity["seat"]==ref["seat"] and int(identity["local_keys"])==count[t]
             and identity["surface_file_sha256"].upper()==arc.pin(DIST/"models"/(ref["seat"]+"_surfaces.npz")),
             "identity:"+t)
        need(r["actual"]==ref["force_sha256"] and r["node_order"]==ref["node_order_sha256"] and
             r["passed"]=="True" and 0<=float(r["max_abs_N"])<float("inf"),"c06_force:"+t)
    expected_grad={}
    for j,(i,bar,mode) in enumerate(plan["gradients"]):
        for d in (0.,.0005,.001,.002,.099,.0995,.10,.1005,.101):
            expected_grad[j,d]=f"s{i:02d}_{mode}_{bar}_{round(d*10000):04d}" if d else f"s{i:02d}_H"
    refs=table("gradient_sources",REV/"tables/gradient_sources.csv",lambda r:(int(r["direction"]),float(r["d"])),expected_grad)
    for key,t in expected_grad.items():
        row=refs[key]
        need(row["tag"]==t and row["passed"]=="True" and row["source_sha256"]==arc.pin(D/"states"/t/"responses.npz")
             and all(row[k]==direct[t,"C06"][k] for k in ("key","node_order_sha256","force_sha256")),
             "gradient_sources:"+str(key))
    need(len(refs)==171 and len({r["key"] for r in refs.values()})==159,"gradient_denominator")
    spectra=table("spectrum",D/"spectrum_checks.csv",lambda r:r["state"],full_tags)
    for tag,r in spectra.items():
        original=arc.obj(D/"states"/tag/"stability.json")
        need(r["passed"]=="True" and 0<=float(r["max_eigen_residual"])<=1e-9 and
             float(r["lambda_min_n_per_m"])>0 and all(r[k]==str(original[k]) for k in
             ("matrix_id","max_eigen_residual","lambda_min_n_per_m","lambda_max_n_per_m","kappa")),
             "spectrum_values:"+tag)
    parts=[("D",k) for k in ("bare_member_weight","ball_weight","other_nodal_weight","roof_dead_surface_force")]
    parts += [("Lr","roof_live"),("S_half","snow"),("S_full","snow")]
    parts += [(c,k) for c in ("W+X","W-X","W+Y","W-Y") for k in ("horizontal","suction")]
    forces=table("analytic_loads",REV/"anchor/analytic_loads.csv",lambda r:(r["state"],r["basis"],r["component"]),
                 {(tag,b,c) for tag in full_tags for b,c in parts})
    need(all(r["passed"]=="True" and all(0<=float(r[k])<=1e-10 for k in
        ("nodal_rel","resultant_rel","moment_rel")) for r in forces.values()),"analytic_loads:values")
    return source,core,anchor,sc,direct,controls,dict(tables=len(totals),keys=len(serial),directions=len(refs),
       distinct_sources=len(set(expected_grad.values())),main_states=len(main_tags),all_states=len(full_tags),
       components=len(forces),scan_count=len(scans),scope_count=len(sc),holdout_metadata=len(hold))
