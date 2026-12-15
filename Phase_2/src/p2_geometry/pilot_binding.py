"""Read-only C handoff, keyed by immutable package and geometry. No generation."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import csv
import json
import math
import re

from .. import pilot as ctl
from ..p2_schema.gate_guard import GateError, fingerprint
from .pilot_sampler import A_ID, B_ID, CONFIG, CODE, ROLES, TASK, read_table, require, check_seats

ORIGINAL = "20261214T235423_e9ba3dd7"
GATE = "24CB307607BED8B92F09275AFDE4EE165B60443DDBE651F10EDFDA3EA5729EC2"
SUMMARY = "20261214T235423_1e15b742"
INDEX = "6C6A7EC9BF3F836AE6E96851B81A4C0F1594B537385627A0E06C2CE5CF42875F"
SPECTRUM = ("seat_id candidate matrix_id method fixed_dofs free_dofs stiffness_symmetry_rel "
            "lambda_min_n_per_m lambda_max_n_per_m lambda_min_over_max kappa lambda_min_residual "
            "lambda_max_residual max_eigen_residual spectral_status spectrum_review_required").split()


def digest(path):
    return fingerprint(path)["sha256"]


def _csv(v):
    if v is None:
        return ""
    return json.dumps(v, ensure_ascii=False) if isinstance(v,(tuple,list,dict)) else str(v)


def _match_table(rows, records, code, columns=None):
    columns = set(columns or {k for r in records for k in r})
    require(len(rows) == len(records), code+"_denominator")
    for row, record in zip(rows,records,strict=True):
        require(set(row) == columns, code+"_columns")
        for key in columns:
            value=record.get(key)
            if isinstance(value,(list,dict)):
                # Snapshot JSON sorts object keys. CSV preserves insertion order inside nested objects.
                require(json.dumps(json.loads(row[key]),sort_keys=True,allow_nan=False)==
                        json.dumps(value,sort_keys=True,allow_nan=False),code)
            else:
                require(row[key] == _csv(value), code)


def _sources(run):
    legacy = ctl.read_json(ctl.RUNS/"p2_0"/A_ID/"schema/legacy_records.json")
    cards = [ctl.read_json(ctl.RUNS/"p2_1a"/B_ID/"cards"/name/"geometry.json") for name in ("F1","C1","C2")]
    for rec in legacy:
        yield rec["l0"]["source_id"], "legacy", rec
    for rec in cards:
        yield "card_"+rec["name"], "card", rec


def _component_ids(sources, pairs):
    # Independent graph traversal, including transitive paths and hard source edges.
    graph = {key:set() for key in sources}
    expected = {frozenset(pair) for pair in combinations(graph,2)}
    for p in pairs:
        a,b = p["left_id"],p["right_id"]
        edge = frozenset((a,b))
        require(edge in expected and p["decision"] in ("merge","distinct"), "closure_edge")
        expected.remove(edge)
        hard = any(sources[a][k] and sources[a][k]==sources[b][k] for k in ("project_id","parent_design_id"))
        require(str(hard)==p["hard_source"],"hard_source")
        if hard or p["decision"]=="merge":
            graph[a].add(b)
            graph[b].add(a)
    require(not expected,"closure_missing_pairs")
    assignment = {}
    for seed in graph:
        if seed in assignment:
            continue
        found, todo = set(),[seed]
        while todo:
            item = todo.pop()
            if item not in found:
                found.add(item)
                todo.extend(graph[item]-found)
        group = "group:"+sha256(json.dumps(sorted(found),separators=(",",":")).encode()).hexdigest()
        assignment.update(dict.fromkeys(found,group))
    return assignment


def _bind(view, run_id, gate, record, result):
    key = result["candidate"]
    matches = [r for r in view if r["candidate"]==key]
    require(len(matches)==1,"closure_multiplicity")
    row = matches[0]
    require((row["run_id"],row["source_gate_sha256"])==(run_id,gate),"foreign_package")
    g = record["l1"]
    require(g["geometry_id"]==row["geometry_id"]==result["geometry_id"] and
            record["l0"]["project_id"]==row["project_id"]==result["project_id"] and
            result["geometry_sha256"]==row["geometry_sha256"] and
            record["l0"]["parent_design_id"]==row["parent_design_id"]==result["parent_design_id"] and
            row["source_group_id"]==g["group_id"],"closure_geometry")
    require(all(result[k]==row[k] for k in ("role","use","closure_group_id","seat_id","project_id")),
            "closure_role")
    return g | dict(group_id=row["closure_group_id"],source_group_id=g["group_id"])


def read_l1(revision, run_id, candidate, geometry_id):
    """Read a sealed view only. Refuse missing, foreign or stale keys, never infer from seat."""
    from .pilot_revision import verify
    run = ctl.RUNS/TASK/ORIGINAL
    require(revision.resolve().parent==run.parent and run_id==ORIGINAL and
            re.fullmatch(r"seat_\d{2}_k\d{2}",candidate),"foreign_package")
    info = verify(revision,open_book=False)
    require(info["technical_status"]=="待复核" and info["accepted"]==36,"revision_failed")
    folder = run/"geometries"/candidate
    result = ctl.read_json(folder/"result.json")
    require(result["geometry_id"]==geometry_id and result["accepted"],"closure_geometry")
    return _bind(read_table(revision/"closure_view.csv"),run_id,GATE,ctl.read_json(folder/"geometry.json"),result)


def _purpose(seat, row):
    require(all(row[k]==seat[k] for k in ("role","use","purpose")), "purpose_binding")


def _input(row, seat):
    i,k = seat["index"],row["attempt"]
    a = 2.6+.6*row["U"]
    x,y = seat["m"]*a,seat["n"]*a
    dims = {"a":a,"B":y,"D":math.hypot(x,y),None:0.0}
    return seat|dict(candidate=f"seat_{i:02d}_k{k:02d}",attempt=k,key=[22,1,i,k],accepted=False,
                     primary_reason="",errors=[],geometry_ok=False,kinematics_ok=False,split_ok=False,
                     U=row["U"],a_m=a,a_hex=a.hex(),Lx_m=x,Ly_m=y,D_m=dims["D"],
                     h_m=seat["h_ratio"]*dims[seat["h_reference"]],f_m=seat["f_ratio"]*dims[seat["f_reference"]])


def _rng(key):
    import numpy as np
    seq = np.random.SeedSequence(entropy=20261213,spawn_key=tuple(key))
    rng = np.random.Generator(np.random.PCG64(seq))
    state = sha256(json.dumps(rng.bit_generator.state,sort_keys=True,separators=(",",":")).encode("ascii")).hexdigest()
    return rng,dict(key=key,generator="PCG64",entropy=20261213,initial_sha256=state,
                   purpose={1:"spacing",3:"local_node",9:"spectrum"}[key[1]],seed_words=seq.generate_state(4).tolist())


def _replay(row, record, kin, book):
    import numpy as np
    def fetch(p):
        key = [22,p,row["index"],row["attempt"] if p==1 else 1]
        rng,meta = _rng(key)
        entry = book.setdefault(tuple(key),meta|dict(draws=0))
        entry["draws"] += 1
        return rng
    u = float(fetch(1).random())
    a = 2.6+.6*u
    require(row["U"]==u and row["a_m"]==a and row["a_hex"]==a.hex(),"first_draw")
    interior = sorted((str(n["id"]) for n in record["node_grid"] if n["layer"]=="upper" and
                       0<n["i"]<row["m"] and 0<n["j"]<row["n"]),key=int)
    ordinal = int(fetch(3).integers(len(interior)))
    require(row["selected_ordinal"]==ordinal and row["selected_node_id"]==interior[ordinal],"local_node_binding")
    v0 = ""
    if row["geometry_ok"] and row["scale"] in ("S3","S4","S5"):
        vec = fetch(9).standard_normal(row["free_dofs"])
        v0 = sha256(np.asarray(vec,dtype="<f8").tobytes()).hexdigest()
        require(kin["details"]["spectrum"]["v0_sha256"]==v0,"initial_vector_binding")
    return dict(candidate=row["candidate"],key=row["key"],U=u,a_hex=a.hex(),U_error=abs(u-row["U"]),
                spacing_error_m=abs(a-row["a_m"]),ordinal=ordinal,node_id=interior[ordinal],v0_sha256=v0,passed=True)


def _identity(record,row,snap,full):
    g,src = record["l1"],record["l0"]
    base, surface = src["base_design"],g["surface"]["parameters"]
    dims = {k:row[k] for k in ("m","n","Lx_m","Ly_m")}|dict(ax_m=row["a_m"],ay_m=row["a_m"])
    require(record["name"]==g["surface"]["family"]==src["variant"]==row["family"] and
            src["purpose"]==row["purpose"] and record["seat_id"]==row["seat_id"] and
            all(base[key]==surface[key]==v for key,v in dims.items()) and
            surface["vertical_depth_m"]==row["h_m"] and surface["rise_m"]==row["f_m"] and
            len(g["node_ids"])==row["nodes"] and len(g["members"])==row["members"],"geometry_parameters")
    for k,path in (("generator_code_sha256",CODE),("generator_config_sha256",CONFIG),
                   ("topology_and_surface_code_sha256","Phase_2/src/p2_geometry/grid_templates.py"),
                   ("mechanics_sha256","Phase_2/configs/mechanics.json")):
        require(src[k].upper()==digest(snap/path),"geometry_snapshot")
    if full:
        from ..p2_schema.schema import validate_record,roundtrip
        validate_record(record,"geometry_only")
        require(all(row[k]==v for k,v in roundtrip(record).items()),"geometry_roundtrip")


def _table(run,name):
    with (run/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        reader = csv.DictReader(f,strict=True)
        require(len(set(reader.fieldnames))==len(reader.fieldnames),"duplicate_csv_header")
        return list(reader)


def audit(run, *, replay=False):
    """No RNG or physical solve in retrieval mode. Replay is budgeted and opt-in."""
    snap = run/"snapshot"
    seats = ctl.read_json(snap/CONFIG)["seats"]
    check_seats(seats)
    ledger, manifests = _table(run,"rejection_ledger"),_table(run,"pilot_manifest")
    if (run/"attempt_events").is_dir():
        from .pilot_journal import committed_rows
        trials = committed_rows(run)
    else:
        require(all(re.fullmatch(r"seat_\d{2}_k\d{2}",r["candidate"]) for r in ledger),"unsafe_candidate")
        trials = [ctl.read_json(run/"geometries"/r["candidate"]/"result.json") for r in ledger]
    selected = [r for r in trials if r["accepted"]]
    require(len(selected)==len(manifests)==len(seats)==36 and
            len({r["candidate"] for r in trials})==len(trials),"trial_count")
    for s,view,row in zip(seats,manifests,selected,strict=True):
        _purpose(s,view)
        _purpose(s,row)
        require(s["seat_id"]==row["seat_id"],"seat_order")
    _match_table(manifests,selected,"manifest_projection")
    _match_table(ledger,trials,"ledger_projection")
    _match_table(_table(run,"geometry_checks"),trials,"geometry_projection")
    _match_table(_table(run,"spectra"),trials,"spectrum_binding",SPECTRUM)
    sources,results,book,replays = {},{},{},[]
    def identify(key,use,record):
        origin = record["l0"]
        require(key not in sources,"duplicate_identifier")
        sources[key]=dict(identifier=key,geometry_id=record["l1"]["geometry_id"],use=use,
                          project_id=origin["project_id"],parent_design_id=origin["parent_design_id"])
    for key,use,record in _sources(run):
        identify(key,use,record)
    pair_records = ctl.read_json(run/"upstream_closure.json")["pairs"]
    view = []
    gate = digest(run/"gate_pending.json") if (run/"gate_pending.json").exists() else ""
    if run.name==ORIGINAL:
        require(gate==GATE,"foreign_package")
    for row in trials:
        seat = seats[row["index"]]
        candidate = row["candidate"]
        directory = run/"geometries"/candidate
        require(1<=row["attempt"]<=20 and 0<=row["U"]<1,"attempt_range")
        init = _input(row,seat)
        require(ctl.read_json(directory/"input.json")==init and
                all(row[k]==v for k,v in init.items() if k not in
                    ("accepted","primary_reason","errors","geometry_ok","kinematics_ok","split_ok")),"input_binding")
        require(row["geometry_path"]==f"geometries/{candidate}/geometry.json" and
                digest(directory/"geometry.json")==row["geometry_sha256"],"geometry_file_binding")
        record = ctl.read_json(directory/"geometry.json")
        geo = ctl.read_json(directory/"geometry_check.json")
        kin = ctl.read_json(directory/"kinematics.json") if row["geometry_ok"] else None
        if replay:
            replays.append(_replay(row,record,kin,book))
        for check,flag in ((geo,"geometry_ok"),(kin,"kinematics_ok")):
            if check is not None:
                require(row[flag]==check["passed"]==(not check["errors"]) and
                        all(row[k]==v for k,v in check["summary"].items()),flag+"_summary")
        if not row["accepted"]:
            continue
        _identity(record,row,snap,replay)
        identify(candidate,seat["role"],record)
        cmp = ctl.read_json(directory/"comparisons.json")
        require(cmp["decision"]=="accepted" and not cmp["quarantine"] and
                cmp["closure_group_id"]==row["closure_group_id"] and
                len(cmp["pairs"])==row["pair_count"]==len(sources)-1,"candidate_closure")
        pair_records.extend(cmp["pairs"])
        view.append(dict(run_id=run.name,source_gate_sha256=gate,candidate=candidate,
                         source_group_id=record["l1"]["group_id"],**{k:row[k] for k in
                         ("geometry_id","geometry_sha256","parent_design_id","project_id","seat_id",
                          "role","use","closure_group_id")}))
        results[candidate] = (record,row)
    pairs = _table(run,"pair_checks")
    _match_table(pairs,pair_records,"pair_projection")
    groups = _component_ids(sources,pairs)
    split = _table(run,"split_audit")
    _match_table(split,[s|dict(closure_group_id=groups[k],quarantined=False) for k,s in sources.items()],"split_projection")
    for key,(record,row) in results.items():
        require(_bind(view,run.name,gate,record,row)["group_id"]==groups[key],"group_mismatch")
    require(len(groups)==45 and len(set(groups.values()))==40 and len(pairs)==990 and
            len({groups[k] for k in results})==len({r["parent_design_id"] for r in view})==36 and
            not set(groups[k] for k in results).intersection(groups[k] for k in groups if k not in results),
            "closure_denominator")
    streams = ctl.read_json(run/"random_streams.json")
    if replay:
        require(len(book)==len(streams) and all(book[tuple(s["key"])]==s for s in streams),"stream_projection")
    grids = {(r["m"],r["n"]) for r in selected if r["role"]=="T"}
    overlap = [r["seat_id"] for r in selected if r["role"]=="V" and (r["m"],r["n"]) in grids]
    stats = dict(accepted=len(selected),groups=len(set(groups.values())),pairs=len(pairs),
                 joins=len(view),raw_group_matches=sum(r["source_group_id"]==r["closure_group_id"] for r in view),
                 grids=len({(r["m"],r["n"]) for r in selected}),validation_shared=overlap,
                 columns=len(manifests[0]),roles=dict(Counter(r["role"] for r in view)),
                 streams=len(streams),sparse=sum(s["key"][1]==9 for s in streams))
    return stats,view,replays


def _fixture(case):
    run = ctl.RUNS/TASK/ORIGINAL
    require(digest(run/"gate_pending.json")==GATE,"foreign_package")
    manifest = _table(run,"pilot_manifest")
    def load(i,kind):
        return ctl.read_json(run/"geometries"/f"seat_{i:02d}_k01"/(kind+".json"))
    i = 9 if case=="VECTOR" else 1
    r = load(i,"result")
    rec = load(i,"geometry")
    kin = load(i,"kinematics")
    detail = {"candidate":r["candidate"],"in_memory":True}
    try:
        if case=="ROLE":
            for k in ("use","role"):
                manifest[1][k],manifest[2][k] = manifest[2][k],manifest[1][k]
            for seat,m in zip(ctl.read_json(run/"snapshot"/CONFIG)["seats"],manifest,strict=True):
                _purpose(seat,m)
        elif case in ("SECOND","NODE","VECTOR"):
            if case=="SECOND":
                u = float(_rng(r["key"])[0].random(2)[1])
                a = 2.6+.6*u
                detail.update(original=r["U"],substituted=u)
                r.update(U=u,a_m=a,a_hex=a.hex())
            elif case=="NODE":
                r["selected_ordinal"] += 1
            else:
                kin["details"]["spectrum"]["v0_sha256"] = "0"*64
            _replay(r,rec,kin,{})
        elif case=="SPECTRUM":
            rows = _table(run,"spectra")
            rows[1]["kappa"]=str(r["kappa"]+1)
            _match_table(rows,[load(j,"result") for j in range(36)],"spectrum_binding",SPECTRUM)
        elif case=="CHAIN":
            keys=["a","b","c","d"]
            src={k:dict(project_id=k,parent_design_id="p" if k in "ab" else k) for k in keys}
            pairs=[dict(left_id=a,right_id=b,hard_source=str(a+b=="ab"),
                        decision="merge" if a+b=="bc" else "distinct") for a,b in combinations(keys,2)]
            g=_component_ids(src,pairs)
            require(g["a"]==g["b"]==g["c"]!=g["d"],"transitive_closure")
            detail.update(groups=g)
        else:
            item=dict(run_id=ORIGINAL,source_gate_sha256=GATE,source_group_id=rec["l1"]["group_id"],
                      **{k:r[k] for k in ("candidate","geometry_id","geometry_sha256","parent_design_id",
                                           "role","use","closure_group_id","seat_id","project_id")})
            view=[item]
            if case=="MISSING":
                view=[]
            if case=="DOUBLE":
                view.append(item.copy())
            if case=="SWAP":
                item["geometry_id"]=manifest[2]["geometry_id"]
            if case=="FOREIGN":
                item["run_id"]="other"
            if case=="HASH":
                item["source_gate_sha256"]="0"*64
            _bind(view,ORIGINAL,GATE,rec,r)
        actual="accept"
    except GateError as error:
        actual=str(error)
    return {"actual":actual,"detail":detail}


def fixture_cases():
    return {"C-BIND-"+k:lambda k=k:_fixture(k) for k in
            ("MISSING","DOUBLE","SWAP","FOREIGN","HASH","CHAIN","ROLE","SECOND","NODE","VECTOR","SPECTRUM")}
