"""Immutable wiring for D. All integer seats are zero based, nominal IDs are strings."""
from collections import Counter
import hashlib,json
import numpy as np
from .. import pilot as ctl
from ..p2_geometry import pilot_binding as binding, pilot_review, pilot_revision, pilot_seal
from ..p2_geometry.pilot_sampler import require,read_table,CONFIG,plain
from ..p2_schema import schema
from ..p2_schema.gate_guard import fingerprint,path_record,VERSION,SPEC_DIGEST,MECHANICS_TASK as TASK

ROOT=ctl.ROOT
CFG=ROOT/"Phase_2/configs"
OLD=pilot_revision.OLD
REV=OLD.parent/"20261215T004641_a0f1d5a7"
PREV=ctl.RUNS/"summary/20261215T004641_146cdc47"
TEST="Phase_2/tests/test_p2_2a_fe_apdl.py"
BASE=("D","Lr","W+X","W-X","W+Y","W-Y","S_half","S_full")
ROLES=("upper_chord","lower_chord","web")
STARS=(0,4,8,12,16,20,24,28,34)
APDL=CFG/"apdl_plan.csv"
COMBO=CFG/"combos.csv"
APP_C=ROOT/"Phase_2/reviews/1.2/pi_approval_record_supplement_20261215_P2.1B.md"
DELTA=(.0005,.001,.002,.099,.0995,.10,.1005,.101)
HIST=ROOT/"Phase_1/probes"
PINS={
    HIST/"p1_a3a_multiload_schema/grid_625.json":"EC731A2B42D619ECAC4E2293A051B7527FBB87C79AEA80F2C7529A37BBC99C5E",
    COMBO:"4E82455FB960131F92E301620B5F461EF874DAA19B1E2AE96EDC9337F56D2762",
    APDL:"79D98CEA0CB0836A714A63F861221C4BF60FCBCE397E0728752E7CCEF12DD36C",
    CFG/"mechanics.json":"B63CA9D5834585AF31CD8331E7EBE15993B2AF23EC798397CBD64C2608CE6236",
    CFG/"load_templates.json":"12B6343FEDF7DC1A1E02672FAD64CDE4FE390D9EA975499B6670F3C7C8198278",
    ROOT/CONFIG:"9BCEE2CDFD951CE61CC3AFC44178E2C0A98F1CC2C90172B2AA66806A0BA916B6",
    APP_C:"774C7E31D4CC061D58312D587FAED0B329E7F3FB50B6737E02617AB41F8A6E2C",
    REV/"gate_pending.json":"275859D6713D7C3B7A05A3563E131CB06E43F565C46F5873C141D01907CE2234",
    PREV/"evidence_index.csv":"D0691F4F9E56998BC69E6DBCA913CFE062C07C4361D6B1960C2B4094681324CA",
    HIST/"p1_a3a_multiload_schema/_ansys_tmp/grid_625/a3a.full":"3B1443C109CA87435F302AB36F10343572821C94CAF1954B1952F85CF0E35A83",
    HIST/"p1_a3a_multiload_schema/_ansys_tmp/grid_625/solve.out":"FDEEB52A65FA21DF8951CD40C5785E48BABE712AC6EE0E4F2A67E00D3DC7F563",
    HIST/"p1_a3b_mst_reconcile/_ansys_tmp/preflight_6fh_adrw/grid_625/combo/solve.out":"4F3CC69EF15AF8E59C504B8737089B089860D8C3B74DF545A6CE5120F6464499"}


def ref(path):
    return path_record(ROOT,path.relative_to(ROOT))


def dump(path,obj):
    ctl.dumped(path,plain(obj))


def upstream():
    for path,sha in PINS.items():
        require(fingerprint(path)["sha256"]==sha,"changed_input "+path.name)
    c=pilot_revision.verify(PREV,open_book=False)
    ab=pilot_seal.approval_facts()
    doc=pilot_review._read_original(APP_C)
    review=pilot_review.check_originals(OLD)
    body=doc["results"][0]
    for r in pilot_seal._attachment_records(body):
        require(r==path_record(ROOT,r["path"]),"supplement_attachment_changed "+r["path"])
    require(doc["decision"]==body["decision"]=="APPROVED" and doc["work_order"]["sha256"]==SPEC_DIGEST and
            c["tests"]==134 and c["accepted"]==36 and c["certified"]==72 and ab["signed_count"]==18 and
            body["run_id"]==OLD.name and body["evidence_revision"]["run_id"]==REV.name and
            review["audit"]["sha256"]=="F0CEFCD39040CAFDA8626C2A04C037D7903451C944F9085CEDC44A8340540995" and
            len(ctl.read_json(OLD/"manual_selection.json")["rows"])==11 and review["spectrum"] is None,
            "prior_evidence")
    files=list(PINS)+[PREV/"manifest.json",OLD/"gate_pending.json",REV/"closure_view.csv",OLD/"pilot_manifest.csv",
                      OLD/"manual_selection.json",OLD/"rejection_ledger.csv",OLD/"spectra.csv",REV/"failures.csv",
                      HIST/"p1_a3a_multiload_schema/report.md"]
    refs=[ref(p) for p in files]+[ab["supplement"],ref(ROOT/ab["manual_audit"]["path"]),review["audit"]]
    return dict(A=ab["A"],B=ab["B"],C=body["run_id"],revision=REV.name,PI=doc["pi"],date=doc["date"],
                decision=doc["decision"],manual_B=18,manual_C=11,historic_gate=c,
                authority_scope="Prior results only. Separate D execution instruction.",originals=refs)


def rng(purpose,i):
    seed=np.random.SeedSequence(20261213,spawn_key=(30,purpose,i,1))
    return np.random.Generator(np.random.PCG64(seed))


def coefficients():
    data=read_table(COMBO)
    matrix={row["case_id"]:np.array([float(row[k]) for k in BASE]) for row in data}
    expected=[[1,0,0,0,0,0,0,0],[1,1,0,0,0,0,0,0],[1,0,0,0,0,0,.7,0],[1,0,0,0,0,0,0,.7]]
    for j in range(2,6):
        for d,l,x,y,w in [(1,0,0,0,.6),(1,.75,0,0,.45),(1,0,.525,0,.45),(1,0,0,.525,.45),(.6,0,0,0,.6)]:
            row=[d,l,0,0,0,0,x,y]
            row[j]=w
            expected.append(row)
    require(len(data)==len({tuple(r) for r in expected})==24 and
            all(np.array_equal(matrix[f"C{k:02d}"],row) for k,row in enumerate(expected,1)),"combination_order")
    return matrix


def record(row):
    path=OLD/"geometries"/row["candidate"]/"geometry.json"
    require(fingerprint(path)["sha256"]==row["geometry_sha256"],"source_geometry")
    g=ctl.read_json(path)
    g["l1"]=binding._bind([row],OLD.name,binding.GATE,g,ctl.read_json(path.parent/"result.json"))
    return g


def nominal(g):
    ids=g["l1"]["node_ids"]
    bars=g["l1"]["members"]
    xyz=dict(zip(ids,np.array(g["l1"]["xyz_m"]),strict=True))
    sec=ctl.read_json(CFG/"mechanics.json")["sections"]
    do=np.array([sec[b["role"]]["outer_diameter_m"] for b in bars])
    t=np.array([sec[b["role"]]["wall_m"] for b in bars])
    area=np.pi/4*(do**2-(do-2*t)**2)
    length=np.array([np.linalg.norm(xyz[a]-xyz[b]) for a,b in (r["ends"] for r in bars)])
    n=len(bars)
    model=plain(dict(version=schema.VERSION,geometry_id=g["l1"]["geometry_id"],member_ids=[r["id"] for r in bars],
             node_ids=ids,E_Pa=[206e9]*n,nu=[.3]*n,density_kg_m3=[7850.]*n,outer_diameter_m=do,wall_m=t,
             area_m2=area,member_mass_kg=7850*area*length,ball_mass_kg=[5.]*len(ids),other_mass_kg=[2.]*len(ids),
             gravity_m_s2=[0.,0.,-9.81],modal_mass_model="consistent_3d_rod_plus_isotropic_nodes",
             supports=[dict(node_id=s["node_id"],axis=a,value_m=0.) for s in g["supports"] for a in s["dofs"]]))
    model["mech_config_id"]=schema.mech_config_identity(model)
    return model


def state(config,mode,member=None,d=0.):
    require(mode in ("H","M","A","G") and ((mode=="H" and member is None and d==0) or
            (mode!="H" and member and 0<d<1)),"invalid_state")
    damage=[] if mode=="H" else [dict(member_id=member,mechanism="axial_modulus_loss" if mode=="M"
                                     else "axial_area_loss",d=d)]
    weight="coupled_self_weight" if mode=="G" else "fixed_load"
    return dict(state_id=schema.state_fingerprint(config,damage,weight),damage=damage,self_weight_mode=weight)


def case_type(k):
    return "basis" if k in BASE else "ood_direct" if k=="OOD" else "direct_combo"


def key(geo,config,st,k,solver="Python_FP64"):
    return (geo,config,st["state_id"],case_type(k),k,solver,"direct")


def planned(data,anchor=None):
    expected=[]
    cross=[]
    gradients=[]
    for i,r in enumerate(data["rows"]):
        def keys(mode,bar,d,loads,solver="Python_FP64"):
            return [key(r["geometry_id"],r["config"],state(r["config"],mode,bar,d),k,solver) for k in loads]
        expected+=keys("H",None,0,(*BASE,"C06","OOD"))
        if i in STARS:
            cross+=keys("H",None,0,(*BASE,"C06"),"MAPDL212")
        for bar in r["core"]:
            expected+=keys("M",bar,.25,["C06"])
            if r["role"]=="V":
                gradients.append((i,bar,"M"))
        if i==0:
            bar=anchor or "PENDING_FIRST_DUAL_STRONG"
            for mode in "MAG":
                ids=keys(mode,bar,.25,["C06","W+X"])
                if mode=="M" and bar in r["core"]:
                    ids=ids[1:]
                expected+=ids
                cross+=keys(mode,bar,.25,["C06","W+X"],"MAPDL212")
            gradients.append((0,bar,"G"))
    for i,bar,mode in gradients:
        r=data["rows"][i]
        expected.extend(key(r["geometry_id"],r["config"],state(r["config"],mode,bar,d),"C06") for d in DELTA)
    overlap=int(anchor in data["rows"][0]["core"])
    require(len(set(expected))==len(expected)==626-overlap and len(set(cross))==len(cross)==87
            and len(gradients)==19,"frozen_key_count")
    return plain(dict(main=expected,cross=cross,overlap=overlap,anchor=anchor,gradients=gradients,
        channels=["u","N","R"],modal=["d01","d10","d11","d12"],regression=[[i,s] for i in (0,13,24) for s in "HM"],
        anchor_rule="seat_00 ascending numeric original ID, M fixed C06 d=.25 first strictly dual-strong",
        axial_channel="MAPDL active E,A,L and solved displacements, FP64. Also audit native SMISC,1 unmodified."))


def freeze(run):
    seats=ctl.read_json(ROOT/CONFIG)["seats"]
    rows=read_table(REV/"closure_view.csv")
    jobs=read_table(APDL)
    require(len(rows)==36 and len({v["closure_group_id"] for v in rows})==36 and len(jobs)==12 and
            [j["seat_id"] for j in jobs]==[seats[i]["seat_id"] for i in (*STARS,0,0,0)]
            and tuple(r["id"] for r in ctl.read_json(CFG/"load_templates.json")["templates"])==BASE,"D_inputs")
    streams=[]
    drawn=[]
    for i,(r,s) in enumerate(zip(rows,seats,strict=True)):
        require(s["index"]==i and all(r[k]==s[k] for k in ("seat_id","role","use")),"seat_mismatch")
        g=record(r)
        r.update(config=nominal(g)["mech_config_id"],core=[])
        for p in [5,6,7,9]+([2] if i in (0,13,24) else []):
            rand=rng(p,i)
            streams.append(dict(key=[30,p,i,1],generator="PCG64",entropy=20261213,
                           words=np.random.SeedSequence(20261213,spawn_key=(30,p,i,1)).generate_state(4).tolist(),
                           purpose={5:"upper",6:"lower",7:"web",9:"spectrum_common_per_seat",2:"common_node_then_member"}[p],
                           initial_sha256=schema.digest(rand.bit_generator.state)))
            if p in (5,6,7):
                role=ROLES[p-5]
                ids=sorted([bar["id"] for bar in g["l1"]["members"] if bar["role"]==role],key=int)
                index=int(rand.integers(len(ids)))
                r["core"].append(ids[index])
                drawn.append(dict(seat=s["seat_id"],role=s["role"],member_role=role,member_id=ids[index],
                                  ordinal=index,denominator=len(ids),key=[30,p,i,1],geometry_id=r["geometry_id"],
                                  config=r["config"],parent_group=r["closure_group_id"]))
    require(len({tuple(s["key"]) for s in streams})==len(streams)==len({s["initial_sha256"] for s in streams})
            and Counter(d["role"] for d in drawn)==dict(T=36,V=18,B=18,R=36),"stream_or_core_plan")
    ctl.table(run/"core_draws.csv",drawn)
    dump(run/"random_streams.json",streams)
    data=dict(rows=rows,seats=seats,jobs=jobs)
    dump(run/"input_plan.json",data)
    dump(run/"expected_before_anchor.json",planned(data))
    data["combos"]=coefficients()
    return data
