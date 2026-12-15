"""Single explicit C collection. Expectations are frozen separately and compared again by the controller."""
from copy import deepcopy
import json

import pytest

from Phase_2.src.p2_geometry import pilot_geometry, pilot_kinematics, pilot_review, pilot_sampler as sampler
from Phase_2.src.p2_geometry import pilot_binding, pilot_journal, pilot_seal
from Phase_2.src.p2_geometry.run_p2_1a import cases_by_id
from Phase_2.src.p2_schema.acceptance import reconcile
from Phase_2.src.p2_schema.gate_guard import GateError


def sampling(case):
    facts = {}
    actual = ""
    if case in (1,4,5,8,9):
        # Simulated membership, no physical samples. Closure algorithm itself uses all 990 real pairs in C.
        groups = {f"legacy{i}":f"h{i//2}" for i in range(6)} | {f"card{i}":"cards" for i in range(3)}
        uses = {key:"legacy" if key.startswith("legacy") else "card" for key in groups}
        groups.update({f"s{i}":f"g{i}" for i in range(36)})
        labels = [k for k,n in sampler.ROLES.items() for _ in range(n)]
        uses.update({f"s{i}":labels[i] for i in range(36)})
        if case in (1,4,5):
            groups["s35"] = {1:"g34",4:"g0",5:"h0"}[case]
        isolated = {"g35"} if case==8 else set()
        actual = sampler.audit_partition(groups,isolated,uses)
        count = len({groups[f"s{i}"] for i in range(36)} - set(isolated))
        facts.update(assigned=36, distinct_nonisolated=count, uses=uses, groups=groups)
        if case==1:
            assert count==35 and uses["s34"]==uses["s35"]
    elif case in (2,3,6):
        calls = []
        def mock(index,k):
            calls.append((index,k))
            assert 1<=k<=20
            ok = index!=35 or (case==2 and k==20)
            if ok:
                return {"accepted":True,"errors":[]}
            return dict(accepted=False, errors=["inverted_pyramid" if case==6 else "tube_clearance_violation"],
                        decision_source="geometry", min_clearance_margin_m=-.001,
                        min_margin_member_a="1", min_margin_member_b="2")
        filled,actual=sampler.schedule(range(36),mock)
        last = 1 if case==6 else 20
        assert calls == [(i,1) for i in range(35)]+[(35,k) for k in range(1,last+1)]
        assert len(filled)==(36 if case==2 else 35)
        facts.update(simulated=True, calls=calls, total=len(calls), accepted=len(filled),
                     rejected=len(calls)-len(filled), last_k=calls[-1][1])
    elif case==10:
        keys = sampler.Streams().keys
        actual = str(len(keys))
        assert all(1<=k<=20 and t==22 and i in range(36) and (p==1 or (p in (3,9) and k==1))
                   for t,p,i,k in keys)
    else:
        try:
            if case==7:
                sampler.check_sources({"project_id":"abc","parent_design_id":123})
            elif case==11:
                seats=deepcopy(sampler.ctl.read_json(sampler.ctl.ROOT / sampler.CONFIG)["seats"])
                seats[0]["star"],seats[1]["star"]=False,True
                sampler.check_seats(seats)
        except GateError as exc:
            actual=str(exc)
    return {"actual":actual,"detail":facts}


def registry(case):
    plan=[{"case_id":"sample","expected":"geometric_rejection"}]
    sample={"case_id":"sample","status":"passed","result":{"actual":"geometric_rejection"}}
    rows={1:[],2:[sample|{"result":{"actual":"different"}}],3:[sample,sample],4:[sample|{"result":{}}],
          5:[sample|{"status":"failure"}],6:[sample|{"case_id":"substitute"}]}[case]
    observed=reconcile(plan,rows)
    return {"actual":observed[0]["status"],"detail":observed}


def collection():
    first = {k:v[1] for k,v in cases_by_id().items()}
    geometry = pilot_geometry.fixture_cases()
    # Run the two historic identifiers through validate_card as well as the new, separately measured controls.
    first["B-G-TARGET-SCALING"] = geometry["C-G-SCALE"]
    first["B-G-TARGET-RADIUS"] = geometry["C-G-RADIUS"]
    groups = [first,geometry,pilot_kinematics.fixture_cases(),pilot_review.fixture_cases(),
              pilot_binding.fixture_cases(),pilot_seal.fixture_cases(),pilot_journal.fixture_cases(),
              {f"C-S-{i:02d}":lambda i=i:sampling(i) for i in range(1,12)},
              {f"C-REG-{i:02d}":lambda i=i:registry(i) for i in range(1,7)}]
    cases={key:fn for group in groups for key,fn in group.items()}
    assert len(cases)==sum(len(group) for group in groups)
    return cases


CHECKS=collection()
PLAN={r["case_id"]:r for r in sampler.registered(sampler.ctl.ROOT)}


@pytest.mark.parametrize("case_id",list(CHECKS))
def test_development_gate(case_id,record_property,request):
    record_property("case_id",case_id)
    args=(request.getfixturevalue("tmp_path"),) if case_id.startswith("C-J-") else ()
    result=sampler.plain(CHECKS[case_id](*args))
    if case_id=="B-KIN-02":
        # This upstream validator reports the complete list of support errors.
        result["errors"]=result["actual"]
        assert isinstance(result["errors"],list) and len(result["errors"])==1
        result["actual"]=result["errors"][0]
    record_property("result_json",json.dumps(result,allow_nan=False,ensure_ascii=False))
    assert result.get("actual")==PLAN[case_id]["expected"]
    assert result.get("passed",True) is True
    assert result.get("status","pass") in ("pass","passed")
