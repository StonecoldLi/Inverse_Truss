"""Offline cases only. The controller compares JUnit against the pre-test snapshot."""
import json
import pytest
from Phase_2.src.p2_apdl.controls import cases
from Phase_2.src.p2_geometry.pilot_sampler import plain

PLAN,FUNCS=cases()
EXPECT={r["case_id"]:r["expected"] for r in PLAN}

@pytest.mark.parametrize("case_id",list(FUNCS))
def test_d_offline(case_id,request,record_property):
    record_property("case_id",case_id)
    args=(request.getfixturevalue("tmp_path"),) if case_id=="D-INTERRUPT" else ()
    out=plain(FUNCS[case_id](*args))
    record_property("result_json",json.dumps(out,ensure_ascii=False,allow_nan=False))
    assert out["actual"]==EXPECT[case_id]
    assert out.get("passed",True) is True
