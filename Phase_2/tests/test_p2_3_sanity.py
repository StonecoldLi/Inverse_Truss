"""Small E fixtures. The isolated offline review also uses stored evidence."""
import os,json,pytest
from Phase_2.src.p2_sanity.controls import cases
from Phase_2.src.p2_geometry.pilot_sampler import plain

REVIEW=os.environ.get("SANITY_REVIEW")=="frozen-E-evidence-only"
if REVIEW:
    from Phase_2.src.p2_sanity.revision_controls import registry,observed
    DATA={r["case_id"]:(r,None) for r in registry()}
else:
    DATA={r["case_id"]:(r,actual) for r,actual in cases(int(os.environ["SANITY_SEED"]))}

@pytest.mark.parametrize("case_id",list(DATA))
def test_e_offline(case_id,record_property,tmp_path_factory):
    entry,result=DATA[case_id]
    record_property("case_id",case_id)
    if REVIEW:
        reason=observed(entry["layer"],str(tmp_path_factory.getbasetemp()))[case_id]
        result=dict(case_id=case_id,actual=reason,expected=entry["expected"])
    record_property("result_json",json.dumps(plain(result),allow_nan=False,ensure_ascii=False))
    assert entry["expected"]==result["actual"]
