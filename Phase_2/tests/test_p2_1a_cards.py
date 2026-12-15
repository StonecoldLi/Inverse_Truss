"""Only the registered P2.1-A analytic, isolation and sealing fixtures."""

import json

import pytest

from Phase_2.src.p2_geometry.run_p2_1a import cases_by_id


CASES = cases_by_id()


@pytest.mark.parametrize("case_id", list(CASES))
def test_card_fixture(case_id, record_property):
    layer, check = CASES[case_id]
    result = check()
    assert isinstance(result, dict)
    record_property("case_id", case_id)
    record_property("result_json", json.dumps(result, ensure_ascii=False, allow_nan=False, default=str))
    assert result.get("passed", result.get("status") in ("pass", "passed", "通过")), (layer, result)
