"""The single registered P2.0 acceptance suite."""

import json

import pytest
import numpy as np

from Phase_2.src.p2_schema.control_fixtures import CONTROLS
from Phase_2.src.p2_schema.dedup import fixture_cases as dedup_cases
from Phase_2.src.p2_schema.load_space import fixture_cases as load_cases
from Phase_2.src.p2_schema.schema import contract_cases


def case_sets():
    groups = (contract_cases(), dedup_cases(), load_cases())
    merged = {case_id: check for group in groups for case_id, check in group.items()}
    assert len(merged) == sum(len(group) for group in groups)
    assert not set(merged) & CONTROLS.keys()
    return merged


CASES = case_sets()


def annotate(case_id, result, record_property):
    assert isinstance(result, dict)
    record_property("case_id", case_id)
    def scalar(value):
        if isinstance(value, (np.ndarray, np.generic)):
            return value.tolist()
        raise TypeError(type(value).__name__)

    record_property("result_json", json.dumps(result, ensure_ascii=False, allow_nan=False, default=scalar))
    assert result.get("passed", result.get("status") in ("passed", "pass", "通过")), result


@pytest.mark.parametrize("case_id", list(CASES))
def test_contract_or_fixture(case_id, record_property):
    annotate(case_id, CASES[case_id](), record_property)


@pytest.mark.parametrize("case_id", list(CONTROLS))
def test_governance_and_budget(case_id, tmp_path, record_property):
    annotate(case_id, CONTROLS[case_id](tmp_path), record_property)
