"""The idle band depends on the workscope, and a run of another serial does not count."""

from __future__ import annotations

import pytest
from ground_run import IDLE_EGT_HIGH, IDLE_EGT_LOW, GroundRunStatus, judge_ground_run
from sensor_bounds import bound_for
from workscope import Workscope


def _status(**overrides: object) -> GroundRunStatus:
    fields: dict[str, object] = {
        "hung": True,
        "workscope": Workscope.FAN,
        "hung_serial": "SP-JT9D-01",
        "run_serial": "SP-JT9D-01",
        "idle_egt_c": 400.0,
    }
    fields.update(overrides)
    return judge_ground_run(**fields)  # type: ignore[arg-type]


def test_the_full_engine_ceiling_is_tighter_than_the_hot_section_and_the_fan() -> None:
    bound = bound_for("egt_c")
    assert bound.low < IDLE_EGT_LOW
    assert IDLE_EGT_HIGH[Workscope.FULL] < IDLE_EGT_HIGH[Workscope.HOT_SECTION]
    assert IDLE_EGT_HIGH[Workscope.HOT_SECTION] < IDLE_EGT_HIGH[Workscope.FAN]
    assert IDLE_EGT_HIGH[Workscope.FAN] == IDLE_EGT_HIGH[Workscope.OIL_SYSTEM]
    for high in IDLE_EGT_HIGH.values():
        assert IDLE_EGT_LOW < high < bound.high
    # 400 sits inside every named band. The fan ceiling does not accept a full engine.
    assert _status(idle_egt_c=400) is GroundRunStatus.ACCEPTED
    full_ceiling = IDLE_EGT_HIGH[Workscope.FULL]
    assert _status(workscope=Workscope.FULL, idle_egt_c=full_ceiling) is GroundRunStatus.ACCEPTED
    hot_ceiling = IDLE_EGT_HIGH[Workscope.HOT_SECTION]
    assert _status(workscope=Workscope.FULL, idle_egt_c=hot_ceiling) is GroundRunStatus.OUT_OF_BAND
    assert _status(workscope=Workscope.HOT_SECTION, idle_egt_c=hot_ceiling) is GroundRunStatus.ACCEPTED
    assert _status(workscope=Workscope.FAN, idle_egt_c=IDLE_EGT_LOW) is GroundRunStatus.ACCEPTED
    assert _status(workscope=Workscope.OIL_SYSTEM, idle_egt_c=IDLE_EGT_LOW - 1) is GroundRunStatus.OUT_OF_BAND


def test_the_wrong_serial_is_not_a_hot_idle_and_no_run_is_not_a_mismatch() -> None:
    assert _status(run_serial="SP-OTHER", idle_egt_c=900) is GroundRunStatus.WRONG_SERIAL
    assert _status(run_serial=None, idle_egt_c=400) is GroundRunStatus.WRONG_SERIAL
    assert _status(run_serial=None, idle_egt_c=None) is GroundRunStatus.NO_RUN
    assert _status(run_serial="SP-JT9D-01", idle_egt_c=None) is GroundRunStatus.NO_RUN
    assert _status(run_serial=" SP-JT9D-01 ") is GroundRunStatus.ACCEPTED


def test_an_engine_that_is_not_hung_is_not_an_unspecified_job() -> None:
    assert _status(hung=False, workscope=Workscope.UNSPECIFIED) is GroundRunStatus.NOT_HUNG
    assert _status(workscope=Workscope.UNSPECIFIED, idle_egt_c=400) is GroundRunStatus.UNSPECIFIED
    with pytest.raises(ValueError, match="physical bound"):
        _status(idle_egt_c=bound_for("egt_c").high + 1)
    with pytest.raises(ValueError, match="physical bound"):
        _status(idle_egt_c=-1)
    with pytest.raises(ValueError, match="hung_serial"):
        _status(hung_serial=" ")
    with pytest.raises(ValueError, match="workscope"):
        _status(workscope="FAN")
