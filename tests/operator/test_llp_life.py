"""Hot section and full engine need a stamp. A fan does not, even when the stamp is short."""

from __future__ import annotations

import pytest
from llp_life import LLP_WORKSCOPES, LlpStatus, judge_llp
from workscope import Workscope


def _status(**overrides: object) -> LlpStatus:
    fields: dict[str, object] = {
        "returned": True,
        "workscope": Workscope.HOT_SECTION,
        "returned_serial": "SP-JT9D-01",
        "stamp_serial": "SP-JT9D-01",
        "remaining_cycles": 40,
        "cycles_to_fly": 25,
    }
    fields.update(overrides)
    return judge_llp(**fields)  # type: ignore[arg-type]


def test_the_stamp_covers_the_cycles_still_to_fly_and_equality_is_enough() -> None:
    assert frozenset({Workscope.HOT_SECTION, Workscope.FULL}) == LLP_WORKSCOPES
    assert _status() is LlpStatus.COVERED
    assert _status(workscope=Workscope.FULL, remaining_cycles=25, cycles_to_fly=25) is LlpStatus.COVERED
    assert _status(remaining_cycles=24, cycles_to_fly=25) is LlpStatus.SHORT
    assert _status(remaining_cycles=0, cycles_to_fly=0) is LlpStatus.COVERED


def test_a_fan_ignores_a_short_stamp_and_an_unspecified_job_cannot() -> None:
    short_fan = _status(
        workscope=Workscope.FAN,
        stamp_serial="SP-OTHER",
        remaining_cycles=0,
        cycles_to_fly=80,
    )
    assert short_fan is LlpStatus.NOT_REQUIRED
    oil = _status(workscope=Workscope.OIL_SYSTEM, stamp_serial=None, remaining_cycles=None)
    assert oil is LlpStatus.NOT_REQUIRED
    assert _status(workscope=Workscope.UNSPECIFIED) is LlpStatus.NO_STAMP


def test_the_wrong_serial_is_not_a_missing_stamp_and_a_number_alone_is_missing() -> None:
    assert _status(stamp_serial="SP-OTHER", remaining_cycles=None) is LlpStatus.SERIAL_MISMATCH
    assert _status(stamp_serial=None, remaining_cycles=80) is LlpStatus.NO_STAMP
    assert _status(stamp_serial=None, remaining_cycles=None) is LlpStatus.NO_STAMP
    assert _status(stamp_serial=" SP-JT9D-01 ", remaining_cycles=40) is LlpStatus.COVERED
    # The old life is not an input. Not returned stays not returned even with a short stamp.
    assert _status(returned=False, remaining_cycles=0, cycles_to_fly=90) is LlpStatus.NOT_RETURNED


def test_a_cycle_count_that_is_not_a_whole_number_is_rejected() -> None:
    with pytest.raises(ValueError, match="remaining_cycles"):
        _status(remaining_cycles=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cycles_to_fly"):
        _status(cycles_to_fly=-1)
    with pytest.raises(ValueError, match="remaining_cycles"):
        _status(remaining_cycles=1.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="returned_serial"):
        _status(returned_serial=" ")
    with pytest.raises(ValueError, match="workscope"):
        _status(workscope="FULL")
