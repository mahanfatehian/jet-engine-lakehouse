"""The workscope is the supporting channels, and a full engine is not their sum."""

from __future__ import annotations

import pytest
from workscope import (
    CHANNEL_WORKSCOPE,
    STANDARD_HOURS,
    TEST_HOURS,
    Workscope,
    cell_hours,
    standard_hours,
    workscope_from_channels,
)


def test_one_supporting_channel_names_its_visit_and_a_repeat_does_not_widen_it() -> None:
    assert workscope_from_channels(()) is Workscope.UNSPECIFIED
    assert workscope_from_channels(("vibration_mm_s",)) is Workscope.FAN
    assert workscope_from_channels(("Vibration_mm_s", " vibration_mm_s ")) is Workscope.FAN
    assert workscope_from_channels(("egt_c",)) is Workscope.HOT_SECTION
    assert workscope_from_channels(("oil_pressure_psi",)) is Workscope.OIL_SYSTEM
    assert set(CHANNEL_WORKSCOPE) == {"vibration_mm_s", "egt_c", "oil_pressure_psi"}


def test_two_drivers_are_a_full_engine_and_the_hours_are_not_the_module_sum() -> None:
    assert workscope_from_channels(("egt_c", "vibration_mm_s")) is Workscope.FULL
    assert workscope_from_channels(("egt_c", "oil_pressure_psi", "vibration_mm_s")) is Workscope.FULL
    module_labour = STANDARD_HOURS[Workscope.FAN] + STANDARD_HOURS[Workscope.HOT_SECTION]
    module_labour += STANDARD_HOURS[Workscope.OIL_SYSTEM]
    module_test = (
        TEST_HOURS[Workscope.FAN] + TEST_HOURS[Workscope.HOT_SECTION] + TEST_HOURS[Workscope.OIL_SYSTEM]
    )
    assert standard_hours(Workscope.FULL) == 36
    assert standard_hours(Workscope.FULL) != module_labour
    assert cell_hours(Workscope.FULL) == 4
    assert cell_hours(Workscope.FULL) != module_test
    assert standard_hours(Workscope.FAN) == 8
    assert standard_hours(Workscope.HOT_SECTION) == 18
    assert standard_hours(Workscope.OIL_SYSTEM) == 6
    assert cell_hours(Workscope.OIL_SYSTEM) == 2


def test_an_unnamed_job_has_no_hours_and_a_non_driver_is_rejected() -> None:
    assert standard_hours(Workscope.UNSPECIFIED) is None
    assert cell_hours(Workscope.UNSPECIFIED) is None
    with pytest.raises(ValueError, match="channel"):
        workscope_from_channels(("rpm",))
    with pytest.raises(ValueError, match="channel"):
        workscope_from_channels(("",))
    with pytest.raises(ValueError, match="workscope"):
        standard_hours("FAN")  # type: ignore[arg-type]
